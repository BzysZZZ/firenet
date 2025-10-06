import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
from net import resnet50
import numpy as np
from misc import pyutils, torchutils, imutils
from voc12.datasetloader import MultispectralClassificationDatasetMSF

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from apex import amp


class Base_net(nn.Module):
    """基于 ResNet-50 的自定义骨干网络"""

    def __init__(self, stride=16):
        super(Base_net, self).__init__()
        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        else:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )

        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        self.classifier1 = nn.Conv2d(256, 1, 1, bias=False)
        self.classifier2 = nn.Conv2d(512, 1, 1, bias=False)
        self.classifier3 = nn.Conv2d(1024, 1, 1, bias=False)
        self.classifier4 = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])


        # 添加全连接层用于分类
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, 1)  # stage4 的通道数为 2048

    def forward(self, x):
        features = []
        x = self.stage1(x)
        features.append(x)
        x = self.stage2(x)
        features.append(x)
        x = self.stage3(x)
        features.append(x)
        x = self.stage4(x)
        features.append(x)

        # 全局平均池化和分类
        cls_logits = self.global_pool(x).squeeze(-1).squeeze(-1)  # (B, 2048)
        cls_logits = self.fc(cls_logits)

        return features, cls_logits


class LayerCAM(nn.Module):
    def __init__(self, base_net, target_layers=None, target_class=1):
        super().__init__()
        if target_layers is None:
            target_layers = [0, 1, 2, 3]
        self.base_net = base_net
        self.target_layers = target_layers
        self.target_class = target_class

    def forward(self, x, input_size=None):
        if input_size is None:
            input_size = (256, 256)
        features, cls_logits = self.base_net(x)
        cams = []
        for idx in self.target_layers:
            feat = features[idx]
            gap = self.base_net.global_pool(feat).squeeze(-1).squeeze(-1)
            weight = gap[:, :, None, None]
            cam = torch.zeros(feat.size(0), 1, feat.size(2), feat.size(3), device=x.device)
            for b in range(feat.size(0)):
                for c in range(feat.size(1)):
                    if weight[b, c, 0, 0] > 0:
                        cam[b, 0, :, :] += weight[b, c, 0, 0] * F.relu(feat[b, c, :, :])
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam = F.interpolate(cam, size=input_size, mode='bilinear', align_corners=False)
            cams.append(cam)
        final_cam = torch.mean(torch.stack(cams), dim=0)
        return final_cam, cls_logits


train_losses = {'loss': []}
val_losses = {'loss': []}


def train_net(mode=1, path="new"):
    global train_losses, val_losses
    # 模型初始化（使用 Base_net + LayerCAM）
    base_net = Base_net()  # 你的 Base_net，二分类
    model = LayerCAM(base_net, target_layers=[0, 1, 2, 3], target_class=1)

    # 数据集和 DataLoader
    train_dataset = MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/train_mul_re.txt')
    train_dataloader = DataLoader(
        train_dataset, batch_size=64, shuffle=True, num_workers=8, pin_memory=True, drop_last=True
    )
    val_dataset = MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/val_mul_re.txt')
    val_dataloader = DataLoader(
        val_dataset, batch_size=64, shuffle=False, num_workers=8, pin_memory=True, drop_last=True
    )

    # 训练参数
    epoch = 100
    max_step = (len(train_dataset) // 64) * epoch

    # 使用 Adam 优化器
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0025,  # 初始学习率
        weight_decay=1e-4
    )

    # 平均损失记录和计时器
    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()

    # 模型移到 GPU 并启用混合精度
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()

    # 损失函数：二分类 BCE 损失
    loss_fn = nn.BCEWithLogitsLoss()

    for ep in range(epoch):
        print('Epoch %d/%d' % (ep + 1, epoch))
        epoch_train_losses = []

        for step, pack in enumerate(train_dataloader):
            img = pack['img'].cuda()
            raw_img = pack['raw_img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            label = label.float()  # 从 (b, 1) 到 (b,)，适配 BCE

            # 前向传播
            final_cam, cls_logits = model(img)  # LayerCAM 输出 CAM 和 logits

            # 计算损失
            optimizer.zero_grad()
            loss = loss_fn(cls_logits, label)

            # 反向传播
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            # 更新参数
            optimizer.step()

            # 记录损失
            avg_meter.add({'loss': loss.item()})
            epoch_train_losses.append(loss.item())

            # 每 50 step 打印信息
            if (step + 1) % 50 == 0:
                timer.update_progress((ep * len(train_dataloader) + step + 1) / max_step)
                print('step:%5d/%5d' % (step + 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'imps:%.1f' % ((step + 1) * 64 / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)

        # 记录 epoch 损失
        train_losses['loss'].append(sum(epoch_train_losses) / len(epoch_train_losses))

        # 验证
        validate(model, val_dataloader)
        timer.reset_stage()

        # 每 epoch 绘制损失图像
        plt.figure()
        plt.plot(train_losses['loss'], label='Train Loss')
        plt.plot(val_losses['loss'], label='Val Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(f'E:/DWSLNet-main/dict/layer_cam/loss_epoch.png')
        plt.close()

        # 每 5 epoch 保存模型
        if (ep + 1) % 5 == 0:
            torch.save(model.state_dict(), f'E:/DWSLNet-main/dict/layer_cam/layer_cam_{ep + 1}.pth')

    # 保存最终模型
    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/layer_cam.pth")
    torch.cuda.empty_cache()


def validate(model, data_loader):
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter('loss')
    model.eval()

    # 损失函数：二分类 BCE 损失
    loss_fn = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for pack in data_loader:
            img = pack['img'].cuda()
            raw_img = pack['raw_img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            label = label.float()  # 从 (b, 1) 到 (b,)

            # 前向传播
            final_cam, cls_logits = model(img)

            # 计算损失
            loss = loss_fn(cls_logits, label)

            # 记录损失
            val_loss_meter.add({'loss': loss.item()})

    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))

    # 打印验证损失
    print('loss: %.4f' % val_losses['loss'][-1])
    return


if __name__ == '__main__':
    train_net()
