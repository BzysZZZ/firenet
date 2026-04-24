import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from net.loss_function import BCEDiceLoss
from net.resnet import resnet50
import voc12.datasetloader
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from misc import pyutils, torchutils
from apex import amp
# from loss_function import LossFunction, BCEDiceLoss
from voc12 import resnet50_3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_losses = {'loss': [], 'loss_base': [], 'loss_diff': []}
train_losses = {'loss': [], 'loss_base': [], 'loss_diff': []}
target_size = (256, 256)

class Diff_net(nn.Module):
    def __init__(self, stride=16):
        super(Diff_net, self).__init__()
        self.stage_features = []
        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        else:
            self.resnet50 = resnet50.resnet50(
                pretrained=False, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)

        self.classifier = nn.Conv2d(1024, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3])

    def forward(self, x):
        self.stage_features = []

        x = self.stage1(x)
        self.stage_features.append(x)

        x = self.stage2(x)
        self.stage_features.append(x)

        x = self.stage3(x)
        self.stage_features.append(x)

        x=torchutils.gap2d(x,keepdims=True)
        x=self.classifier(x)

        cams=self.get_stage_cams()

        return x,cams

    def get_stage_cams(self):
        cams=[]
        for feat in self.stage_features:
            channel_weights = torchutils.gap2d(feat, keepdims=True)
            cam = torch.sum(feat * channel_weights, dim=1, keepdim=True)
            cam = F.relu(cam)

            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            cams.append(cam)

        return cams

    def trainable_parameters(self):
        return list(self.backbone.parameters()) ,list(self.classifier.parameters())


def train_basenet():
    learning_rate = 0.001
    epochs = 120
    weight_decay = 1e-4
    batch_size = 32

    loss = None
    model = Diff_net()

    from net.loss_function import BCEDiceLoss
    train_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/train_mul_re.txt", mode=9)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                                  drop_last=True)
    val_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/val_mul_re.txt", mode=9)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=False,
                                drop_last=True)

    max_step = (len(train_dataset) // batch_size) * epochs
    param_group = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_group[0], 'lr': learning_rate, 'weight_decay': weight_decay},
        {'params': param_group[1], 'lr': learning_rate*5, 'weight_decay': weight_decay},
    ], lr=learning_rate, weight_decay=weight_decay, max_step=max_step)

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O2")
    model.train()

    loss_fn = BCEDiceLoss()
    for ep in range(epochs):
        print('Epoch %d/%d ' % (ep + 1, epochs))
        epochs_train_losses = []

        for step, pack in enumerate(train_dataloader):
            # img = pack['img'].cuda()
            pre_swir=pack['pre_swir'].cuda()
            swir=pack['swir'].cuda()
            diff_swir=swir-pre_swir
            label = pack['label'].cuda(non_blocking=True)
            # 模型前向传播
            output = model(torch.cat([swir.unsqueeze(1), pre_swir.unsqueeze(1), diff_swir.unsqueeze(1)], dim=1))

            # 主损失
            loss = loss_fn(output, label.float())

            # 反向传播
            optimizer.zero_grad()

            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
            avg_meter.add({'loss': loss.item()})
            epochs_train_losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'imp:%.1f' % ((step + 1) * batch_size / timer.get_stage_elapsed()),
                      'lr:%.7f' % (optimizer.param_groups[-1]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        train_losses['loss'].append(loss.item())
        validate_basenet(model, val_dataloader)
        timer.reset_stage()
        torch.save(model.state_dict(), f"F:/dict/ablation/branch2_{learning_rate}_{ep}.pth")
    torch.cuda.empty_cache()
    plt.figure()
    plt.plot(train_losses['loss'], label='Train Loss')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.savefig('E:/DWSLNet-main/dict/branch2_3stage.png')

def validate_basenet(model, data_loader):
    criterion = BCEDiceLoss()
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter( 'loss')
    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            # img = pack['img'].cuda()
            swir=pack['swir'].cuda()
            pre_swir=pack['pre_swir'].cuda()
            diff_swir=swir-pre_swir
            label = pack['label'].cuda(non_blocking=True)
            output=model(torch.cat([swir.unsqueeze(1), pre_swir.unsqueeze(1), diff_swir.unsqueeze(1)], dim=1))
            loss= criterion(output, label.float())
            val_loss_meter.add({'loss': loss.item()})

    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    print('loss:%.4f' % val_losses['loss'][-1])
    return

def visualize_cams(cmap='jet'):
    """
    可视化原图（单波段）、四个CAM和平均CAM。
    模型和数据在函数内调用。

    参数:
        raw_img: numpy.ndarray
            原图 (H, W)，单波段灰度图
        cmap: str
            CAM 可视化的颜色映射 (默认 'jet')
    """
    dataset = voc12.datasetloader.MultiTemporalDataset(
        'C:/Users/dell/Desktop/files2.txt', mode=9
    )
    raw_img = dataset[0]['swir']
    raw_img=raw_img.squeeze()
    img=dataset[0]['img']
    swir = dataset[0]['swir']
    pre_swir = dataset[0]['pre_swir']
    diff_swir = swir - pre_swir

    model = Diff_net()
    model.load_state_dict(torch.load(
        'F:/dict/ablation/branch2_0.001_119.pth',
        map_location="cpu"  # 如果在CPU推理
    ))
    model.eval()

    with torch.no_grad():
        # 1) 加 channel 维度
        swir = swir.unsqueeze(0)  # [1,256,256]
        pre_swir = pre_swir.unsqueeze(0)
        diff_swir = diff_swir.unsqueeze(0)

        # 2) 拼成 3 通道
        x = torch.cat([swir, pre_swir, diff_swir], dim=0).unsqueeze(0)  # [3,256,256]

        cams = model(x)[1]

    assert len(cams) == 3, "模型必须输出4个CAM特征图"

    # === 2. 归一化并求平均 ===
    norm_cams = []
    for cam in cams:
        cam = cam.detach().cpu().numpy().squeeze()  # 先转 numpy
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        norm_cams.append(cam)
    avg_cam = np.mean(norm_cams, axis=0)

    # === 3. 可视化 ===
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.ravel()

    # 原图（灰度显示）
    axes[0].imshow(raw_img, cmap="gray")
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # 四个CAM
    for i, cam in enumerate(norm_cams):
        axes[i + 1].imshow(raw_img, cmap="gray")  # 灰度原图
        axes[i + 1].imshow(cam, cmap=cmap, alpha=0.5)  # CAM 叠加
        axes[i + 1].set_title(f"CAM {i + 1}")
        axes[i + 1].axis("off")

    # 平均CAM
    axes[5].imshow(raw_img, cmap="gray")
    axes[5].imshow(avg_cam, cmap=cmap, alpha=0.5)
    axes[5].set_title("Average CAM")
    axes[5].axis("off")

    plt.tight_layout()
    plt.savefig('resnet50-result.png')
    plt.show()

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from voc12.datasetloader import MultiTemporalDataset


def visualize_cams2(cmap='jet'):
    # === 1. 加载文件列表 ===
    txt_path = "C:/Users/dell/Desktop/files2.txt"
    with open(txt_path, "r") as f:
        img_list = [line.strip() for line in f.readlines() if len(line.strip()) > 0]

    # 输出目录
    save_root = "F:/val/visual/diff/"
    os.makedirs(save_root, exist_ok=True)

    # === 2. 数据集 ===
    dataset = MultiTemporalDataset(
        'C:/Users/dell/Desktop/files2.txt', mode=9
    )

    # === 3. 加载模型 ===
    model = Diff_net()
    model.load_state_dict(torch.load(
        'F:/dict/ablation/branch2_0.001_119.pth',
        map_location="cpu"
    ))
    model.eval()

    # === 4. 遍历所有图像 ===
    for idx, img_name in enumerate(img_list):
        data = dataset[idx]

        raw_img = data['swir'].squeeze()
        swir = data['swir']
        pre_swir = data['pre_swir']
        diff_swir = swir - pre_swir

        # 拼输入
        with torch.no_grad():
            swir = swir.unsqueeze(0)
            pre_swir = pre_swir.unsqueeze(0)
            diff_swir = diff_swir.unsqueeze(0)

            x = torch.cat([swir, pre_swir, diff_swir], dim=0).unsqueeze(0)

            cams = model(x)[1]

        # 保证 cams 至少有 3 个
        assert len(cams) >= 3, "模型输出的 CAM 数量不足 3 个"

        # === 只取 CAM #3 ===
        cam = cams[2].detach().cpu().numpy().squeeze()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # === 5. 可视化，只显示 raw_img + CAM3 ===
        plt.figure(figsize=(6, 6))
        plt.imshow(raw_img, cmap="gray")
        plt.imshow(cam, cmap=cmap, alpha=0.5)
        plt.axis("off")

        # === 6. 保存 ===
        # img_name=voc12.datasetloader.mapper_path_to_img_dict_based(img_name)
        img_name=img_name[0:-2]
        save_path = os.path.join(save_root, f"{img_name}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Saved: {save_path}")

def visualize_cams3(cmap='jet'):
    import torch
    import numpy as np
    import cv2
    import os
    from voc12.datasetloader import MultiTemporalDataset

    # === 1. 加载文件列表 ===
    txt_path = "C:/Users/dell/Desktop/files2.txt"
    with open(txt_path, "r") as f:
        img_list = [line.strip() for line in f.readlines() if len(line.strip()) > 0]

    # 输出目录（按你的要求修改）
    save_root = "F:/val/diff/"
    os.makedirs(save_root, exist_ok=True)

    # === 2. 数据集 ===
    dataset = MultiTemporalDataset(
        'C:/Users/dell/Desktop/files2.txt', mode=9
    )

    # === 3. 加载模型 ===
    model = Diff_net()
    model.load_state_dict(torch.load(
        'F:/dict/ablation/branch2_0.001_119.pth',
        map_location="cpu"
    ))
    model.eval()

    # === 4. 遍历所有图像 ===
    for idx, img_name in enumerate(img_list):
        data = dataset[idx]

        raw_img = data['swir'].squeeze()
        swir = data['swir']
        pre_swir = data['pre_swir']
        diff_swir = swir - pre_swir
        img = data['img']

        # ---- 获取 CAM ----
        with torch.no_grad():

            swir = swir.unsqueeze(0)
            pre_swir = pre_swir.unsqueeze(0)
            diff_swir = diff_swir.unsqueeze(0)

            x = torch.cat([swir, pre_swir, diff_swir], dim=0).unsqueeze(0)

            cams = model(x)[1]

        assert len(cams) >= 3, "模型输出的 CAM 数量不足 3 个"

        # === 只取 CAM #3 ===
        cam = cams[2].detach().cpu().numpy().squeeze()

        # === 归一化 ===
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # 转 uint8 才能 Otsu
        cam_uint8 = (cam * 255).astype(np.uint8)

        # === OTSU 阈值（自动阈值二值化） ===
        _, cam_bin = cv2.threshold(cam_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # === 保存 ===
        img_name = img_name[:-2]  # 保留文件名（按你原来的处理方式）
        save_path = os.path.join(save_root, f"{img_name}.png")

        cv2.imwrite(save_path, cam_bin)

        print(f"Saved (Otsu CAM): {save_path}")



if __name__ == "__main__":
    visualize_cams3()