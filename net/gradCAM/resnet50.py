import torch
import torch.nn as nn

import torch.nn.functional as F
from net.loss_function import BCEDiceLoss
import voc12.datasetloader
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from misc import pyutils, torchutils
from apex import amp

target_size = (256, 256)

import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo



class FixedBatchNorm(nn.BatchNorm2d):
    def forward(self, input):
        return F.batch_norm(input, self.running_mean, self.running_var, self.weight, self.bias,
                            training=False, eps=self.eps)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = FixedBatchNorm(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=dilation, bias=False, dilation=dilation)
        self.bn2 = FixedBatchNorm(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = FixedBatchNorm(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, strides=(2, 2, 2, 2), dilations=(1, 1, 1, 1)):
        self.inplanes = 64
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(10, 64, kernel_size=7, stride=strides[0], padding=3,
                               bias=False)
        self.bn1 = FixedBatchNorm(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1, dilation=dilations[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=strides[1], dilation=dilations[1])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=strides[2], dilation=dilations[2])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=strides[3], dilation=dilations[3])
        self.inplanes = 1024

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, 1)  # 二分类输出1个logit

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                FixedBatchNorm(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample, dilation=1)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


def resnet50(**kwargs):

    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

val_losses = {'loss': []}
train_losses = {'loss': []}

def train_resnet():
    learning_rate = 0.0008
    epochs = 120
    weight_decay = 1e-4
    batch_size = 32

    # -----------------------
    # 1. 初始化模型
    # -----------------------
    model = resnet50()          # 调用你 10 通道 resnet50
    model.to(device)

    # -----------------------
    # 2. 数据集
    # -----------------------
    train_dataset = voc12.datasetloader.MultiTemporalDataset(
        "E:/DWSLNet-main/voc12/train_mul_re.txt", mode=10
    )
    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=8, pin_memory=True, drop_last=True
    )

    val_dataset = voc12.datasetloader.MultiTemporalDataset(
        "E:/DWSLNet-main/voc12/val_mul_re.txt", mode=10
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=8, pin_memory=False, drop_last=False
    )

    # -----------------------
    # 3. 优化器
    # -----------------------
    max_step = (len(train_dataset) // batch_size) * epochs

    # 如果你没有实现 trainable_parameters，则替换成：
    # param_group = [{'params': model.parameters()}]
    param_group = model.parameters()

    optimizer = torchutils.PolyOptimizer(
        [{'params': param_group, 'lr': learning_rate, 'weight_decay': weight_decay}],
        lr=learning_rate, weight_decay=weight_decay, max_step=max_step
    )

    # 混合精度
    model, optimizer = amp.initialize(model, optimizer, opt_level="O2")

    # -----------------------
    # 4. 损失函数
    # -----------------------
    loss_fn = nn.BCEWithLogitsLoss()

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()

    model.train()

    for ep in range(epochs):
        print(f"Epoch {ep + 1}/{epochs}")
        ep_losses = []

        for step, pack in enumerate(train_dataloader):
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True).float().view(-1,1)

            # -----------------------
            # 5. 前向传播
            # -----------------------
            logit = model(img)  # <-- ResNet50 只返回 logit

            # logit: (B,1)
            loss = loss_fn(logit, label)

            optimizer.zero_grad()

            # -----------------------
            # 6. 反向传播
            # -----------------------
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            avg_meter.add({'loss': loss.item()})
            ep_losses.append(loss.item())

            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print(
                    f"step:{optimizer.global_step - 1:5d}/{max_step:5d} "
                    f"loss:{avg_meter.pop('loss'):.4f} "
                    f"lr:{optimizer.param_groups[-1]['lr']:.7f} "
                    f"etc:{timer.str_estimated_complete()}",
                    flush=True
                )

        train_losses['loss'].append(sum(ep_losses) / len(ep_losses))

        validate_basenet(model, val_dataloader)
        timer.reset_stage()

        # -----------------------
        # 7. 保存模型
        # -----------------------
        torch.save(model.state_dict(), f"F:/dict/resnet50_new/resnet_{ep}.pth")

    torch.cuda.empty_cache()

    plt.figure()
    plt.plot(train_losses['loss'], label='Train Loss')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.legend()
    plt.savefig("E:/DWSLNet-main/dict/waveCAM_resnet50.png")


def validate_basenet(model, data_loader):
    print("validating ...", flush=True)
    loss_fn = nn.BCEWithLogitsLoss()
    val_loss_meter = pyutils.AverageMeter('loss')

    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True)

            logit = model(img)

            loss = loss_fn(logit, label.float())
            val_loss_meter.add({'loss': loss.item()})

    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    print(f"loss:{val_losses['loss'][-1]:.4f}")

if __name__ == '__main__':
    train_resnet()