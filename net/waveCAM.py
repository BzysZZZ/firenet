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
        self.stage_classifiers = nn.ModuleList([self.classifier1, self.classifier2, self.classifier3, self.classifier4])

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


import pywt
import numpy as np
from torchvision.models import resnet50


class WaveCAM(nn.Module):
    """WaveCAM 实现，基于自定义 ResNet-50 网络"""

    def __init__(self, base_net, wavelet='db1'):
        super(WaveCAM, self).__init__()
        self.base_net = base_net
        self.wavelet = wavelet  # 小波类型，例如 'db1' (Daubechies)

        # 注册钩子以获取特征图和梯度
        self.features = []
        self.gradients = []
        self._register_hooks()

    def _register_hooks(self):
        """为 stage4 注册前向和反向钩子以捕获特征图和梯度"""

        def forward_hook(module, input, output):
            self.features.append(output.detach())

        def backward_hook(module, grad_in, grad_out):
            self.gradients.append(grad_out[0].detach())

        # 针对 stage4（最后一个卷积层）注册钩子
        self.base_net.stage4.register_forward_hook(forward_hook)
        self.base_net.stage4.register_backward_hook(backward_hook)

    def _wavelet_transform(self, cam):
        """对 CAM 应用小波变换增强细节"""
        # 将 CAM 转换为 numpy 数组
        cam_np = cam.cpu().numpy()
        # 应用小波变换（单尺度分解）
        coeffs = pywt.dwt2(cam_np, self.wavelet)
        cA, (cH, cV, cD) = coeffs
        # 重构增强后的 CAM（仅保留近似系数以平滑噪声）
        cam_enhanced = pywt.idwt2((cA, (None, None, None)), self.wavelet)
        return torch.from_numpy(cam_enhanced).to(cam.device)

    def forward(self, x, target_class=None):
        """前向传播并生成 WaveCAM 热力图"""
        self.features = []
        self.gradients = []

        # 前向传播获取特征图和分类输出
        features, cls_logits = self.base_net(x)
        if target_class is None:
            target_class = cls_logits.argmax(dim=1).item()

        # 计算梯度
        self.base_net.zero_grad()
        cls_logits[0, target_class].backward()

        # 获取 stage4 的特征图和梯度
        feature = self.features[-1]  # 最后一个特征图 (B, C, H, W)
        gradient = self.gradients[-1]  # 对应梯度 (B, C, H, W)

        # 计算 CAM 权重（全局平均池化梯度）
        weights = torch.mean(gradient, dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam = torch.sum(weights * feature, dim=1)  # (B, H, W)

        # 归一化和激活
        cam = F.relu(cam)  # 仅保留正值
        cam = cam - cam.min()  # 归一化到 [0, 1]
        cam = cam / (cam.max() + 1e-8)

        # 应用小波变换增强 CAM
        cam = self._wavelet_transform(cam.squeeze(0)).unsqueeze(0)
        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[2:], mode='bilinear', align_corners=False).squeeze(1)

        # 再次归一化
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam, cls_logits

    def __call__(self, x, target_class=None):
        return self.forward(x, target_class)