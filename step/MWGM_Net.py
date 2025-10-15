import torch
import torch.nn as nn
import torch.nn.functional as F

import voc12.datasetloader
from misc import torchutils
from net import resnet50


class MWGM_Net(nn.Module):
    """训练专用网络（不包含Grad-CAM相关逻辑）"""

    def __init__(self, stride=16):
        super(MWGM_Net, self).__init__()

        self.swir_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU()
        )

        # 主干网络构建
        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1)
        else:
            self.resnet50 = resnet50.resnet50(
                pretrained=False, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1)

        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        # 分类器
        self.classifier = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.newly_added = nn.ModuleList([self.classifier])

    def generate_swir_weights(self, x_swir):
        """生成SWIR物理引导权重"""
        x_min = x_swir.min()
        x_max = x_swir.max()
        x_norm = (x_swir - x_min) / (x_max - x_min + 1e-8)  # 防止除零
        return x_norm

    def forward(self, x):

        # 特征提取
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        # 分类
        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier(x)
        # return x.view(-1,2)
        return x

    def train(self, mode=True):
        """训练模式设置"""
        super().train(mode)
        # 冻结部分参数
        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return (list(self.backbone.parameters()), list(self.newly_added.parameters()))


import numpy as np
import os


class MWGM_GradCAM(MWGM_Net):
    """GradCAM计算类，继承自MWGM_Net"""

    def __init__(self, stride=16):
        super(MWGM_GradCAM, self).__init__(stride=stride)

        # 存储中间特征和梯度
        self.feature_maps = []
        self.gradients = []

        # 为四个阶段创建钩子
        self.hooks = []

    def _register_hooks(self):
        """注册前向和反向传播的钩子函数"""
        # 清除之前的钩子
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

        # 重置特征和梯度存储
        self.feature_maps = []
        self.gradients = []

        def _store_features_hook(module, input, output):
            self.feature_maps.append(output)

        def _store_grads_hook(module, grad_in, grad_out):
            self.gradients.append(grad_out[0])

        # 为四个阶段注册前向和反向钩子
        stages = [self.stage1, self.stage2, self.stage3, self.stage4]
        for stage in stages:
            self.hooks.append(stage.register_forward_hook(_store_features_hook))
            self.hooks.append(stage.register_backward_hook(_store_grads_hook))

    """
    def forward_features(self, x,y):
        
        # 清除之前的特征
        self.feature_maps = []

        # 提取SWIR通道
        x_swir = x[:, -1:, :, :]  # 取第10通道作为物理引导
        # swir_weights = self.generate_swir_weights(x_swir.squeeze(1).unsqueeze(1))
        swir_weights=y

        # 多级特征提取
        guided_features = []

        x = self.stage1(x)
        # 调整权重图尺寸
        h, w = x.shape[2], x.shape[3]
        weight = F.interpolate(swir_weights, size=(h, w), mode='bilinear', align_corners=False)
        # 应用物理引导
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        x = self.stage2(x)
        h, w = x.shape[2], x.shape[3]
        weight = F.interpolate(swir_weights, size=(h, w), mode='bilinear', align_corners=False)
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        x = self.stage3(x)
        h, w = x.shape[2], x.shape[3]
        weight = F.interpolate(swir_weights, size=(h, w), mode='bilinear', align_corners=False)
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        x = self.stage4(x)
        h, w = x.shape[2], x.shape[3]
        weight = F.interpolate(swir_weights, size=(h, w), mode='bilinear', align_corners=False)
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        return guided_features, x
    """
    def forward(self, x):
        """前向传播"""
        # 注册钩子
        self._register_hooks()

        # 多级特征提取
        x = self.stage1(x)
        x = self.stage2(x)
        x_feat=x.clone()
        x_feat=torchutils.gap2d(x_feat,keepdims=False)
        x = self.stage3(x)
        x = self.stage4(x)  # [B,2048,16,16]

        # 分类
        x = torchutils.gap2d(x, keepdims=True)  # [B,2048,1,1]
        x = self.classifier(x)  # [B,1,1,1]


        # return x.view(-1, 2)
        return x,x_feat

    def generate_gradcam(self, x):
        """
        计算两个类别的Grad-CAM并合并

        参数:
        - x: 输入图像 [B, C, H, W]

        返回:
        - final_cams: 包含两个类别的最终CAM [B, 2, H, W]
        """
        # 确保处于评估模式
        self.eval()

        try:
            # 准备存储两个类别的最终CAM
            final_cams = torch.zeros((x.size(0), 2, x.size(2), x.size(3)), device=x.device)

            # 分别处理两个类别 (0和1)
            for class_idx in range(2):
                # 注册钩子（每次处理新类别时重新注册）
                self._register_hooks()

                # 输入需要梯度
                x.requires_grad = True

                # 前向传播
                logits = self.forward(x)  # 现在logits形状为[batch]

                # 根据类别创建目标梯度
                # 对于二分类问题，可以将目标设置为:
                # 类别0: 1-logits（减小当前输出）
                # 类别1: logits（增大当前输出）
                if class_idx == 0:
                    target = torch.ones_like(logits) - logits
                else:
                    target = logits

                # 反向传播
                self.zero_grad()
                logits.backward(gradient=target, retain_graph=(class_idx == 0))  # 第一次需要保留计算图

                # 计算每个阶段的Grad-CAM
                stage_cams = []
                self.gradients.reverse()

                for i, (feat, grad) in enumerate(zip(self.feature_maps, self.gradients)):
                    # 计算特征图的权重
                    feat_copy = feat.detach().clone()
                    grad_copy = grad.detach().clone()

                    weights = grad_copy.mean(dim=(2, 3), keepdim=True)

                    # 计算加权的特征图
                    cam = (weights * feat_copy).sum(dim=1, keepdim=True)

                    # 应用ReLU激活函数
                    cam = F.relu(cam)

                    # 归一化
                    if cam.max() > 0:
                        cam = cam / cam.max()

                    # 调整为输入图像大小
                    cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)

                    stage_cams.append(cam)

                    del feat_copy, grad_copy, weights, cam

                # 取四个阶段的最大值
                batch_size = x.size(0)
                combined_cam = torch.zeros((batch_size, 1, x.size(2), x.size(3)), device=x.device)

                for b in range(batch_size):
                    for cam in stage_cams:
                        combined_cam[b] = torch.max(combined_cam[b], cam[b])

                # 存储当前类别的最终CAM
                final_cams[:, class_idx:class_idx + 1] = combined_cam

                del stage_cams, combined_cam

                # 清除当前类别的梯度和特征
                if x.grad is not None:
                    x.grad.zero_()
                self.feature_maps = []
                self.gradients = []

            # 最终清理
            for hook in self.hooks:
                hook.remove()
            self.hooks = []

            return final_cams.detach()  # 分离计算图，确保没有梯度连接

        finally:
            for hook in self.hooks:
                hook.remove()
            self.hooks = []
            self.feature_maps = []
            self.gradients = []

            # 强制进行垃圾回收
            import gc
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None



