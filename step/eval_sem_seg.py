"""
    该代码是早期使用四分标签和多物理指数的实验代码，现已废弃
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from misc import torchutils
from net.resnet import resnet50
from torchvision import transforms


class Multi_label_Net(nn.Module):

    def __init__(self, stride=16):
        super(Multi_label_Net, self).__init__()

        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        else:
            self.resnet50 = resnet50.resnet50(
                pretrained=True, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        # 分类器
        self.classifier1 = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])

    def generate_swir_weights(self, x_swir):
        x_min = x_swir.min()
        x_max = x_swir.max()
        x_norm = (x_swir - x_min) / (x_max - x_min + 1e-8)
        return x_norm


    def generate_indice(self, x):
        """
        生成6通道物理信息指标
        输入: x [B, C, H, W] - 多光谱图像
        输出: indices [B, 6, H, W] - 6种物理指标
        """
        # 假设输入有足够的波段，这里生成6个常用的植被和水体指标
        # 您可以根据实际波段配置调整
        b, c, h, w = x.shape
        indices = torch.zeros(b, 6, h, w, device=x.device, dtype=x.dtype)

        if c >= 10:  # 确保有足够的波段
            # NDVI (归一化植被指数)
            nir = x[:, 7, :, :]  # 近红外
            red = x[:, 3, :, :]  # 红光
            indices[:, 0, :, :] = (nir - red) / (nir + red + 1e-8)

            # NDWI (归一化水体指数)
            green = x[:, 2, :, :]  # 绿光
            indices[:, 1, :, :] = (green - nir) / (green + nir + 1e-8)

            # NBR (归一化燃烧比值)
            swir = x[:, -1, :, :]  # SWIR
            indices[:, 2, :, :] = (nir - swir) / (nir + swir + 1e-8)

            # EVI (增强植被指数)
            blue = x[:, 1, :, :]  # 蓝光
            indices[:, 3, :, :] = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)

            # SAVI (土壤调节植被指数)
            L = 0.5
            indices[:, 4, :, :] = ((nir - red) / (nir + red + L)) * (1 + L)

            # MNDWI (修正归一化水体指数)
            swir1 = x[:, 5, :, :] if c > 5 else swir  # SWIR1
            indices[:, 5, :, :] = (green - swir1) / (green + swir1 + 1e-8)
        else:
            # 如果波段不足，使用简单的归一化
            for i in range(min(6, c)):
                band = x[:, i, :, :]
                indices[:, i, :, :] = (band - band.min()) / (band.max() - band.min() + 1e-8)

        return indices

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier1(x)
        return x

    def train(self, mode=True):
        super().train(mode)

        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return list(self.backbone.parameters()), list(self.newly_added.parameters())


class PhysicsGuidedWeightGenerator(nn.Module):
    """物理信息引导的权重生成器"""

    def __init__(self, physics_channels=6, num_scales=4):
        super().__init__()
        self.physics_channels = physics_channels
        self.num_scales = num_scales

        # 物理信息处理网络
        self.physics_encoder = nn.Sequential(
            nn.Conv2d(physics_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化到1x1
            nn.Flatten()
        )

        # 生成多尺度权重
        self.weight_generator = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_scales),
            nn.Softmax(dim=1)  # 确保权重和为1
        )

    def forward(self, physics_input):
        """
        Args:
            physics_input: [B, 6, H, W] 物理信息输入
        Returns:
            weights: [B, num_scales] 每个尺度的权重
        """
        features = self.physics_encoder(physics_input)
        weights = self.weight_generator(features)
        return weights


class Multi_GradCAM(Multi_label_Net):
    def __init__(self, stride=16):
        super(Multi_GradCAM, self).__init__(stride=stride)

        self.feature_maps = []
        self.gradients = []
        self.hooks = []

        # 物理引导权重生成器
        self.physics_weight_generator = PhysicsGuidedWeightGenerator(
            physics_channels=6,
            num_scales=4
        )

        # 存储物理引导特征
        self.physics_guided_features = []

    def _register_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.feature_maps = []
        self.gradients = []

        def _store_features_hook(module, input, output):
            self.feature_maps.append(output)

        def _store_grads_hook(module, grad_in, grad_out):
            self.gradients.append(grad_out[0])

        stages = [self.stage1, self.stage2, self.stage3, self.stage4]
        for stage in stages:
            self.hooks.append(stage.register_forward_hook(_store_features_hook))
            self.hooks.append(stage.register_backward_hook(_store_grads_hook))

    def forward_features(self, x):
        """传统分支：原始的特征提取方式"""
        self.feature_maps = []
        x_swir = x[:, -1, :, :]
        swir_weight = self.generate_nbr_weights(x)
        guided_features = []

        x = self.stage1(x)
        h, w = x.shape[2], x.shape[3]
        weight = transforms.Resize((w, h))(swir_weight)
        weight = weight.unsqueeze(1)
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        x = self.stage2(x)
        h, w = x.shape[2], x.shape[3]
        weight = transforms.Resize((w, h))(swir_weight)
        weight = weight.unsqueeze(1)
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        x = self.stage3(x)
        h, w = x.shape[2], x.shape[3]
        weight = transforms.Resize((w, h))(swir_weight)
        weight = weight.unsqueeze(1)
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        x = self.stage4(x)
        h, w = x.shape[2], x.shape[3]
        weight = transforms.Resize((w, h))(swir_weight)
        weight = weight.unsqueeze(1)
        guided_feat = x * (1.0 + weight)
        guided_features.append(guided_feat)

        return guided_features, x

    def forward_physics_guided_features(self, x):
        """物理引导分支：使用6通道物理信息引导"""
        # 获取6通道物理信息
        physics_indices = self.generate_indice(x)  # [B, 6, H, W]

        # 生成权重
        physics_weights = self.physics_weight_generator(physics_indices)  # [B, 4]

        # 获取原始特征
        physics_guided_features = []

        x_feat = self.stage1(x)
        h, w = x_feat.shape[2], x_feat.shape[3]
        # 将物理权重应用到特征上
        weight_map = physics_weights[:, 0:1, None, None].expand(-1, -1, h, w)
        guided_feat = x_feat * (1.0 + weight_map)
        physics_guided_features.append(guided_feat)

        x_feat = self.stage2(x_feat)
        h, w = x_feat.shape[2], x_feat.shape[3]
        weight_map = physics_weights[:, 1:2, None, None].expand(-1, -1, h, w)
        guided_feat = x_feat * (1.0 + weight_map)
        physics_guided_features.append(guided_feat)

        x_feat = self.stage3(x_feat)
        h, w = x_feat.shape[2], x_feat.shape[3]
        weight_map = physics_weights[:, 2:3, None, None].expand(-1, -1, h, w)
        guided_feat = x_feat * (1.0 + weight_map)
        physics_guided_features.append(guided_feat)

        x_feat = self.stage4(x_feat)
        h, w = x_feat.shape[2], x_feat.shape[3]
        weight_map = physics_weights[:, 3:4, None, None].expand(-1, -1, h, w)
        guided_feat = x_feat * (1.0 + weight_map)
        physics_guided_features.append(guided_feat)

        return physics_guided_features, x_feat

    def forward(self, x):
        self._register_hooks()
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        mid = x.shape[2] // 2
        x_tl = x[:, :, :mid, :mid]
        x_tr = x[:, :, :mid, mid:]
        x_bl = x[:, :, mid:, :mid]
        x_br = x[:, :, mid:, mid:]

        x = torchutils.gap2d(x, keepdims=True)
        x1 = self.classifier1(x)

        x_tl = torchutils.gap2d(x_tl, keepdims=True)
        x_tr = torchutils.gap2d(x_tr, keepdims=True)
        x_bl = torchutils.gap2d(x_bl, keepdims=True)
        x_br = torchutils.gap2d(x_br, keepdims=True)

        cls_tl = self.classifier2(x_tl)
        cls_tr = self.classifier2(x_tr)
        cls_bl = self.classifier2(x_bl)
        cls_br = self.classifier2(x_br)

        return x1, cls_tl, cls_tr, cls_bl, cls_br

    def generate_traditional_gradcam(self, x, class_idx=0):
        """生成传统Grad-CAM (MAX合并多尺度)"""
        self.eval()

        # 注册hooks并进行前向传播
        self._register_hooks()
        x.requires_grad_(True)
        logits = self.forward(x)[0]

        if class_idx == 0:
            target = torch.ones_like(logits) - logits
        else:
            target = logits

        self.zero_grad()
        logits.backward(gradient=target, retain_graph=True)

        # 获取传统引导特征
        guided_features, _ = self.forward_features(x)

        stage_cams = []
        self.gradients.reverse()

        # 生成各尺度的Grad-CAM
        for i, (feat, grad) in enumerate(zip(guided_features, self.gradients)):
            feat_copy = feat.detach().clone()
            grad_copy = grad.detach().clone()
            weights = grad_copy.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feat_copy).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            if cam.max() > 0:
                cam = cam / cam.max()

            cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
            stage_cams.append(cam)

        # MAX合并
        batch_size = x.size(0)
        combined_cam = torch.zeros((batch_size, 1, x.size(2), x.size(3)), device=x.device)

        for b in range(batch_size):
            for cam in stage_cams:
                combined_cam[b] = torch.max(combined_cam[b], cam[b])

        return combined_cam.detach()

    def generate_physics_guided_gradcam(self, x, class_idx=0):
        """生成物理引导的Grad-CAM"""
        self.eval()

        # 注册hooks并进行前向传播
        self._register_hooks()
        x.requires_grad_(True)
        logits = self.forward(x)[0]

        if class_idx == 0:
            target = torch.ones_like(logits) - logits
        else:
            target = logits

        self.zero_grad()
        logits.backward(gradient=target, retain_graph=True)

        # 获取物理引导特征
        physics_guided_features, _ = self.forward_physics_guided_features(x)

        stage_cams = []
        self.gradients.reverse()

        # 生成各尺度的Grad-CAM
        for i, (feat, grad) in enumerate(zip(physics_guided_features, self.gradients)):
            feat_copy = feat.detach().clone()
            grad_copy = grad.detach().clone()
            weights = grad_copy.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feat_copy).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            if cam.max() > 0:
                cam = cam / cam.max()

            cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
            stage_cams.append(cam)

        # MAX合并
        batch_size = x.size(0)
        combined_cam = torch.zeros((batch_size, 1, x.size(2), x.size(3)), device=x.device)

        for b in range(batch_size):
            for cam in stage_cams:
                combined_cam[b] = torch.max(combined_cam[b], cam[b])

        return combined_cam.detach()

    def generate_dual_gradcam(self, x):
        """生成双分支Grad-CAM对比"""
        self.eval()

        try:
            final_cams = torch.zeros((x.size(0), 4, x.size(2), x.size(3)), device=x.device)

            for class_idx in range(2):
                # 传统Grad-CAM
                traditional_cam = self.generate_traditional_gradcam(x, class_idx)
                final_cams[:, class_idx * 2:class_idx * 2 + 1] = traditional_cam

                # 物理引导Grad-CAM
                physics_cam = self.generate_physics_guided_gradcam(x, class_idx)
                final_cams[:, class_idx * 2 + 1:class_idx * 2 + 2] = physics_cam

            return final_cams.detach()

        finally:
            # 清理hooks
            for hook in self.hooks:
                hook.remove()
            self.hooks = []
            self.feature_maps = []
            self.gradients = []

            import gc
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # 保留原有的generate_gradcam方法以保持兼容性
    def generate_gradcam(self, x):
        """原有的generate_gradcam方法，现在返回传统分支的结果"""
        self.eval()

        try:
            final_cams = torch.zeros((x.size(0), 2, x.size(2), x.size(3)), device=x.device)
            for class_idx in range(2):
                traditional_cam = self.generate_traditional_gradcam(x, class_idx)
                final_cams[:, class_idx:class_idx + 1] = traditional_cam

            return final_cams.detach()

        finally:
            for hook in self.hooks:
                hook.remove()
            self.hooks = []
            self.feature_maps = []
            self.gradients = []

            import gc
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None


class DualGradCAMLoss(nn.Module):
    """双分支Grad-CAM损失函数"""

    def __init__(self, alpha=1.0, beta=1.0, gamma=0.1):
        super().__init__()
        self.alpha = alpha  # 传统Grad-CAM权重
        self.beta = beta  # 分类损失权重
        self.gamma = gamma  # 两个Grad-CAM差值权重
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, model_output, target, model, x_input):
        """
        计算总损失：分类损失 + 两个Grad-CAM差值损失

        Args:
            model_output: 模型输出 (x1, cls_tl, cls_tr, cls_bl, cls_br)
            target: 真实标签
            model: 网络模型
            x_input: 输入图像
        """
        x1, cls_tl, cls_tr, cls_bl, cls_br = model_output

        # 分类损失
        classification_loss = self.bce_loss(x1.squeeze(), target.float())

        # 计算两个分支的Grad-CAM差值损失
        gradcam_diff_loss = 0.0

        try:
            for class_idx in range(2):
                # 生成两个分支的Grad-CAM
                traditional_cam = model.generate_traditional_gradcam(x_input, class_idx)
                physics_cam = model.generate_physics_guided_gradcam(x_input, class_idx)

                # 计算差值损失
                diff_loss = F.mse_loss(traditional_cam, physics_cam)
                gradcam_diff_loss += diff_loss

            gradcam_diff_loss = gradcam_diff_loss / 2  # 平均两个类别的损失

        except Exception as e:
            print(f"Warning: Could not compute Grad-CAM difference loss: {e}")
            gradcam_diff_loss = 0.0

        # 总损失
        total_loss = (self.beta * classification_loss +
                      self.gamma * gradcam_diff_loss)

        return total_loss, classification_loss, gradcam_diff_loss


# 使用示例
def train_with_dual_gradcam():
    """训练示例"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建模型
    model = Multi_GradCAM(stride=16).to(device)

    # 创建损失函数
    criterion = DualGradCAMLoss(alpha=1.0, beta=1.0, gamma=0.1)

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 示例训练循环
    model.train()

    # 模拟数据
    batch_size = 4
    x = torch.randn(batch_size, 10, 224, 224).to(device)  # 10个波段
    target = torch.randint(0, 2, (batch_size,)).to(device)

    # 前向传播
    optimizer.zero_grad()
    output = model(x)

    # 计算损失
    total_loss, cls_loss, gradcam_loss = criterion(output, target, model, x)

    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"Classification Loss: {cls_loss.item():.4f}")
    print(f"Grad-CAM Difference Loss: {gradcam_loss.item():.4f}")

    # 反向传播
    total_loss.backward()
    optimizer.step()


def visualize_dual_gradcam_comparison(model, x_input, class_idx=0):
    """可视化双分支Grad-CAM对比"""
    import matplotlib.pyplot as plt

    model.eval()

    with torch.no_grad():
        # 生成两个分支的Grad-CAM
        traditional_cam = model.generate_traditional_gradcam(x_input, class_idx)
        physics_cam = model.generate_physics_guided_gradcam(x_input, class_idx)

        # 转换为numpy用于可视化
        trad_cam = traditional_cam[0, 0].cpu().numpy()
        phys_cam = physics_cam[0, 0].cpu().numpy()

        # 可视化
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(trad_cam, cmap='jet')
        axes[0].set_title(f'Traditional Grad-CAM (Class {class_idx})')
        axes[0].axis('off')

        axes[1].imshow(phys_cam, cmap='jet')
        axes[1].set_title(f'Physics-Guided Grad-CAM (Class {class_idx})')
        axes[1].axis('off')

        # 显示差值
        diff = np.abs(trad_cam - phys_cam)
        axes[2].imshow(diff, cmap='hot')
        axes[2].set_title('Absolute Difference')
        axes[2].axis('off')

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # 运行训练示例
    train_with_dual_gradcam()