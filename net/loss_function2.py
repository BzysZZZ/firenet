import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.losses.ssim import ssim_loss
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
import os


class WeightDiceLoss(nn.Module):
    def __init__(self, pos_weight=1.0, smooth=1.0, reduction='mean'):
        super(WeightDiceLoss, self).__init__()
        self.pos_weight = pos_weight
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        fire_probs = probs[:, 0]
        fire_targets = targets[:, 0]

        intersection = (fire_probs * fire_targets).sum()
        union = fire_probs.sum() + fire_targets.sum()

        dice_pos = (2. + intersection + self.smooth) / (union + self.smooth)
        dice_neg = (2 * (union - intersection) + self.smooth) / (
                2. * (1 - fire_targets).sum() - union + 2. * intersection + self.smooth
        )

        weighted_dice = (self.pos_weight * dice_pos + dice_neg) / (self.pos_weight + 1)
        loss = 1 - weighted_dice

        if self.reduction == 'mean':
            return loss
        elif self.reduction == 'sum':
            return loss * logits.size(0)
        else:
            return loss.view(1)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, reduction='mean'):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, logits, targets):
        # 压缩logits的冗余维度 [batch,1,1,1] -> [batch]
        probs = torch.sigmoid(logits.squeeze())  # 使用sigmoid处理二分类

        # 确保targets为浮点型并压缩维度 [batch,1] -> [batch]
        targets = targets.float().squeeze()

        # 计算交集和并集
        intersection = (probs * targets).sum()
        union = (probs + targets).sum()

        # 计算Dice系数
        dice_coef = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice_coef

        # 按需聚合损失
        if self.reduction == 'mean':
            return dice_loss
        elif self.reduction == 'sum':
            return dice_loss * logits.size(0)
        else:
            return dice_loss.unsqueeze(0)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        fire_probs = probs[:, 1]
        fire_targets = targets[:, 1]

        # Focal Loss核心：降低易分样本的权重
        pt = fire_probs * fire_targets + (1 - fire_probs) * (1 - fire_targets)
        loss = -self.alpha * (1 - pt) ** self.gamma * torch.log(pt + 1e-10)

        return loss.mean()


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=1.5, dice_weight=0.6, smooth=1.0):
        super(FocalDiceLoss, self).__init__()
        self.alpha = alpha  # 控制正类权重
        self.gamma = gamma  # 调节难易样本权重
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        # Focal Loss部分
        probs = torch.softmax(logits, dim=1)
        fire_probs = probs[:, 1]
        fire_targets = targets[:, 1]

        # 计算focal loss (关注困难样本)
        pt = fire_probs * fire_targets + (1 - fire_probs) * (1 - fire_targets)
        focal_weight = (1 - pt) ** self.gamma
        alpha_weight = self.alpha * fire_targets + (1 - self.alpha) * (1 - fire_targets)
        focal_loss = -alpha_weight * focal_weight * torch.log(pt + 1e-10)
        focal_loss = focal_loss.mean()

        # Dice Loss部分
        intersection = (fire_probs * fire_targets).sum()
        dice_coef = (2. * intersection + self.smooth) / (
                fire_probs.sum() + fire_targets.sum() + self.smooth
        )
        dice_loss = 1 - dice_coef

        # 组合损失
        return (1 - self.dice_weight) * focal_loss + self.dice_weight * dice_loss


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, reduction='mean', dice_weight=1.0, bce_weight=10.0):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        # 压缩logits的冗余维度 [batch,1,1,1] -> [batch]
        logits = logits.squeeze()
        probs = torch.sigmoid(logits)  # 使用sigmoid处理二分类

        # 确保targets为浮点型并压缩维度 [batch,1] -> [batch]
        targets = targets.squeeze()

        # 计算交集和并集
        intersection = (probs * targets).sum()
        union = (probs + targets).sum()

        # 计算Dice系数
        dice_coef = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice_coef

        bce_fn = nn.BCEWithLogitsLoss(reduction='mean')
        bce_loss = bce_fn(logits, targets)

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class WaterMatchingCAMLoss(nn.Module):
    def __init__(self, lambda_ntc=0.3, bce_dice_config=None):
        super().__init__()
        # 使用BCEDiceLoss替代CrossEntropyLoss
        if bce_dice_config is None:
            bce_dice_config = {}
        self.ce_loss = BCEDiceLoss(**bce_dice_config)
        self.mse_loss = nn.MSELoss()
        self.lambda_ntc = lambda_ntc

    def forward(self, logits, labels, features, prev_features, batch_labels):
        """
        logits: 分类网络输出的logits，形状为[batch_size, 1]（二分类）
        labels: 图像级标签，形状为[batch_size, 1]或[batch_size]
        features: 当前批次的特征，形状为[batch_size, feature_dim]
        prev_features: 前一批次的特征，形状为[batch_size, feature_dim]
        batch_labels: 批次内每个样本的标签，用于计算Gate函数
        """
        # 调整标签形状以匹配BCEDiceLoss的期望输入
        if labels.dim() == 1:
            labels = labels.unsqueeze(1)

        # 使用BCEDiceLoss计算损失
        ce_loss = self.ce_loss(logits, labels.float())
        ntc_loss = self.calculate_ntc_loss(features, prev_features, batch_labels)
        total_loss = ce_loss + self.lambda_ntc * ntc_loss
        return total_loss

    def calculate_ntc_loss(self, features, prev_features, batch_labels):
        batch_size = features.size(0)
        ntc_loss = 0.0
        valid_pairs = 0

        for b in range(1, batch_size):
            y_b = batch_labels[b]
            y_prev = batch_labels[b - 1]
            if y_b != y_prev:
                valid_pairs += 1
                ntc_loss += self.mse_loss(features[b], prev_features[b - 1])

        if valid_pairs > 0:
            ntc_loss = ntc_loss / valid_pairs
        else:
            ntc_loss = 0.0
        return ntc_loss


import torch
import torch.nn as nn
import torch.nn.functional as F


class FireNetLoss(nn.Module):
    def __init__(self, lambda_edge=0.5, lambda_weight=0.1, lambda_diversity=0.05, save_dir="loss_plots"):
        super(FireNetLoss, self).__init__()
        self.lambda_edge = lambda_edge
        self.lambda_weight = lambda_weight
        self.lambda_diversity = lambda_diversity
        self.bce_loss = nn.BCELoss()
        self.mse_loss = nn.MSELoss()
        # 初始化损失记录列表
        self.loss_regression_history = []
        self.loss_edge_history = []
        self.loss_weight_history = []
        self.loss_diversity_history = []
        self.total_loss_history = []
        # 保存绘图的目录
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def compute_gradient(self, cam):
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_x = sobel_x.to(cam.device)
        sobel_y = sobel_y.to(cam.device)

        grad_x = F.conv2d(cam, sobel_x, padding=1)
        grad_y = F.conv2d(cam, sobel_y, padding=1)
        gradient = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        return gradient

    def forward(self, mean_cam, guided_cam, weights, trainable_weight, record=True):
        """
        mean_cam: [B, 1, H, W], backbone 生成的监督 CAM
        guided_cam: [B, 1, H, W], 指数权重生成的融合 CAM
        weights: List of [w_1, w_2, w_3, w_4, w_5], 每个 w_i 是 List of 4 tensors [B, 1, H_i, W_i]
        trainable_weight: 可学习的融合权重
        record: 是否记录损失值到历史列表
        """
        # 1. 回归损失
        loss_regression = self.bce_loss(guided_cam, mean_cam.detach()) + 0.5 * self.mse_loss(guided_cam,
                                                                                             mean_cam.detach())

        # 2. 边缘增强损失
        grad_guided = self.compute_gradient(guided_cam)
        grad_mean = self.compute_gradient(mean_cam.detach())
        mask = (mean_cam > 0.5).float()
        loss_edge = self.mse_loss(grad_guided * mask, grad_mean * mask)

        # 3. 指数权重正则化
        loss_weight = 0.0
        for w_i in weights:
            for w in w_i:
                loss_weight += torch.mean(w * (1 - w))
        loss_weight = -loss_weight / len(weights)

        # 4. 多样性损失
        normalized_weights = F.softmax(trainable_weight, dim=0)
        loss_diversity = -torch.sum(normalized_weights * torch.log(normalized_weights + 1e-8))

        # 总损失
        total_loss = (
                loss_regression
                + self.lambda_edge * loss_edge
                + self.lambda_weight * loss_weight
                + self.lambda_diversity * loss_diversity
        )

        # 记录损失值（每个 batch 的平均值）
        if record:
            self.total_loss_history.append(total_loss.item())
            self.loss_regression_history.append(loss_regression.item())
            self.loss_edge_history.append(loss_edge.item())
            self.loss_weight_history.append(loss_weight.item())
            self.loss_diversity_history.append(loss_diversity.item())

        return total_loss

    def plot_loss_trends(self, epochs, save_name="loss_trends.png"):
        """
        绘制每个 epoch 的损失趋势图
        epochs: 总 epoch 数
        save_name: 保存图像的文件名
        """
        # 设置 Matplotlib 支持中文
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        # 计算每个 epoch 的平均损失
        epoch_losses = {
            'total_loss': [],
            'regression': [],
            'edge': [],
            'weight': [],
            'diversity': []
        }
        batches_per_epoch = len(self.total_loss_history) // epochs
        for i in range(epochs):
            start_idx = i * batches_per_epoch
            end_idx = (i + 1) * batches_per_epoch
            epoch_losses['total_loss'].append(sum(self.total_loss_history[start_idx:end_idx]) / batches_per_epoch)
            epoch_losses['regression'].append(sum(self.loss_regression_history[start_idx:end_idx]) / batches_per_epoch)
            epoch_losses['edge'].append(sum(self.loss_edge_history[start_idx:end_idx]) / batches_per_epoch)
            epoch_losses['weight'].append(sum(self.loss_weight_history[start_idx:end_idx]) / batches_per_epoch)
            epoch_losses['diversity'].append(sum(self.loss_diversity_history[start_idx:end_idx]) / batches_per_epoch)

        # 绘制趋势图
        plt.figure(figsize=(12, 8))
        plt.plot(range(1, epochs + 1), epoch_losses['total_loss'], label='总损失')
        plt.plot(range(1, epochs + 1), epoch_losses['regression'], label='回归损失')
        plt.plot(range(1, epochs + 1), epoch_losses['edge'], label='边缘损失')
        plt.plot(range(1, epochs + 1), epoch_losses['weight'], label='权重正则化损失')
        plt.plot(range(1, epochs + 1), epoch_losses['diversity'], label='多样性损失')

        plt.xlabel('Epoch')
        plt.ylabel('损失值')
        plt.title('各损失随 Epoch 的变化趋势')
        plt.legend()
        plt.grid(True)

        # 保存图像
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"损失趋势图已保存至: {save_path}")


class GaussianBlur(nn.Module):
    """简化的高斯模糊层，适用于单通道输入"""

    def __init__(self, kernel_size=5, sigma=1.0, pad_mode='reflect'):
        super().__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.pad_mode = pad_mode

        # 验证核大小是否为奇数
        assert kernel_size % 2 == 1, "Kernel size must be odd"

    def forward(self, x):
        """应用高斯模糊，输入为单通道特征图"""
        # 确保输入是单通道
        if x.shape[1] != 1:
            raise ValueError("Input must be single-channel (channels=1)")

        # 动态创建高斯核
        coords = torch.arange(self.kernel_size, device=x.device) - self.kernel_size // 2
        x_coord = coords.unsqueeze(0)
        y_coord = coords.unsqueeze(1)

        kernel = torch.exp(-(x_coord ** 2 + y_coord ** 2) / (2 * self.sigma ** 2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, self.kernel_size, self.kernel_size)  # [1, 1, size, size]

        # 计算填充
        pad_size = self.kernel_size // 2

        # 应用填充
        if self.pad_mode == 'constant':
            x_padded = F.pad(x, (pad_size, pad_size, pad_size, pad_size), mode='constant', value=0)
        else:
            x_padded = F.pad(x, (pad_size, pad_size, pad_size, pad_size), mode=self.pad_mode)

        # 应用卷积
        blurred = F.conv2d(x_padded, kernel, padding=0)
        return blurred


class LossFunction1(nn.Module):
    def __init__(self, lamda_low=0.2, lamda_high=1.0, lambda_detail=0.5, lambda_diff=0.2, low_threshold=100,
                 high_threshold=300):
        super().__init__()
        self.low_threshold = low_threshold
        self.lamda_low = lamda_low
        self.lamda_high = lamda_high
        self.high_threshold = high_threshold
        self.lambda_diff = lambda_diff
        self.blur = GaussianBlur(kernel_size=5, sigma=1.0)
        self.grad_kernel_x = torch.tensor([[[[1, 0, -1]]]], dtype=torch.float32)
        self.grad_kernel_y = torch.tensor([[[[1], [0], [-1]]]], dtype=torch.float32)
        self.lambda_detail = lambda_detail

    def forward(self, A, B):
        # 确保输入是单通道
        if A.shape[1] != 1 or B.shape[1] != 1:
            raise ValueError("Inputs must be single-channel (channels=1)")

        low_mask = (A < self.low_threshold).float()
        loss_low = F.l1_loss(A * low_mask, B * low_mask)

        B_high = B - self.blur(B)
        grad_kernel_x = self.grad_kernel_x.to(A.device)
        grad_kernel_y = self.grad_kernel_y.to(A.device)

        grad_x = F.conv2d(B_high, grad_kernel_x, padding=(0, 1))
        grad_y = F.conv2d(B_high, grad_kernel_y, padding=(1, 0))
        # loss_detail = -(grad_x.abs().mean() + grad_y.abs().mean())

        high_mask = (A > self.high_threshold).float()
        loss_high = F.l1_loss(A * high_mask, B * high_mask)
        diff = (A - B).abs()
        loss_diff = torch.relu(0.05 - diff * high_mask).mean()

        total_loss = (
            # self.lambda_content * loss_content +
                self.lamda_high * loss_high +
                self.lamda_low * loss_low +
                self.lambda_diff * loss_diff
            # self.lambda_detail * loss_detail
        )
        return total_loss


def threshold_guided_loss(constrained_cam, binary_mask, target_mask):
    fire_region = (target_mask > 0.5).float()
    fire_loss = -torch.mean(fire_region * torch.log(constrained_cam + 1e-8))

    non_fire_region = 1.0 - fire_region
    non_fire_loss = -torch.mean(non_fire_region * torch.log(1.0 - constrained_cam + 1e-8))
    total_loss = fire_loss + 0.5 * non_fire_loss
    return total_loss


class LossFunction(nn.Module):
    def __init__(self, lamda_low=1.0, lamda_high=1.0, lambda_detail=0.0, lambda_diff=0.2, low_threshold=0.2,
                 high_threshold=0.7):
        super().__init__()
        self.low_threshold = low_threshold
        self.lamda_low = lamda_low
        self.lamda_high = lamda_high
        self.high_threshold = high_threshold
        self.lambda_diff = lambda_diff
        self.blur = GaussianBlur(kernel_size=5, sigma=1.0)
        self.grad_kernel_x = torch.tensor([[[[1, 0, -1]]]], dtype=torch.float32)
        self.grad_kernel_y = torch.tensor([[[[1], [0], [-1]]]], dtype=torch.float32)
        self.lambda_detail = lambda_detail

        # 记录epoch级别的loss历史
        self.epoch_loss_history = {
            'epochs': [],
            'loss_low': [],
            'loss_high': [],
            'loss_diff': [],
            'total_loss': []
        }

        # 记录当前epoch内的loss累积（用于计算平均值）
        self.current_epoch_losses = {
            'loss_low': [],
            'loss_high': [],
            'loss_diff': [],
            'total_loss': []
        }

    @staticmethod
    def masked_l1(a, b, mask):
        valid = mask.sum()
        if valid.item() < 1:
            return torch.tensor(0.0, device=a.device, dtype=a.dtype)
        return (torch.abs(a - b) * mask).sum() / (valid + 1e-8)

    def forward(self, A, B):
        # 确保输入是单通道
        if A.shape[1] != 1 or B.shape[1] != 1:
            raise ValueError("Inputs must be single-channel (channels=1)")

        A = A.float()
        B = B.float()
        A = (A - A.amin(dim=(2, 3), keepdim=True)) / (A.amax(dim=(2, 3), keepdim=True) - A.amin(dim=(2, 3), keepdim=True) + 1e-8)
        B = (B - B.amin(dim=(2, 3), keepdim=True)) / (B.amax(dim=(2, 3), keepdim=True) - B.amin(dim=(2, 3), keepdim=True) + 1e-8)

        # 计算各个loss组件
        low_mask = (A < self.low_threshold).float()
        loss_low = self.masked_l1(A, B, low_mask)

        B_high = B - self.blur(B)
        grad_kernel_x = self.grad_kernel_x.to(A.device)
        grad_kernel_y = self.grad_kernel_y.to(A.device)

        grad_x = F.conv2d(B_high, grad_kernel_x, padding=(0, 1))
        grad_y = F.conv2d(B_high, grad_kernel_y, padding=(1, 0))

        high_mask = (A > self.high_threshold).float()
        loss_high = self.masked_l1(A, B, high_mask)

        diff = (A - B).abs()
        if high_mask.sum().item() < 1:
            loss_diff = torch.tensor(0.0, device=A.device, dtype=A.dtype)
        else:
            loss_diff = (torch.relu(0.05 - diff) * high_mask).sum() / (high_mask.sum() + 1e-8)

        total_loss = (
                self.lamda_high * loss_high +
                self.lamda_low * loss_low +
                self.lambda_diff * loss_diff
        )

        # 记录当前batch的loss到当前epoch累积中
        self.current_epoch_losses['loss_low'].append(loss_low.item())
        self.current_epoch_losses['loss_high'].append(loss_high.item())
        self.current_epoch_losses['loss_diff'].append(loss_diff.item())
        self.current_epoch_losses['total_loss'].append(total_loss.item())

        return total_loss

    def end_epoch(self, epoch_num):
        """在每个epoch结束时调用，计算并记录该epoch的平均loss"""
        if not self.current_epoch_losses['total_loss']:
            print(f"警告: Epoch {epoch_num} 没有记录任何loss数据")
            return

        # 计算当前epoch各项loss的平均值
        avg_loss_low = np.mean(self.current_epoch_losses['loss_low'])
        avg_loss_high = np.mean(self.current_epoch_losses['loss_high'])
        avg_loss_diff = np.mean(self.current_epoch_losses['loss_diff'])
        avg_total_loss = np.mean(self.current_epoch_losses['total_loss'])

        # 记录到epoch历史中
        self.epoch_loss_history['epochs'].append(epoch_num)
        self.epoch_loss_history['loss_low'].append(avg_loss_low)
        self.epoch_loss_history['loss_high'].append(avg_loss_high)
        self.epoch_loss_history['loss_diff'].append(avg_loss_diff)
        self.epoch_loss_history['total_loss'].append(avg_total_loss)

        # 清空当前epoch的累积
        for key in self.current_epoch_losses:
            self.current_epoch_losses[key].clear()

        print(f"Epoch {epoch_num}: Loss_low={avg_loss_low:.6f}, Loss_high={avg_loss_high:.6f}, "
              f"Loss_diff={avg_loss_diff:.6f}, Total={avg_total_loss:.6f}")

    def plot_epoch_losses(self, figsize=(15, 10), save_path=None):
        """绘制epoch级别的loss变化趋势图"""
        if not self.epoch_loss_history['epochs']:
            print("没有记录的epoch loss历史，请确保在每个epoch结束后调用end_epoch()")
            return

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Loss Function Components Across Epochs', fontsize=16, fontweight='bold')

        epochs = self.epoch_loss_history['epochs']

        # 绘制三个主要loss组件的变化趋势
        ax1 = axes[0, 0]
        ax1.plot(epochs, self.epoch_loss_history['loss_low'], 'o-', label='Loss Low',
                 color='#2E86C1', linewidth=2, markersize=6)
        ax1.plot(epochs, self.epoch_loss_history['loss_high'], 's-', label='Loss High',
                 color='#E74C3C', linewidth=2, markersize=6)
        ax1.plot(epochs, self.epoch_loss_history['loss_diff'], '^-', label='Loss Diff',
                 color='#28B463', linewidth=2, markersize=6)
        ax1.set_title('Individual Loss Components', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Average Loss Value', fontsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(epochs[::max(1, len(epochs) // 10)])  # 适当减少x轴标签数量

        # 绘制总loss变化
        ax2 = axes[0, 1]
        ax2.plot(epochs, self.epoch_loss_history['total_loss'], 'o-', label='Total Loss',
                 color='#8E44AD', linewidth=3, markersize=7)
        ax2.set_title('Total Loss Trend', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Average Total Loss', fontsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(epochs[::max(1, len(epochs) // 10)])

        # 绘制加权后的loss组件对比
        ax3 = axes[1, 0]
        weighted_loss_low = np.array(self.epoch_loss_history['loss_low']) * self.lamda_low
        weighted_loss_high = np.array(self.epoch_loss_history['loss_high']) * self.lamda_high
        weighted_loss_diff = np.array(self.epoch_loss_history['loss_diff']) * self.lambda_diff

        ax3.plot(epochs, weighted_loss_low, 'o-', label=f'λ_low × Loss_low (λ={self.lamda_low})',
                 color='#2E86C1', linewidth=2, markersize=5)
        ax3.plot(epochs, weighted_loss_high, 's-', label=f'λ_high × Loss_high (λ={self.lamda_high})',
                 color='#E74C3C', linewidth=2, markersize=5)
        ax3.plot(epochs, weighted_loss_diff, '^-', label=f'λ_diff × Loss_diff (λ={self.lambda_diff})',
                 color='#28B463', linewidth=2, markersize=5)
        ax3.set_title('Weighted Loss Components', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Weighted Loss Value', fontsize=12)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        ax3.set_xticks(epochs[::max(1, len(epochs) // 10)])

        # 绘制loss组件占比变化
        ax4 = axes[1, 1]
        total_losses = np.array(self.epoch_loss_history['total_loss'])
        low_ratio = weighted_loss_low / total_losses * 100
        high_ratio = weighted_loss_high / total_losses * 100
        diff_ratio = weighted_loss_diff / total_losses * 100

        ax4.plot(epochs, low_ratio, 'o-', label='Low Loss %', color='#2E86C1', linewidth=2, markersize=5)
        ax4.plot(epochs, high_ratio, 's-', label='High Loss %', color='#E74C3C', linewidth=2, markersize=5)
        ax4.plot(epochs, diff_ratio, '^-', label='Diff Loss %', color='#28B463', linewidth=2, markersize=5)
        ax4.set_title('Loss Components Percentage', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Percentage (%)', fontsize=12)
        ax4.legend(fontsize=11)
        ax4.grid(True, alpha=0.3)
        ax4.set_xticks(epochs[::max(1, len(epochs) // 10)])
        ax4.set_ylim(0, 100)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Loss趋势图已保存到: {save_path}")


    def get_epoch_statistics(self):
        """获取epoch级别的loss统计信息"""
        if not self.epoch_loss_history['epochs']:
            print("没有记录的epoch loss历史")
            return

        print("Epoch Loss Statistics:")
        print("=" * 60)

        for key in ['loss_low', 'loss_high', 'loss_diff', 'total_loss']:
            values = np.array(self.epoch_loss_history[key])
            print(f"{key.upper()}:")
            print(f"  起始值: {values[0]:.6f}")
            print(f"  最终值: {values[-1]:.6f}")
            print(f"  变化量: {values[-1] - values[0]:.6f}")
            # print(f"  变化率: {((values[-1] - values[0]) / values[0] * 100):.2f}%")
            print(f"  最小值: {values.min():.6f} (Epoch {self.epoch_loss_history['epochs'][values.argmin()]})")
            print(f"  最大值: {values.max():.6f} (Epoch {self.epoch_loss_history['epochs'][values.argmax()]})")
            print(f"  平均值: {values.mean():.6f}")
            print(f"  标准差: {values.std():.6f}")
            print("-" * 40)

    def clear_history(self):
        """清除所有历史记录"""
        for key in self.epoch_loss_history:
            self.epoch_loss_history[key].clear()
        for key in self.current_epoch_losses:
            self.current_epoch_losses[key].clear()
        print("Loss历史记录已清除")
