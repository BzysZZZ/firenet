import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from net.resnet import resnet50
from voc12.datasetloader import MultispectralClassificationDatasetMSF
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader


class Base_net(nn.Module):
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
        return features


class PCM(nn.Module):
    """Pixel Correlation Module"""

    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 256, 1)  # Reduce channel dimension
        self.num_classes = num_classes

    def forward(self, feats, cam):
        B, C, H, W = feats.size()
        feats_reduced = self.conv(feats)  # (B, 256, H, W)
        feats_reduced = feats_reduced.view(B, 256, -1)  # (B, 256, H*W)
        feats_norm = F.normalize(feats_reduced, dim=1)
        corr = torch.bmm(feats_norm.transpose(1, 2), feats_norm)  # (B, H*W, H*W)
        corr = F.softmax(corr, dim=-1)
        cam_reshaped = cam.view(B, self.num_classes, -1)  # (B, num_classes, H*W)
        cam_refined = torch.bmm(cam_reshaped, corr)  # (B, num_classes, H*W)
        cam_refined = cam_refined.view(B, self.num_classes, H, W)
        return cam_refined


class SEAM(nn.Module):
    """SEAM Network with Base_net backbone"""

    def __init__(self, num_classes=21, stride=16):
        super().__init__()
        self.backbone = Base_net(stride=stride)
        self.num_classes = num_classes

        # Replace single-channel classifiers with multi-class
        self.backbone.classifier_st1 = nn.Conv2d(256, num_classes, 1, bias=False)
        self.backbone.classifier_st2 = nn.Conv2d(512, num_classes, 1, bias=False)
        self.backbone.classifier_st3 = nn.Conv2d(1024, num_classes, 1, bias=False)
        self.backbone.classifier1 = nn.Conv2d(2048, num_classes, 1, bias=False)
        self.backbone.classifier2 = nn.Conv2d(2048, num_classes, 1, bias=False)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.pcm = PCM(in_channels=2048, num_classes=num_classes)

    def forward(self, x, x_flip=None):
        # Extract features
        features = self.backbone(x)  # List of [stage1, stage2, stage3, stage4]
        feats_st1, feats_st2, feats_st3, feats_st4 = features

        # Generate CAMs
        cam_st1 = self.backbone.classifier_st1(feats_st1)
        cam_st2 = self.backbone.classifier_st2(feats_st2)
        cam_st3 = self.backbone.classifier_st3(feats_st3)
        cam1 = self.backbone.classifier1(feats_st4)
        cam2 = self.backbone.classifier2(feats_st4)

        # Classification logits (using cam1)
        cls_logits = self.global_pool(cam1).squeeze(-1).squeeze(-1)  # (B, num_classes)

        # Refine CAM with PCM (applied to stage4)
        cam_refined = self.pcm(feats_st4, cam1)

        # Equivariance regularization
        if x_flip is not None:
            features_flip = self.backbone(x_flip)
            feats_st4_flip = features_flip[-1]  # Stage4 features
            cam_flip = self.backbone.classifier1(feats_st4_flip)
            return cam1, cam_refined, cls_logits, cam_flip, [cam_st1, cam_st2, cam_st3, cam2]

        return cam1, cam_refined, cls_logits, None, [cam_st1, cam_st2, cam_st3, cam2]


def equivariance_loss(cam, cam_flip):
    cam_flip_restored = torch.flip(cam_flip, dims=[3])
    loss_eq = F.mse_loss(cam, cam_flip_restored)
    return loss_eq


def train_step(model, step, device, optimizer, data, lambda_eq=1.0):
    """单步训练"""
    model.train()
    images, labels = data  # 修正重复赋值
    images = images.to(device)
    if isinstance(labels, tuple):
        labels = labels[0]  # 假设第一个元素是标签张量
    labels = labels.to(device).long().squeeze(-1)  # 转换为 (B,)，确保为 long 类型

    images_flip = torch.flip(images, dims=[3])

    cam, cam_refined, cls_logits, cam_flip, stage_cams = model(images, images_flip)

    cls_loss = F.cross_entropy(cls_logits, labels)
    eq_loss = equivariance_loss(cam, cam_flip)
    total_loss = cls_loss + lambda_eq * eq_loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    return total_loss.item()


def validate(model, val_loader, device, lambda_eq=1.0):
    """在验证集上评估模型"""
    model.eval()
    total_loss = 0.0
    total_steps = 0

    with torch.no_grad():
        for pack in val_loader:
            images = pack['img'].to(device)
            labels = pack['label']
            if isinstance(labels, tuple):
                labels = labels[0]  # 假设第一个元素是标签张量
            labels = labels.to(device).long().squeeze(-1)  # 转换为 (B,)

            images_flip = torch.flip(images, dims=[3])

            cam, cam_refined, cls_logits, cam_flip, stage_cams = model(images, images_flip)

            cls_loss = F.cross_entropy(cls_logits, labels)
            eq_loss = equivariance_loss(cam, cam_flip)
            loss = cls_loss + lambda_eq * eq_loss

            total_loss += loss.item() * images.size(0)
            total_steps += images.size(0)

    avg_loss = total_loss / total_steps
    return avg_loss


def draw_cam(model, dataloader, save_dir='cam_npy', target_class=1):
    """
    生成 CAM 并保存为 .npy 文件
    参数:
        model: SEAM 模型
        dataloader: 数据加载器，包含 {'img': (B, 10, H, W), 'label': (B, 1), 'img_id': str}
        save_dir: .npy 文件保存目录
        target_class: 目标类别（默认 1，表示火点）
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    device = next(model.parameters()).device

    with torch.no_grad():
        for pack in tqdm(dataloader, desc="Generating CAMs"):
            images = pack['img'].to(device)  # (B, 10, H, W)
            labels = pack['label']
            img_ids = pack['img_id']  # List of str
            if isinstance(labels, tuple):
                labels = labels[0]  # 假设第一个元素是标签张量
            labels = labels.cpu().numpy()  # (B,)

            # 生成 CAM
            cam1, cam_refined, cls_logits, cam_flip, aux_cams = model(images)  # cam_refined: (B, num_classes, H, W)
            cam_refined = cam_refined[:, target_class, :, :]  # (B, H, W)
            cam_refined = cam_refined.cpu().numpy()

            # 保存每个 CAM
            for i in range(images.size(0)):
                cam = cam_refined[i]  # (H, W)
                # 归一化到 [0, 1]
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                data = {
                    'cam': cam,
                    'label': int(labels[i]),
                    'img_id': img_ids[i],
                    'img_path': pack.get('img_path', [None])[i]  # 若数据集提供图像路径
                }
                np.save(os.path.join(save_dir, f'{img_ids[i]}.npy'), data)


def visualize_cam(mode='online', pth_path=None, img_list=None, npy_paths=None, img_paths=None,
                  max_images=4, target_class=1):
    """
    可视化 CAM 热图，支持在线和离线模式
    参数:
        mode: 'online' 或 'offline'
        pth_path: 模型权重路径（在线模式）
        img_list: 图像列表 [{'img': tensor (10, H, W), 'label': tensor (1,), 'img_id': str, 'img_path': str}, ...]（在线模式）
        npy_paths: .npy 文件路径列表（离线模式）
        img_paths: 原始图像路径列表（离线模式，若 .npy 未提供 img_path）
        save_path: 热图保存路径
        max_images: 最大显示图像数量
        target_class: 目标类别（默认 1，表示火点）
    """
    if mode == 'online' and (pth_path is None or img_list is None):
        raise ValueError("Online mode requires pth_path and img_list")

    if mode == 'online':
        # 加载模型
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SEAM(num_classes=2, stride=16).to(device)
        model.load_state_dict(torch.load(pth_path, map_location=device))
        model.eval()

        # 处理图像列表
        images = torch.stack([item['img'] for item in img_list])  # (B, 10, H, W)
        labels = torch.stack([item['label'] for item in img_list]).squeeze(-1)  # (B,)
        img_ids = [item['img_id'] for item in img_list]
        img_paths = [item.get('img_path', None) for item in img_list]
        images = images.to(device)

        with torch.no_grad():
            cam1, cam_refined, cls_logits, cam_flip, aux_cams = model(images)
            cams = cam_refined[:, target_class, :, :]  # (B, H, W)
            cams = cams.cpu().numpy()
            labels = labels.cpu().numpy()

    else:  # offline mode
        cams = []
        labels = []
        img_ids = []
        if img_paths is None:
            img_paths = [None] * len(npy_paths)
        for npy_path in npy_paths:
            data = np.load(npy_path, allow_pickle=True).item()
            cams.append(data['cam'])
            labels.append(data['label'])
            img_ids.append(data['img_id'])
            if img_paths[0] is None and 'img_path' in data:
                img_paths[npy_paths.index(npy_path)] = data['img_path']
        cams = np.stack(cams)  # (B, H, W)

    # 限制显示数量
    num_images = min(len(cams), max_images)

    # 创建子图
    fig, axes = plt.subplots(num_images, 2, figsize=(8, 4 * num_images))
    if num_images == 1:
        axes = [axes]

    for i in range(num_images):
        cam = cams[i]  # (H, W)

        # 获取原始图像
        if mode == 'online':
            img = images[i].cpu().numpy()  # (10, H, W)
        else:
            if img_paths[i] is None:
                raise ValueError(f"Image path for {img_ids[i]} not provided")
            # 假设使用数据集加载器加载图像
            dataset = MultispectralClassificationDatasetMSF(img_paths[i])
            img = dataset[0]['img'].numpy()  # (10, H, W)

        # 提取 RGB 波段（B4, B3, B2，索引 3, 2, 1）
        img_rgb = img[[3, 2, 1], :, :]  # (3, H, W)
        img_rgb = np.transpose(img_rgb, (1, 2, 0))  # (H, W, 3)
        img_rgb = (img_rgb - img_rgb.min()) / (img_rgb.max() - img_rgb.min() + 1e-8)

        # 显示原始图像
        ax = axes[i][0] if num_images > 1 else axes[0]
        ax.imshow(img_rgb)
        ax.set_title(f'Image {img_ids[i]}, Label: {labels[i]}')
        ax.axis('off')

        # 显示 CAM 热图
        ax = axes[i][1] if num_images > 1 else axes[1]
        ax.imshow(img_rgb)
        ax.imshow(cam, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        ax.set_title(f'CAM Heatmap, Label: {labels[i]}')
        ax.axis('off')

    plt.tight_layout()
    save_path='seam.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_losses(train_losses, val_losses, save_path='loss_curve.png'):
    """绘制并保存训练和验证损失曲线"""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='train_loss', color='blue')
    plt.plot(val_losses, label='val_loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('train and validate loss curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SEAM(num_classes=2, stride=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0004)

    # 数据加载器
    train_dataset = MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/train_mul_re.txt')
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True,
                                  pin_memory=True, num_workers=8, drop_last=True)
    val_dataset = MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/val_mul_re.txt')
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False,
                                pin_memory=True, num_workers=8, drop_last=True)

    # 调试：打印数据结构
    for pack in train_dataloader:
        print("pack['img'] shape:", pack['img'].shape)
        print("pack['label'] type:", type(pack['label']))
        if isinstance(pack['label'], tuple):
            print("pack['label'] length:", len(pack['label']))
            for i, item in enumerate(pack['label']):
                print(f"pack['label'][{i}] shape:", item.shape)
        else:
            print("pack['label'] shape:", pack['label'].shape)
        break

    # 训练设置
    epochs = 60
    lambda_eq = 1.0
    train_losses = []
    val_losses = []

    for ep in range(epochs):
        print(f'轮次 {ep + 1}/{epochs}')
        epoch_train_loss = 0.0
        total_steps = 0

        for step, pack in enumerate(train_dataloader):
            img = pack['img'].to(device)
            label = pack['label']
            if isinstance(label, tuple):
                label = label[0]  # 假设第一个元素是标签张量
            label = label.to(device, non_blocking=True)

            loss = train_step(model, step, device, optimizer, (img, label), lambda_eq)
            epoch_train_loss += loss * img.size(0)
            total_steps += img.size(0)

            if (step + 1) % 50 == 0:
                print(f'步数 [{step + 1}/{len(train_dataloader)}], 损失: {loss:.4f}')

        # 计算平均训练损失
        avg_train_loss = epoch_train_loss / total_steps
        train_losses.append(avg_train_loss)
        print(f'轮次 {ep + 1} 训练损失: {avg_train_loss:.4f}')

        # 验证

        avg_val_loss = validate(model, val_dataloader, device, lambda_eq)
        val_losses.append(avg_val_loss)
        print(f'轮次 {ep + 1} 验证损失: {avg_val_loss:.4f}')

    # 保存模型
    torch.save(model.state_dict(), 'E:/DWSLNet-main/dict/SEAM.pth')
    # 绘制并保存损失曲线
    plot_losses(train_losses, val_losses, save_path='loss_curve.png')
    print('训练完成。损失曲线已保存为 loss_curve.png')

