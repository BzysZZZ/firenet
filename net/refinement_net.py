from step.MWGM_Net import MWGM_GradCAM
import torch.nn as nn
import torch
import tqdm as tqdm

class MWGM_PixelSeg(MWGM_GradCAM):
    """
    基于MWGM_GradCAM的像素级火点分割网络
    通过递归细化CAM和额外的细化模块实现精准分割
    """

    def __init__(self, stride=16, min_region_size=8, init_threshold=0.5, use_refinement_module=True):
        super(MWGM_GradCAM, self).__init__()
        self.min_region_size = min_region_size
        self.threshold = init_threshold
        self.max_recursion_depth = 4

        self.use_refinement = use_refinement_module
        if use_refinement_module:
            self.refinement = nn.Sequential(
                nn.Conv2d(10 + 2, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.Sigmoid()
            )
            self.current_epoch = 0
            self.total_epochs = 100

    def update_training_progress(self, current_epoch, total_epochs):
        """更新训练进度"""
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs

        progress = current_epoch / total_epochs
        self.max_recursion_depth = min(1 + int(progress * 5), 6)
        self.threshold = max(0.3, 0.7 - progress * 0.4)

    def segment_with_cam(self, x, fire_class=1):
        """
        使用gradCAM进行分割
        parameters:
        - x:输入图像[B,1,H,W]
        - fire_class:火点对应的类别(默认1）

        返回:
        - seg_mask:分割掩码[B,1,H,W]
        """

        # 获取GradCAM
        cam = self.generate_gradcam(x)
        batch_size = x.size(0)
        h, w = x.size(2), x.size(3)
        seg_masks = torch.zeros((batch_size, 1, h, w), device=x.device)

        for b in range(batch_size):
            fire_cam = cam[b, fire_class]

            mask = torch.zeros((h, w), device=x.device)
            self._recursive_segment(fire_cam, mask, 0, 0, h, w, 1)
            seg_masks[b, 0] = mask

        if self.use_refinement:
            refinded_input = torch.cat([x, cam], dim=1)
            refinded_mask = self.refinement(refinded_input)

            final_mask = (seg_masks + refinded_mask) / 2.0
        return seg_masks

    def _recursive_segment(self, cam, mask, start_h, start_w, end_h, end_w, depth):
        """
        递归分割CAM区域
        parameters:
        - cam:GradCAM结果[H,W]
        - mask:输出掩码
        - start_h,start_w:当前区域的起始坐标
        - end_h,end_w:当前区域的结束坐标
        - depth:当前递归深度
        """
        h_size = end_h - start_h
        w_size = end_w - start_w

        if h_size <= self.min_region_size or w_size <= self.min_region_size or depth > self.max_recursion_depth:
            region_cam = cam[start_h:end_h, start_w:end_w]
            avg_activation = region_cam.mean().item()
            if avg_activation >= self.threshold:
                mask[start_h:end_h, start_w:end_w] = 1.0
            return

        mid_h = start_h + h_size // 2
        mid_w = start_w + w_size // 2

        q1 = cam[start_h:mid_h, start_w:mid_w].mean().item()
        q2 = cam[start_h:mid_h, mid_w:end_w].mean().item()
        q3 = cam[mid_h:end_h, start_w:mid_w].mean().item()
        q4 = cam[mid_h:end_h, mid_w:end_w].mean().item()

        if q1 >= self.threshold:
            self._recursive_segment(cam, mask, start_h, start_w, mid_h, mid_w, depth + 1)
        if q2 >= self.threshold:
            self._recursive_segment(cam, mask, start_h, mid_w, mid_h, end_w, depth + 1)
        if q3 >= self.threshold:
            self._recursive_segment(cam, mask, mid_h, start_w, end_h.mid_w, depth + 1)
        if q4 >= self.threshold:
            self._recursive_segment(cam, mask, mid_h, mid_w, end_h, end_w, depth + 1)

    def forward(self, x, return_seg=False):
        """
        前向传播，可同时返回分类结果和分割掩码
        参数:
        - x:输入图像[B,C,H,W]
        - return_seg:是否返回分割结果

        返回:
        - logits:分类结果[B]
        - seg_mask:分割掩码[B,1,H,W]
        """
        logits = super().forward(x)

        if not return_seg:
            return logits
        with torch.set_grad_enabled(self.training):
            seg_mask = self.segment_with_cam(x)
        return logits, seg_mask


def train_segmentation_model(model, train_loader, val_loader, criterion_cls, criterion_seg,
                             optimizer, scheduler, num_epochs=100, device='cuda'):
    """
    训练分割模型

    参数:
    - model: MWGM_PixelSeg模型
    - train_loader: 训练数据加载器
    - val_loader: 验证数据加载器
    - criterion_cls: 分类损失函数
    - criterion_seg: 分割损失函数
    - optimizer: 优化器
    - scheduler: 学习率调度器
    - num_epochs: 训练轮数
    - device: 设备
    """
    # 移动模型到设备
    model = model.to(device)

    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        # 更新模型的训练进度
        model.update_training_progress(epoch, num_epochs)

        # 训练阶段
        model.train()
        train_loss = 0.0

        for inputs, cls_targets, seg_targets in tqdm(train_loader):
            inputs = inputs.to(device)
            cls_targets = cls_targets.to(device)
            seg_targets = seg_targets.to(device)

            # 梯度清零
            optimizer.zero_grad()

            # 前向传播
            cls_outputs, seg_outputs = model(inputs, return_seg=True)

            # 计算损失
            loss_cls = criterion_cls(cls_outputs, cls_targets)
            loss_seg = criterion_seg(seg_outputs, seg_targets)

            # 总损失（可以加权）
            total_loss = loss_cls + loss_seg

            # 反向传播和优化
            total_loss.backward()
            optimizer.step()

            train_loss += total_loss.item()

        # 验证阶段
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for inputs, cls_targets, seg_targets in val_loader:
                inputs = inputs.to(device)
                cls_targets = cls_targets.to(device)
                seg_targets = seg_targets.to(device)

                cls_outputs, seg_outputs = model(inputs, return_seg=True)

                loss_cls = criterion_cls(cls_outputs, cls_targets)
                loss_seg = criterion_seg(seg_outputs, seg_targets)
                total_loss = loss_cls + loss_seg

                val_loss += total_loss.item()

        # 更新学习率
        scheduler.step()

        # 打印统计信息
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print(f'Train Loss: {train_loss / len(train_loader):.4f}, Val Loss: {val_loss / len(val_loader):.4f}')
        print(f'Current Recursion Depth: {model.max_recursion_depth}, Threshold: {model.threshold:.2f}')

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')
            print('Model saved!')

        print('-' * 60)

    return model


def inference(model, image, threshold=0.5, device='cuda'):
    """
    使用训练好的模型进行推理

    参数:
    - model: 训练好的MWGM_PixelSeg模型
    - image: 输入图像 [C, H, W]
    - threshold: 分割阈值
    - device: 设备

    返回:
    - pred_class: 预测类别
    - seg_mask: 分割掩码
    """
    model.eval()
    model.to(device)

    # 确保最大递归深度
    model.max_recursion_depth = 6  # 推理时使用最深递归
    model.threshold = threshold  # 使用指定阈值

    # 添加批次维度
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        cls_output, seg_output = model(image, return_seg=True)

        # 获取预测类别
        pred_class = (cls_output > 0.5).float()

        # 阈值处理分割掩码
        binary_mask = (seg_output > threshold).float()

    return pred_class.cpu().numpy(), binary_mask.cpu().numpy()