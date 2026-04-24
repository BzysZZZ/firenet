import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerCAM:
    """
    正确的 LayerCAM（CVPR 2021）
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.model.eval()

        self.feature = None
        self.gradient = None

        # forward hook
        target_layer.register_forward_hook(self._forward_hook)

        # backward hook (正确的 full hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.feature = output  # (B,C,H,W)

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradient = grad_output[0]  # (B,C,H,W)

    def __call__(self, x, target_index=None):
        scores = self.model(x)

        if target_index is None:
            target_index = scores.argmax(dim=1)

        loss = scores.gather(1, target_index.view(-1, 1)).sum()

        self.model.zero_grad()
        loss.backward(retain_graph=True)

        feat = self.feature        # (B,C,H,W)
        grad = self.gradient       # (B,C,H,W)

        # LayerCAM: 只要正梯度位置
        weights = torch.relu(grad)

        # 每通道逐像素相乘 → (B,C,H,W)
        cam = weights * feat

        # 核心：LayerCAM 与 Grad-CAM 最大区别 ↓
        cam = torch.max(cam, dim=1)[0]  # (B,H,W)

        cam = torch.relu(cam)

        # normalize per image
        B = cam.size(0)
        cam_min = cam.view(B, -1).min(dim=1)[0].view(B, 1, 1)
        cam_max = cam.view(B, -1).max(dim=1)[0].view(B, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return scores, cam



def get_target_layer(model):
    return model.layer4[-1]

import os
import cv2

if __name__ == '__main__':
    import voc12.datasetloader
    from net.gradCAM.resnet50 import resnet50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------------------
    # 1. 加载数据
    # ---------------------------
    dataset = voc12.datasetloader.MultiTemporalDataset(
        "C:/Users/dell/Desktop/files2.txt", mode=10
    )

    # ---------------------------
    # 2. 加载模型
    # ---------------------------
    model = resnet50()
    model.load_state_dict(torch.load("F:/dict/resnet50_new/resnet_119.pth"))
    model.to(device)
    model.eval()

    # 选择最后一层卷积
    target_layer = get_target_layer(model)

    # ---------------------------
    # 3. 初始化 CAM 生成器
    # ---------------------------
    layercam_generator = LayerCAM(model, target_layer)


    # ---------------------------
    # 4. 创建保存路径
    # ---------------------------
    save_dir = "F:/val/visual/layercam/"

    os.makedirs(save_dir, exist_ok=True)

    # ---------------------------
    # 5. 逐文件处理
    # ---------------------------
    for pack in dataset:

        img = pack["img"].unsqueeze(0).to(device)    # (1,10,H,W)
        name = pack["name"]
        name = voc12.datasetloader.mapper_path_to_img_dict_based(name)

        # ========== ScoreCAM（新增） ==========
        _, layercam = layercam_generator(img)
        layercam = layercam[0].cpu().detach().numpy()


        # ---------------------------
        # resize 到原图大小
        # ---------------------------
        H, W = pack["img"].shape[1:]
        layercam = cv2.resize(layercam, (W, H), interpolation=cv2.INTER_LINEAR)
        swir = pack["raw_swir"].squeeze().cpu().numpy()  # (H, W)
        swir = (swir - swir.min()) / (swir.max() - swir.min() + 1e-6)  # 归一化到 [0, 1]
        swir = (swir * 255).astype(np.uint8)  # 转换为 uint8

        # ---------------------------
        # 将 LayerCAM 转换为热力图
        # ---------------------------
        layercam_color = cv2.applyColorMap((layercam * 255).astype(np.uint8), cv2.COLORMAP_JET)  # 热力图

        # ---------------------------
        # 叠加 LayerCAM 和 SWIR 图像
        # ---------------------------
        swir_rgb = cv2.cvtColor(swir, cv2.COLOR_GRAY2BGR)  # 将 SWIR 转换为 3 通道
        overlay = cv2.addWeighted(swir_rgb, 0.55, layercam_color, 0.45, 0)  # 叠加图像

        # ---------------------------
        # 保存结果
        # ---------------------------
        save_path = os.path.join(save_dir, f"{name}.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, overlay)

        print(f"处理完：{name}")