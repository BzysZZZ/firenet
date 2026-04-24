import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os


class GradCAM_Base:
    def __init__(self, model, target_layer, debug=False):
        """
        model: torch model
        target_layer: module (e.g. model.layer4[-1])
        debug: 是否打印调试信息
        """
        self.model = model
        self.target_layer = target_layer
        self.debug = debug

        self.gradients = None       # backward 时保存梯度（module 输出对 loss 的梯度）
        self.activations = None     # forward 时保存激活（module 的输出）

        # forward hook 保存激活
        self._fhook = target_layer.register_forward_hook(self._save_activation)

        # 推荐使用 register_full_backward_hook（在较新 PyTorch 中可用且更可靠）
        # 兼容性：如果没有该函数（老版本），回退到 register_backward_hook
        if hasattr(target_layer, "register_full_backward_hook"):
            self._bhook = target_layer.register_full_backward_hook(self._save_gradient)
        else:
            # 旧版本回退（注意：register_backward_hook 在新版本中不推荐）
            self._bhook = target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        # 保存未 detach 的激活（在 __call__ 完成后我们会 detach 使用）
        # 这样可以确保 autograd 图仍然完整，避免某些 edge case
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        # grad_output 是一个 tuple，通常第0项是对 module 输出的梯度
        # 先做一个保护检查
        if isinstance(grad_output, tuple):
            g = grad_output[0]
        else:
            g = grad_output

        # 有时候 g 可能为 None（hook 未触发或其他原因），容错
        if g is None:
            if self.debug:
                print("[GradCAM] 捕获到 None 梯度")
            self.gradients = None
            return

        # 保存一个 detach 后的 copy（避免后续修改影响）
        self.gradients = g.detach()

        if self.debug:
            print(f"[GradCAM] saved gradients shape: {self.gradients.shape}, min/max: {self.gradients.min().item():.3e}/{self.gradients.max().item():.3e}")

    def _normalize_cam(self, cam):
        """对单样本 cam 做稳定化归一化，输入 Tensor (H,W) or (B,H,W)"""
        if cam.dim() == 3:
            B = cam.shape[0]
            out = torch.zeros_like(cam)
            for i in range(B):
                m = cam[i]
                mn = m.min()
                mx = m.max()
                if (mx - mn).abs() < 1e-8:
                    out[i] = torch.zeros_like(m)
                else:
                    out[i] = (m - mn) / (mx - mn)
            return out
        else:
            mn = cam.min()
            mx = cam.max()
            if (mx - mn).abs() < 1e-8:
                return torch.zeros_like(cam)
            return (cam - mn) / (mx - mn)

    def get_cam(self, activations, gradients):
        raise NotImplementedError

    def __call__(self, x, target_index=None):
        """
        x: 输入 tensor (B, C, H, W)
        target_index: optional, 默认为 model 输出的第0维 logit（对二分类我们用 pred[:,0].sum()）
        返回: pred, cam (tensor B x H x W, 归一化到 [0,1])
        """
        # 清空之前的值
        self.gradients = None
        self.activations = None

        # forward
        self.model.zero_grad()
        pred = self.model(x)  # (B, 1) 或 (B, num_classes)

        # 选择 target score
        if target_index is None:
            # 对二分类：我们关心第一维输出（你模型为 shape (B,1)）
            # 使用 sum 保证 scalar（支持 batch）
            score = pred[:, 0].sum()
        else:
            # 如果用户指定类别索引，按类别求和
            score = pred[:, target_index].sum()

        # backward
        # 如果你在使用 apex amp，此处仍然可以用 .backward()
        score.backward(retain_graph=True)

        # 检查 hook 是否捕获到了 activation / gradient
        if self.activations is None:
            raise RuntimeError("Activations 未被捕获 - 确认 hook 是否正确注册到目标层")
        if self.gradients is None:
            # 可能 backward hook 没被触发
            if self.debug:
                print("[GradCAM] 警告：gradients 为 None，返回全零 CAM")
            B, C, H, W = self.activations.shape
            return pred, torch.zeros((B, H, W), device=self.activations.device)

        cam = self.get_cam(self.activations.detach(), self.gradients)
        cam = self._normalize_cam(cam)
        return pred, cam


class GradCAM(GradCAM_Base):
    def get_cam(self, activations, gradients):
        # activations: (B, C, H, W)
        # gradients:   (B, C, H, W)
        B, C, H, W = activations.shape

        # global average pooling of gradients -> weights (B, C)
        weights = gradients.view(B, C, -1).mean(dim=2)   # (B, C)

        # weighted sum of activations
        cam = (weights[:, :, None, None] * activations).sum(dim=1)  # (B, H, W)
        cam = F.relu(cam)
        return cam


class GradCAMpp(GradCAM_Base):
    def get_cam(self, activations, gradients):
        # activations: (B, C, H, W)
        # gradients:   (B, C, H, W)
        B, C, H, W = activations.shape

        grads_power_2 = gradients ** 2
        grads_power_3 = gradients ** 3

        eps = 1e-8
        # alpha numerator / denominator per pixel
        alpha_num = grads_power_2  # (B,C,H,W)
        # sum over spatial dims of (activations * grads_power_3)
        a = (activations * grads_power_3).view(B, C, -1).sum(dim=2).view(B, C, 1, 1)
        alpha_denom = 2 * grads_power_2 + a + eps  # (B,C,H,W) broadcasted

        alphas = alpha_num / alpha_denom  # (B,C,H,W)
        positive_gradients = F.relu(gradients)

        weights = (alphas * positive_gradients).view(B, C, -1).sum(dim=2)  # (B,C)

        cam = (weights[:, :, None, None] * activations).sum(dim=1)  # (B,H,W)
        cam = F.relu(cam)
        return cam

def get_target_layer(model):
    # model.layer4 是 Sequential
    return model.layer4[-1]

import torch
import os
import cv2
import numpy as np
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def binary_gradCAMpp():
    """
    该代码gradCAM有问题
    """
    # ---------------------
    # 1. 加载数据
    # ---------------------
    # file_list_path = "C:/Users/dell/Desktop/files.txt"
    # with open(file_list_path, "r") as f:
    #     valid_names = [
    #         os.path.splitext(os.path.basename(line.replace("*", "").strip()))[0]
    #         for line in f.readlines() if line.strip()
    #     ]
    # print(f"读取到 {len(valid_names)} 个文件需要处理")

    import voc12.datasetloader

    dataset = voc12.datasetloader.MultiTemporalDataset(
        "C:/Users/dell/Desktop/files.txt", mode=10
    )

    # name → index 的快速映射


    # ---------------------
    # 2. 加载模型
    # ---------------------
    from net.gradCAM.resnet50 import resnet50
    model = resnet50()
    model.load_state_dict(torch.load("F:/dict/resnet50_new/resnet_119.pth"))
    model.to(device)
    model.eval()

    # 目标卷积层
    target_layer = get_target_layer(model)

    cam_generator = GradCAM(model, target_layer)
    campp_generator = GradCAMpp(model, target_layer)

    # ---------------------
    # 3. 处理每一个文件
    # ---------------------
    save_dir_grad = "F:/val/grad/"
    save_dir_gradpp = "F:/val/gradpp/"

    os.makedirs(save_dir_grad, exist_ok=True)
    os.makedirs(save_dir_gradpp, exist_ok=True)

    for pack in dataset:
        img = pack["img"].unsqueeze(0).to(device)  # (1,10,H,W)
        name = pack['name']
        name = voc12.datasetloader.mapper_path_to_img_dict_based(name)

        # --------- Grad-CAM ---------
        _, cam = cam_generator(img)
        cam = cam[0].cpu().numpy()  # (H,W)  已归一化到 [0,1]

        # --------- Grad-CAM++ ---------
        _, campp = campp_generator(img)
        campp = campp[0].cpu().numpy()  # (H,W), 已归一化

        # ---------------------
        # 4. resize 到原图大小
        # ---------------------
        H, W = pack["img"].shape[1:]
        cam = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)
        campp = cv2.resize(campp, (W, H), interpolation=cv2.INTER_LINEAR)

        # ---------------------
        # 5. 对 0.44 做阈值化
        # ---------------------
        thr_value = 0.44

        cam_bin = (cam >= thr_value).astype(np.uint8) * 255
        campp_bin = (campp >= thr_value).astype(np.uint8) * 255

        # ---------------------
        # 6. 保存二值图
        # ---------------------
        cv2.imwrite(os.path.join(save_dir_grad, f"{name}.png"), cam_bin)
        cv2.imwrite(os.path.join(save_dir_gradpp, f"{name}.png"), campp_bin)

        print(f"处理完：{name}")

import os
import cv2
import torch
import numpy as np
from PIL import Image

if __name__ == '__main__':

    # ---------------------
    # 1. 数据加载
    # ---------------------
    import voc12.datasetloader

    dataset = voc12.datasetloader.MultiTemporalDataset(
        "C:/Users/dell/Desktop/files.txt", mode=10
    )

    # ---------------------
    # 2. 模型加载
    # ---------------------
    from net.gradCAM.resnet50 import resnet50
    model = resnet50()
    model.load_state_dict(torch.load("F:/dict/resnet50_new/resnet_119.pth"))
    model.to(device)
    model.eval()

    target_layer = get_target_layer(model)
    campp_generator = GradCAMpp(model, target_layer)

    # ---------------------
    # 3. 输出路径
    # ---------------------
    save_dir = "F:/val/visual/gradCAMpp/"
    os.makedirs(save_dir, exist_ok=True)

    # ---------------------
    # 4. 遍历 dataset
    # ---------------------
    for pack in dataset:

        img = pack["img"].unsqueeze(0).to(device)  # (1,10,H,W)
        name = pack['name']
        name = voc12.datasetloader.mapper_path_to_img_dict_based(name)

        # --------- Grad-CAM++ ---------
        _, campp = campp_generator(img)
        campp = campp[0].cpu().numpy()   # (H,W), already normalized 0~1

        # ---------------------
        # 5. resize 到原图大小
        # ---------------------
        _, _, H, W = img.shape
        campp = cv2.resize(campp, (W, H), interpolation=cv2.INTER_LINEAR)

        # ---------------------
        # 6. 取 SWIR 作为底图
        # ---------------------
        SWIR = pack["raw_swir"]  # (10,H,W)
        if torch.is_tensor(SWIR):
            SWIR = SWIR.cpu().numpy()


        SWIR = (SWIR - SWIR.min()) / (SWIR.max() - SWIR.min() + 1e-6)
        SWIR = (SWIR * 255).astype(np.uint8)  # gray image

        # ---------------------
        # 7. CAM++ → 热力图
        # ---------------------
        cam_color = cv2.applyColorMap((campp * 255).astype(np.uint8), cv2.COLORMAP_JET)

        # ---------------------
        # 8. 叠加 SWIR + CAM++（透明度 0.45）
        # ---------------------
        swir_rgb = cv2.cvtColor(SWIR, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(swir_rgb, 0.55, cam_color, 0.45, 0)

        # ---------------------
        # 9. 保存叠加图
        # ---------------------
        save_path = os.path.join(save_dir, f"{name}.png")
        cv2.imwrite(save_path, overlay)

        print(f"Saved CAM++ → {save_path}")
