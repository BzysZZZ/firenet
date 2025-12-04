import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os


class GradCAM_Base:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # 注册 forward hook
        target_layer.register_forward_hook(self.save_activation)
        # 注册 backward hook
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def get_cam(self, activations, gradients):
        raise NotImplementedError

    def __call__(self, x):
        self.model.zero_grad()

        pred = self.model(x)  # forward，输出 (B, 1)
        score = pred[:, 0].sum()  # 对 batch 求和，统一 backward

        score.backward(retain_graph=True)

        cam = self.get_cam(self.activations, self.gradients)
        return pred, cam


class GradCAM(GradCAM_Base):
    """ 适配二分类，计算标准 gradcam """

    def get_cam(self, activations, gradients):
        B, C, H, W = activations.size()
        weights = gradients.view(B, C, -1).mean(dim=2)  # GAP

        cam = (weights[:, :, None, None] * activations).sum(dim=1)
        cam = F.relu(cam)

        # normalize
        cam -= cam.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        cam /= (cam.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0] + 1e-6)

        return cam


class GradCAMpp(GradCAM_Base):
    """ 适配二分类的 GradCAM++ """

    def get_cam(self, activations, gradients):
        B, C, H, W = gradients.size()

        grads_power_2 = gradients ** 2
        grads_power_3 = gradients ** 3

        eps = 1e-6
        alpha_num = grads_power_2
        alpha_denom = (2 * grads_power_2 +
                       (activations * grads_power_3).view(B, C, -1).sum(dim=2).view(B, C, 1, 1) + eps)

        alphas = alpha_num / alpha_denom
        positive_gradients = F.relu(gradients)

        weights = (alphas * positive_gradients).view(B, C, -1).sum(dim=2)

        cam = (weights[:, :, None, None] * activations).sum(dim=1)
        cam = F.relu(cam)

        cam -= cam.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        cam /= (cam.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0] + 1e-6)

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
if __name__ == '__main__':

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
    save_dir = "C:/Users/dell/Desktop/cam_output/"
    os.makedirs(save_dir, exist_ok=True)

    for pack in dataset:

        img = pack["img"].unsqueeze(0).to(device)  # (1,10,H,W)
        name=pack['name']
        name=voc12.datasetloader.mapper_path_to_img_dict_based(name)

        # --------- Grad-CAM ---------
        pred, cam = cam_generator(img)
        cam = cam[0].cpu().numpy()  # (H,W)

        # --------- Grad-CAM++ ---------
        _, campp = campp_generator(img)
        campp = campp[0].cpu().numpy()

        # ---------------------
        # 4. resize 到原图大小
        # ---------------------
        H, W = pack["img"].shape[1:]
        cam = cv2.resize(cam, (W, H))
        campp = cv2.resize(campp, (W, H))

        # ---------------------
        # 5. 保存热力图
        # ---------------------
        heat_cam = (cam * 255).astype(np.uint8)
        heat_cam = cv2.applyColorMap(heat_cam, cv2.COLORMAP_JET)

        heat_campp = (campp * 255).astype(np.uint8)
        heat_campp = cv2.applyColorMap(heat_campp, cv2.COLORMAP_JET)

        cv2.imwrite(os.path.join(save_dir, f"{name}_gradcam.jpg"), heat_cam)
        cv2.imwrite(os.path.join(save_dir, f"{name}_gradcampp.jpg"), heat_campp)

        print(f"处理完：{name}")
