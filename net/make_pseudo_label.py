import os
import random

import imageio
import numpy as np
import torch
from tqdm import tqdm

import voc12.datasetloader
from mutitemp_net import fuse_net,Base_net
import torch.nn as nn
from torch.utils.data import DataLoader

# 生成resnet50的CAM
def make_resnet_cams():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = voc12.datasetloader.MultiTemporalDataset(
        'E:/DWSLNet-main/voc12/train_val.txt', mode=10)
    loader = DataLoader(dataset, batch_size=32, shuffle=False,
                        num_workers=1, pin_memory=True, drop_last=False)

    model = Base_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/dict/resnet50_1.pth', map_location=device))
    model.to(device).eval()

    output_path = 'F:/DWSLNet-main/result/cam'
    os.makedirs(output_path, exist_ok=True)

    for step, pack in tqdm(enumerate(loader), total=len(loader), desc="Saving CAMs"):
        imgs = pack['img'].to(device)
        names = pack['name']

        with torch.no_grad():
            output = model(imgs)
            stages = output[1]         # list of 4 tensors, each (B,1,256,256)
            cams = torch.cat(stages, dim=1)  # (B,4,256,256)

        for i in range(cams.shape[0]):
            cam = cams[i].cpu().numpy()  # (4,256,256)
            mapped_name = voc12.datasetloader.mapper_path_to_img_dict_based(names[i])
            save_path = os.path.join(output_path, f'{mapped_name}_resnet.npz')
            # 最终保存的文件，每个图像对应resnet后缀，为(4,256,256)四阶段cam
            np.savez(save_path, stage1=cam)


def normalize_and_average(cam4):
    """
    cam4: (4,256,256)
    对每一阶段进行归一化，再取平均值 -> (256,256)
    """
    normed = []
    for i in range(cam4.shape[0]):
        cam = cam4[i]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        normed.append(cam)
    normed=normed[0]*0.5+normed[1]*0.3+normed[2]*0.2
    return normed



def make_our_cams():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = voc12.datasetloader.MultiTemporalDataset(
       'E:/DWSLNet-main/voc12/train_val.txt', mode=9)
    loader = DataLoader(dataset, batch_size=32, shuffle=False,
                            num_workers=1, pin_memory=True, drop_last=False)

    # 实例化 fuse_net 模型
    model = fuse_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/dict/multi_temp_backbone.pth', map_location=device))
    model.to(device).eval()

    output_path = 'F:/DWSLNet-main/result/cam'
    os.makedirs(output_path, exist_ok=True)

    for step, pack in tqdm(enumerate(loader), total=len(loader), desc="Saving CAMs"):
        imgs = pack['img'].to(device)
        names = pack['name']
        raw_img = pack['raw_img']
        swir = pack['swir'].to(device)
        pre_swir = pack['pre_swir'].to(device)
        diff_swir = swir - pre_swir
        y = torch.stack([swir, pre_swir, diff_swir], dim=1)  # [B,3,H,W]

        with torch.no_grad():
            output = model(imgs, y)

            # 如果 output[4], output[5] 是list而不是Tensor，需要堆叠
            stages1 = torch.stack(output[4], dim=1) if isinstance(output[4], list) else output[4]
            stages2 = torch.stack(output[5], dim=1) if isinstance(output[5], list) else output[5]
            # 现在 stages1/stages2 的形状是 (B,4,256,256)

        for i in range(stages1.shape[0]):
            cam1 = stages1[i].cpu().numpy()  # (4,256,256)
            cam2 = stages2[i].cpu().numpy()

            # 归一化并取平均
            avg_cam1 = normalize_and_average(cam1)  # (256,256)
            avg_cam2 = normalize_and_average(cam2)

            mapped_name = voc12.datasetloader.mapper_path_to_img_dict_based(names[i])

            save_path = os.path.join(output_path, f'{mapped_name}_fuse_net.npz')
            # 最终保存的图像后缀为fuse_net，stage1为cls，（256,256）,stage2为diff，(256,256)
            np.savez(save_path, stage1=avg_cam1, stage2=avg_cam2)



if __name__ == '__main__':

    make_resnet_cam=False
    make_ours_cam=False

    if make_resnet_cam is True:
        make_resnet_cams()
    if make_ours_cam is True:
        make_our_cams()