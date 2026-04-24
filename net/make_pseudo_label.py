import os
import random

import cv2
import imageio
import numpy as np
import torch
from skimage.filters import threshold_otsu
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

    ########################################
    # ① 从 TXT 读取需要处理的文件列表
    ########################################
    file_list_path = "C:/Users/dell/Desktop/files.txt"
    with open(file_list_path, "r") as f:
        valid_names = [
            os.path.splitext(os.path.basename(line.replace("*", "").strip()))[0]
            for line in f.readlines()
            if line.strip()
        ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = voc12.datasetloader.MultiTemporalDataset(
       'E:/DWSLNet-main/voc12/train_val.txt', mode=9)
    loader = DataLoader(dataset, batch_size=32, shuffle=False,
                            num_workers=1, pin_memory=True, drop_last=False)

    ########################################
    # 模型 & 数据加载
    ########################################
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = voc12.datasetloader.MultiTemporalDataset(
        'E:/DWSLNet-main/voc12/train_val.txt', mode=9
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False,
                        num_workers=1, pin_memory=True, drop_last=False)

    model = fuse_net()
    model.load_state_dict(torch.load(
        'E:/DWSLNet-main/dict/multi_temp_backbone.pth', map_location=device))
    model.to(device).eval()

    ########################################
    # 输出目录
    ########################################
    output_path = 'F:/DWSLNet-main/result/cam'
    os.makedirs(f"F:/val/ours_pure_half", exist_ok=True)
    os.makedirs(output_path, exist_ok=True)

    # 二值图保存目录
    bin_save_dir = f"F:/val/ours_pure_half"
    os.makedirs(bin_save_dir, exist_ok=True)

    ########################################
    # 主循环
    ########################################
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

            stages1 = torch.stack(output[4], dim=1) if isinstance(output[4], list) else output[4]
            stages2 = torch.stack(output[5], dim=1) if isinstance(output[5], list) else output[5]
            # stages1, stages2: (B,4,256,256)

        ########################################
        # 遍历 batch 内每张图像
        ########################################
        for i in range(stages1.shape[0]):

            cam1 = stages1[i].cpu().numpy()  # (4,256,256)
            cam2 = stages2[i].cpu().numpy()

            # 你的归一化方法
            avg_cam1 = normalize_and_average(cam1)  # (256,256)
            avg_cam2 = normalize_and_average(cam2).squeeze()

            mapped_name = voc12.datasetloader.mapper_path_to_img_dict_based(names[i])
            pure_name = os.path.splitext(os.path.basename(mapped_name))[0]

            ########################################
            # ② 判断是否需要处理 avg_cam2
            ########################################
            if pure_name in valid_names:
                ########################################
                # ③ OTSU 阈值
                ########################################
                # otsu_th = threshold_otsu(avg_cam2)
                binary = (avg_cam2 > 0.44).astype(np.uint8) * 255

                ########################################
                # ④ 保存二值化 PNG
                ########################################
                save_bin_path = os.path.join(bin_save_dir, f"{pure_name}.png")
                cv2.imwrite(save_bin_path, binary)

                print(f"已保存二值 avg_cam2: {save_bin_path}")

    print("\n🔥 所有 avg_cam2 二值图像生成完成！")

def save_cams():

    # 实例化 fuse_net 模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = fuse_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/dict/multi_temp_backbone.pth', map_location=device))
    model.to(device).eval()
    dataset=voc12.datasetloader.MultiTemporalDataset("C:/Users/dell/Desktop/files2.txt",mode=9)
    loader=DataLoader(dataset)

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

            # TODO 打开保存
            save_path = os.path.join(output_path, f'{mapped_name}_fuse_net.npz')
            # 最终保存的图像后缀为fuse_net，stage1为cls，（256,256）,stage2为diff，(256,256)
            np.savez(save_path, stage1=avg_cam1, stage2=avg_cam2)


if __name__ == '__main__':

    make_resnet_cam=False
    make_ours_cam=True

    if make_resnet_cam is True:
        make_resnet_cams()
    if make_ours_cam is True:
        make_our_cams()