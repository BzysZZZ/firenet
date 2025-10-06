import argparse, os, sys

import cv2
import numpy as np
import imageio
from PIL import Image
import torch
import random

from matplotlib import pyplot as plt
from tqdm import tqdm
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_labels
import voc12.datasetloader
from misc.time_utils import Timer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def crf_inference_label_for_fuse(img, labels, t=10, n_labels=2, gt_prob=0.7):
    """
    使用DenseCRF对标签进行细化
    img: 原始图像(H, W, 3)
    labels: 初始预测结果(H, W)，二值或多类
    t: CRF推理迭代次数
    n_labels: 类别数（这里为2）
    """
    labels=labels.squeeze()
    img=img.squeeze()
    h, w = labels.shape  # 注意这里用labels的shape
    # 创建CRF模型 (宽在前，高在后)
    d = dcrf.DenseCRF2D(w, h, n_labels)

    # 生成unary energy (形状: (n_labels, H*W))
    unary = unary_from_labels(labels, n_labels, gt_prob=gt_prob, zero_unsure=False)
    unary = np.ascontiguousarray(unary, dtype=np.float32)
    d.setUnaryEnergy(unary)

    # 添加pairwise项
    d.addPairwiseGaussian(sxy=3, compat=3)
    d.addPairwiseBilateral(sxy=50, srgb=5, rgbim=np.ascontiguousarray(img), compat=10)

    # 执行CRF推理
    q = d.inference(t)
    refined = np.argmax(np.array(q).reshape((n_labels, h, w)), axis=0).astype(np.uint8)
    return refined

def crf_inference_label(img, labels, t=10, n_labels=2, gt_prob=0.7):
    """
    使用DenseCRF对标签进行细化
    img: 原始图像(H, W, 3)
    labels: 初始预测结果(H, W)，二值或多类
    t: CRF推理迭代次数
    n_labels: 类别数（这里为2）
    """
    h, w = img.shape[:2]
    d = dcrf.DenseCRF2D(w, h, n_labels)
    unary = unary_from_labels(labels, n_labels, gt_prob=gt_prob, zero_unsure=False)
    d.setUnaryEnergy(unary)

    # 高斯项：仅考虑像素空间距离
    d.addPairwiseGaussian(sxy=3, compat=3)
    # 双边项：考虑像素距离和颜色相似度
    d.addPairwiseBilateral(sxy=50, srgb=5, rgbim=np.ascontiguousarray(img), compat=10)

    q = d.inference(t)
    refined = np.argmax(np.array(q).reshape((n_labels, h, w)), axis=0)
    return refined

def make_resnet_crf():
    # 路径设置
    input_dir = r"F:/DWSLNet-main/result/cam"
    output_dir = r"F:/DWSLNet-main/result/crf/fuse_net"
    os.makedirs(output_dir, exist_ok=True)

    # 遍历并处理文件
    files = [f for f in os.listdir(input_dir) if "fuse_net" in f and f.endswith(".npz")]

    for f in tqdm(files, desc="CRF Processing", unit="file"):
        file_path = os.path.join(input_dir, f)

        # 加载 npz 文件 (形状: 4,256,256)
        data = np.load(file_path)
        cams = data["stage1"] if "stage1" in data else data[list(data.keys())[0]]  # 兼容键名
        # cams 形状 (4,256,256)，先对每张图归一化再取平均
        avg_cam = cams[3]
        avg_cam=(avg_cam-avg_cam.min())/(avg_cam.max()-avg_cam.min()+1e-8)
        # 将 avg_cam 转为初始伪标签（阈值0.5）
        init_labels = (avg_cam > 0.5).astype(np.uint8)

        # 为了做CRF，生成一个假RGB图像或根据需要加载原始图像
        # 这里用归一化的avg_cam生成灰度图转为3通道作为输入
        img_for_crf = np.stack([avg_cam * 255] * 3, axis=-1).astype(np.uint8)

        # 执行CRF推理
        refined = crf_inference_label_for_fuse(img_for_crf, init_labels, t=10, n_labels=2)

        # 转为0/255二值伪标签保存
        refined_binary = (refined * 255).astype(np.uint8)
        save_path = os.path.join(output_dir, f.replace(".npz", ".png"))
        Image.fromarray(refined_binary).save(save_path)

def normalize_band(band):
    band_min, band_max = band.min(), band.max()
    if band_max > band_min:
        return (band - band_min) / (band_max - band_min)
    else:
        return np.zeros_like(band)


if __name__ == '__main__':
    # 配置路径
    txt_file = 'E:/DWSLNet-main/voc12/label_1.txt'
    input_dir = r"F:/DWSLNet-main/result/cam"         # 存放npz
    output_dir = r"F:/DWSLNet-main/result/crf2/test_diff_nbr_cam"
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据集
    dataset = voc12.datasetloader.MultiTemporalDataset(txt_file, mode=9)
    print(len(dataset))

    for sample in tqdm(dataset, desc="CRF Processing", unit="img"):
        name = sample['name']  # loc8_000002
        raw_img = sample['raw_img']
        img_red = raw_img[3]
        img_nir = raw_img[7]
        # 前面使用的是RED,SWIR,NIR

        # swir
        name = voc12.datasetloader.mapper_path_to_img_dict_based(name)
        # swir = sample['swir']
        swir = sample['raw_swir']
        pre_swir = sample['pre_swir']
        diff_swir = swir - pre_swir
        img_nbr = (img_nir - swir) / (img_nir + swir + 1e-6)

        # 拼接成仿RGB

        # 对应npz文件
        cam_file = os.path.join(input_dir, f"{name}_fuse_net.npz")
        if not os.path.exists(cam_file):
            print(f"Warning: {cam_file} not found, skipped.")

        # 加载cam
        data = np.load(cam_file)
        cam1 = data['stage1']  # cls分支
        cam2 = data['stage2']  # diff分支

        cam1 = cam1.squeeze()
        cam2 = cam2.squeeze()

        for cam, suffix in zip([cam1, cam2], ["cls", "diff"]):
            # Otsu 阈值法

            # diff_swir_norm = normalize_band(diff_swir)
            # img_nbr_norm = normalize_band(img_nbr)

            img_for_crf = np.stack([diff_swir, img_nbr, cam], axis=-1)
            #-----------------------

            img_min,img_max=img_for_crf.min(),img_for_crf.max()
            if img_max>img_min:
                img_for_crf = (255 * (img_for_crf - img_min) / (img_max - img_min)).astype(np.uint8)
            else:
                img_for_crf = np.zeros_like(img_for_crf, dtype=np.uint8)

            #-----------------------


            # img_min, img_max = img_for_crf.min(), img_for_crf.max()
            # if img_max > img_min:  # 避免除0
            #     img_for_crf = (255 * (img_for_crf - img_min) / (img_max - img_min)).astype(np.uint8)
            # else:
            #     img_for_crf = np.zeros_like(img_for_crf, dtype=np.uint8)

            # cam_uint8 = (cam * 255).astype(np.uint8)
            # otsu_thr, otsu_img = cv2.threshold(cam_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # init_labels=(otsu_img>0).astype(np.uint8)
            init_labels = (cam > 0.44).astype(np.uint8)


            # CRF推理
            refined = crf_inference_label_for_fuse(img_for_crf, init_labels, t=10, n_labels=2)

            # 保存
            refined_binary = (refined * 255).astype(np.uint8)
            save_path = os.path.join(output_dir, f"{name}_{suffix}_half.png")
            Image.fromarray(refined_binary).save(save_path)

def arg():
    # diff_nbr_cam
    output_dir = r"F:/DWSLNet-main/result/crf2/diff_nbr_cam"
    # swir_nbr_cam
    output_dir = r"F:/DWSLNet-main/result/crf2/swir_nbr_cam"
    # swir_red_nir
    output_dir = r"F:/DWSLNet-main/result/crf2/swir_red_nir"


"""
if __name__ == '__main__':
    txt_file = 'E:/DWSLNet-main/voc12/label_1.txt'
    input_dir = r"F:/DWSLNet-main/result/cam"         # 存放npz
    output_dir = r"F:/DWSLNet-main/result/crf2/diff_nbr_cam_fuse_net_norm"
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据集
    dataset = voc12.datasetloader.MultiTemporalDataset(txt_file, mode=9)
    sample=dataset[1645]
    name = sample['name']  # loc8_000002
    raw_img = sample['raw_img']
    img_red = raw_img[3]
    img_nir = raw_img[7]
    # 前面使用的是RED,SWIR,NIR

    # swir
    name = voc12.datasetloader.mapper_path_to_img_dict_based(name)
    # swir = sample['swir']
    swir = sample['raw_swir']
    pre_swir = sample['pre_swir']
    diff_swir = swir - pre_swir
    img_nbr = (img_nir - swir) / (img_nir + swir + 1e-6)

    # 拼接成仿RGB

    # 对应npz文件
    cam_file = os.path.join(input_dir, f"{name}_fuse_net.npz")
    if not os.path.exists(cam_file):
        print(f"Warning: {cam_file} not found, skipped.")

    # 加载cam
    data = np.load(cam_file)
    cam1 = data['stage1']  # cls分支
    cam2 = data['stage2']  # diff分支

    cam1 = cam1.squeeze()
    cam2 = cam2.squeeze()
    #
    # plt.figure(figsize=(10, 4))
    #
    # plt.subplot(1, 2, 1)
    # plt.imshow(cam1, cmap='jet')  # 热力图风格
    # plt.title('CAM1 (cls branch)')
    # plt.axis('off')
    #
    # plt.subplot(1, 2, 2)
    # plt.imshow(cam2, cmap='jet')
    # plt.title('CAM2 (diff branch)')
    # plt.axis('off')
    #
    # plt.tight_layout()
    # plt.show()

    for cam, suffix in zip([cam1, cam2], ["cls", "diff"]):
        # Otsu 阈值法

        diff_swir_norm = normalize_band(diff_swir)
        img_nbr_norm = normalize_band(img_nbr)

        img_for_crf = np.stack([diff_swir_norm, img_nbr_norm, cam], axis=-1).astype(np.uint8)
        # img_min, img_max = img_for_crf.min(), img_for_crf.max()
        # if img_max > img_min:  # 避免除0
        #    img_for_crf = (255 * (img_for_crf - img_min) / (img_max - img_min)).astype(np.uint8)
        # else:
        #     img_for_crf = np.zeros_like(img_for_crf, dtype=np.uint8)
        # cam_uint8 = (cam * 255).astype(np.uint8)
        # otsu_thr, otsu_img = cv2.threshold(cam_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # init_labels=(otsu_img>0).astype(np.uint8)
        init_labels = (cam > 0.5).astype(np.uint8)

        # CRF推理
        refined = crf_inference_label_for_fuse(img_for_crf, init_labels, t=10, n_labels=2)

        # 保存
        refined_binary = (refined * 255).astype(np.uint8)
        save_path = os.path.join(output_dir, f"{name}_{suffix}_otsu.png")
        Image.fromarray(refined_binary).save(save_path)
"""