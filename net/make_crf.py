import argparse, os, sys

import cv2
import numpy as np
import imageio
from PIL import Image
import torch
import random

from matplotlib import pyplot as plt, cm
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
    # -------------------------- 1. 路径配置（新增单独保存目录） --------------------------
    txt_file = 'C:/Users/dell/Desktop/files2.txt'
    input_dir = r"F:/DWSLNet-main/result/cam/ours"  # 存放npz文件
    # output_dir = r"F:/DWSLNet-main/result/crf2/test_diff_nbr_cam"
    output_dir=f"F:/val/visual/ours2"
    os.makedirs(output_dir,exist_ok=True)

    # 创建3类输出目录：1.原有对比图 2.单独SWIR灰度图 3.单独CAM2热图
    # heatmap_combined_dir = os.path.join(output_dir, "combined_heatmaps")  # 原有三图对比
    # swir_gray_dir = os.path.join(output_dir, "swir_normalized_gray")  # 单独SWIR灰度图
    # cam2_single_dir = os.path.join(output_dir, "cam2_normalized_heatmap")  # 单独CAM2热图
    # os.makedirs(heatmap_combined_dir, exist_ok=True)
    # os.makedirs(swir_gray_dir, exist_ok=True)
    # os.makedirs(cam2_single_dir, exist_ok=True)

    # -------------------------- 2. 加载数据集 --------------------------
    dataset = voc12.datasetloader.MultiTemporalDataset(txt_file, mode=9)
    print(f"数据集大小: {len(dataset)}")

    # -------------------------- 3. 逐样本处理 --------------------------
    for sample in tqdm(dataset, desc="Processing (SWIR + CAM2)", unit="img"):
        name = sample['name']
        raw_img = sample['raw_img']
        img_nir = raw_img[7]  # NIR通道（仅用于NBR计算，不影响可视化）

        # 处理图像名称和SWIR数据
        name = voc12.datasetloader.mapper_path_to_img_dict_based(name)
        swir = sample['raw_swir']  # 原始SWIR数据
        pre_swir = sample['pre_swir']  # 前期SWIR（仅用于diff计算）
        diff_swir = swir - pre_swir  # 差分SWIR（未用到可视化）
        img_nbr = (img_nir - swir) / (img_nir + swir + 1e-6)  # NBR（未用到可视化）
        img_nbr = np.asarray(img_nbr)

        # -------------------------- 4. 加载CAM数据并处理维度 --------------------------
        cam_file = os.path.join(input_dir, f"{name}_fuse_net.npz")
        if not os.path.exists(cam_file):
            print(f"Warning: {cam_file} not found, skipped.")
            continue

        data = np.load(cam_file)
        cam1 = data['stage1'].squeeze()  # cls分支（挤压多余维度，如(1,H,W)→(H,W)）
        cam2 = data['stage2'].squeeze()  # diff分支（同上）

        # -------------------------- 5. 核心：SWIR和CAM2的0-1归一化 --------------------------
        # SWIR归一化（避免原始值范围异常导致灰度图过亮/过暗）
        swir_norm = (swir - swir.min()) / (swir.max() - swir.min() + 1e-8)  # +1e-8防止除零
        # CAM2归一化（确保热图颜色映射均匀）
        cam2_norm = (cam2 - cam2.min()) / (cam2.max() - cam2.min() + 1e-8)

        # -------------------------- 6. 1. 单独保存：SWIR归一化灰度图 --------------------------
        # 灰度图用cm.gray映射，保存为单通道视觉效果
        # plt.figure(figsize=(8, 8))
        # plt.imshow(swir_norm, cmap=cm.gray)  # 灰度配色
        # plt.title(f'SWIR Normalized (0-1) - {name}', fontsize=12)
        # plt.axis('off')  # 关闭坐标轴
        # # 保存路径（文件名含"swir_gray"便于区分）
        # swir_save_path = os.path.join(swir_gray_dir, f"{name}_swir_normalized_gray.png")
        # plt.tight_layout()
        # plt.savefig(swir_save_path, bbox_inches='tight', dpi=300)  # dpi=300保证清晰度
        # plt.close()  # 关闭画布释放内存

        # -------------------------- 7. 2. 单独保存：CAM2归一化热图 --------------------------
        # 热图用cm.jet配色（经典热图色系，高对比度）
        """
        plt.figure(figsize=(8, 8))
        plt.imshow(swir,cmap='gray')
        cam2_heatmap = plt.imshow(cam2_norm, cmap='jet',alpha=0.5)# 热图配色
        # plt.colorbar(cam2_heatmap, fraction=0.046, pad=0.04)  # 颜色条（标注0-1范围）
        # plt.title(f'CAM2 (diff branch) Normalized (0-1) - {name}', fontsize=12)
        plt.axis('off')
        # 保存路径（文件名含"cam2_heatmap"便于区分）
        cam2_save_path = os.path.join(output_dir, f"{name}.png")
        plt.tight_layout()
        plt.savefig(cam2_save_path, bbox_inches='tight', dpi=300)
        plt.close()
        """

        import matplotlib.colors as mcolors

        cmap_red = cm.get_cmap('jet')
        # 可以通过归一化对象调整颜色分布
        norm = mcolors.Normalize(vmin=0.3, vmax=1.0)  # 0.3以下为蓝绿，0.3-1.0映射到红色高亮区

        plt.figure(figsize=(8, 8))
        plt.imshow(swir, cmap='gray')  # SWIR底图
        plt.imshow(cam2_norm, cmap=cmap_red, alpha=0.5, norm=norm)  # CAM2热图叠加，红色更多
        plt.axis('off')

        # 保存
        cam2_save_path = os.path.join(output_dir, f"{name}.png")
        plt.tight_layout()
        plt.savefig(cam2_save_path, bbox_inches='tight', dpi=300)
        plt.close()

        # -------------------------- 8. 3. 保留：SWIR+CAM1+CAM2 三图对比（可选） --------------------------
        # 为对比图准备SWIR的RGB格式（单通道转三通道，便于叠加热图）
        # if len(swir_norm.shape) == 2:  # 若SWIR是单通道（H,W）
        #     swir_rgb = np.stack([swir_norm, swir_norm, swir_norm], axis=-1)  # 转（H,W,3）
        # else:  # 若已是三通道（极少情况）
        #     swir_rgb = swir_norm
        #
        # # CAM1归一化（仅用于对比图，不单独保存）
        # cam1_norm = (cam1 - cam1.min()) / (cam1.max() - cam1.min() + 1e-8)
        #
        # # 创建三图布局
        # fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        # # 子图1：SWIR归一化灰度图（RGB格式）
        # axes[0].imshow(swir_rgb)
        # axes[0].set_title(f'SWIR Normalized (0-1)\n{name}', fontsize=10)
        # axes[0].axis('off')
        # # 子图2：CAM1热图（叠加SWIR）
        # axes[1].imshow(swir_rgb)
        # cam1_heat = axes[1].imshow(cam1_norm, cmap=cm.jet, alpha=0.5)  # alpha=0.5控制透明度
        # axes[1].set_title('CAM1 (cls branch)\nNormalized (0-1)', fontsize=10)
        # axes[1].axis('off')
        # plt.colorbar(cam1_heat, ax=axes[1], fraction=0.046, pad=0.04)
        # # 子图3：CAM2热图（叠加SWIR）
        # axes[2].imshow(swir_rgb)
        # cam2_heat = axes[2].imshow(cam2_norm, cmap=cm.jet, alpha=0.5)
        # axes[2].set_title('CAM2 (diff branch)\nNormalized (0-1)', fontsize=10)
        # axes[2].axis('off')
        # plt.colorbar(cam2_heat, ax=axes[2], fraction=0.046, pad=0.04)
        #
        # # 保存对比图
        # combined_save_path = os.path.join(heatmap_combined_dir, f"{name}_combined_heatmaps.png")
        # plt.tight_layout()
        # plt.savefig(combined_save_path, bbox_inches='tight', dpi=300)
        # plt.close()
