import numpy as np
import rasterio
import matplotlib.pyplot as plt
from typing import Optional
from skimage.transform import resize
import os

import voc12.datasetloader
import torch

import numpy as np


def inspect_cam_file(cam_path):
    try:
        data = np.load(cam_path, allow_pickle=True)
        print("=== CAM文件诊断报告 ===")
        print(f"数据类型: {type(data)}")

        if isinstance(data, np.ndarray):
            print(f"数组维度: {data.ndim}")
            print(f"数组形状: {data.shape}")
            print(f"元素类型: {data.dtype}")

            # 检查第一个元素
            if data.size > 0:
                first_element = data.flat[0]
                print(f"首元素类型: {type(first_element)}")
                if isinstance(first_element, (np.generic, np.ndarray)):
                    print("首元素内容示例:", first_element)
                else:
                    print("首元素非数值类型，可能是:", str(first_element)[:100])
        else:
            print("非数组对象类型:", type(data))

    except Exception as e:
        print("诊断失败:", str(e))


import numpy as np
import rasterio
import matplotlib.pyplot as plt
import cv2


def visualize_cam(cam_path, img_path):
    # 使用rasterio读取第10波段[1,7](@ref)
    with rasterio.open(img_path) as src:
        band10 = src.read(10)  # 读取第10波段
        # 保持原始数据精度进行归一化[3,8](@ref)
        band10_norm = cv2.normalize(band10, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 加载CAM数据
    cam = np.load(cam_path)  # shape: [2,256,256]

    # 创建matplotlib画布
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    plt.subplots_adjust(wspace=0.05)  # 调整子图间距

    # 显示原始波段
    axes[0].imshow(band10_norm, cmap='gray')  # 直接显示灰度图[4,8](@ref)
    axes[0].set_title('Band 10 (Gray)')

    # 处理两个类别的CAM
    for i in range(2):
        heatmap = cam[i]
        # 尺寸对齐
        if band10_norm.shape != heatmap.shape:
            heatmap = cv2.resize(heatmap, band10_norm.shape[::-1])  # 适配任意尺寸[6](@ref)

        # 热力图处理（保持OpenCV处理流程）
        heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

        # 转换为RGB格式（matplotlib需要RGB顺序）[4,8](@ref)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # 叠加显示
        blended = cv2.addWeighted(
            cv2.cvtColor(band10_norm, cv2.COLOR_GRAY2RGB),  # 灰度转RGB
            0.7,
            heatmap_rgb,
            0.3,
            0
        )

        # 显示叠加结果
        axes[i + 1].imshow(blended)
        axes[i + 1].set_title(f'Class {i + 1} Heatmap')

    # 关闭坐标轴
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.savefig('combined_view.png', bbox_inches='tight', dpi=300)  # 保存高清图[5](@ref)
    plt.show()


def draw_arb(img_path: str):
    loaded_data = np.load(img_path)
    # strided_cam=loaded_data['strided_cam']
    # highres_cam=loaded_data['highres_cam']
    strided_cam = loaded_data['trad_cam']
    highres_cam = loaded_data['guid_cam']
    if strided_cam.ndim == 4:  # 如果是[1, 1, H, W]格式
        strided_cam = strided_cam[0, 0]  # 转为[H, W]
    if highres_cam.ndim == 4:
        highres_cam = highres_cam[0, 0]
    strided_cam = ((strided_cam - strided_cam.min()) /
                   (strided_cam.max() - strided_cam.min() + 1e-8) * 255).astype(np.uint8)
    highres_cam = ((highres_cam - highres_cam.min()) /
                   (highres_cam.max() - highres_cam.min() + 1e-8) * 255).astype(np.uint8)

    # 生成热图
    heatmap_color1 = cv2.applyColorMap(strided_cam, cv2.COLORMAP_JET)
    heatmap_rgb1 = cv2.cvtColor(heatmap_color1, cv2.COLOR_BGR2RGB)

    heatmap_color2 = cv2.applyColorMap(highres_cam, cv2.COLORMAP_JET)
    heatmap_rgb2 = cv2.cvtColor(heatmap_color2, cv2.COLOR_BGR2RGB)

    return heatmap_rgb1, heatmap_rgb2


def show_heatmaps(heatmap1, heatmap2, title1="Strided CAM", title2="Highres CAM"):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    ax1.imshow(heatmap1)
    ax1.set_title(title1)
    ax1.axis('off')

    ax2.imshow(heatmap2)
    ax2.set_title(title2)
    ax2.axis('off')

    plt.tight_layout()
    plt.show()


import rasterio
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def visualize_cam_with_overlay(cam_path, img_path, band_index=10):
    """
    将CAM热力图叠加到原始图像上显示

    参数:
        cam_path (str): CAM数据文件路径 (.npz)
        img_path (str): 原始图像文件路径 (GeoTIFF)
        band_index (int): 用于显示的波段索引 (默认为10)
    """
    # 1. 加载原始图像数据
    with rasterio.open(img_path) as src:
        band_data = src.read(band_index)

        # 获取图像元数据用于可视化
        transform = src.transform
        crs = src.crs
        extent = [transform[2],
                  transform[2] + transform[0] * src.width,
                  transform[5] + transform[4] * src.height,
                  transform[5]]

        # 归一化波段数据用于显示
        band_norm = cv2.normalize(band_data, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        band_rgb = cv2.cvtColor(band_norm, cv2.COLOR_GRAY2RGB)  # 转换为RGB用于叠加

    # 2. 加载CAM数据
    cam_data = np.load(cam_path)
    trad_cam = cam_data['trad_cam']
    guid_cam = cam_data['guid_cam']

    # 处理CAM数据维度
    if trad_cam.ndim == 4:
        trad_cam = trad_cam[0, 0]  # 从[1, 1, H, W]转为[H, W]
    if guid_cam.ndim == 4:
        guid_cam = guid_cam[0, 0]

    # 3. 调整CAM大小以匹配原始图像
    if band_data.shape != trad_cam.shape:
        trad_cam = cv2.resize(trad_cam, band_data.shape[::-1])
    if band_data.shape != guid_cam.shape:
        guid_cam = cv2.resize(guid_cam, band_data.shape[::-1])

    # 4. 归一化CAM数据
    trad_cam_norm = cv2.normalize(trad_cam, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    guid_cam_norm = cv2.normalize(guid_cam, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


    # 5. 创建热力图 (使用JET色彩映射)
    trad_heatmap = cv2.applyColorMap(trad_cam_norm, cv2.COLORMAP_JET)
    trad_heatmap_rgb = cv2.cvtColor(trad_heatmap, cv2.COLOR_BGR2RGB)

    guid_heatmap = cv2.applyColorMap(guid_cam_norm, cv2.COLORMAP_JET)
    guid_heatmap_rgb = cv2.cvtColor(guid_heatmap, cv2.COLOR_BGR2RGB)

    # 6. 创建叠加图像
    trad_blended = cv2.addWeighted(band_rgb, 0.6, trad_heatmap_rgb, 0.4, 0)
    guid_blended = cv2.addWeighted(band_rgb, 0.6, guid_heatmap_rgb, 0.4, 0)

    # 7. 创建可视化布局
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 3, figure=fig)

    # 7.1 原始图像
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(band_norm, cmap='gray', extent=extent)
    ax1.set_title(f'Band {band_index} (Gray Scale)')
    ax1.set_xlabel('Easting')
    ax1.set_ylabel('Northing')

    # 7.2 传统CAM热力图
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(trad_heatmap_rgb, extent=extent)
    ax2.set_title('Traditional CAM Heatmap')

    # 7.3 引导CAM热力图
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(guid_heatmap_rgb, extent=extent)
    ax3.set_title('Guided CAM Heatmap')

    # 7.4 传统CAM叠加效果
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(trad_blended, extent=extent)
    ax4.set_title('Traditional CAM Overlay')

    # 7.5 引导CAM叠加效果
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(guid_blended, extent=extent)
    ax5.set_title('Guided CAM Overlay')

    # 7.6 差异图
    diff = np.abs(trad_cam_norm - guid_cam_norm)
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(diff, cmap='viridis', extent=extent)
    ax6.set_title('Difference (Trad vs Guided)')

    # 7.7 放大区域对比 (左上角)
    zoom_extent = [
        extent[0] + (extent[1] - extent[0]) * 0.1,
        extent[0] + (extent[1] - extent[0]) * 0.4,
        extent[2] + (extent[3] - extent[2]) * 0.1,
        extent[2] + (extent[3] - extent[2]) * 0.4
    ]

    ax7 = fig.add_subplot(gs[2, 0])
    ax7.imshow(band_norm, cmap='gray', extent=extent)
    ax7.imshow(trad_heatmap_rgb, alpha=0.4, extent=extent)
    ax7.set_xlim(zoom_extent[:2])
    ax7.set_ylim(zoom_extent[2:])
    ax7.set_title('Zoomed Trad Overlay')

    ax8 = fig.add_subplot(gs[2, 1])
    ax8.imshow(band_norm, cmap='gray', extent=extent)
    ax8.imshow(guid_heatmap_rgb, alpha=0.4, extent=extent)
    ax8.set_xlim(zoom_extent[:2])
    ax8.set_ylim(zoom_extent[2:])
    ax8.set_title('Zoomed Guided Overlay')

    # 7.8 颜色条
    ax9 = fig.add_subplot(gs[2, 2])
    gradient = np.linspace(0, 1, 256).reshape(1, 256)
    ax9.imshow(gradient, aspect='auto', cmap='jet')
    ax9.set_title('Heatmap Intensity')
    ax9.set_yticks([])
    ax9.set_xticks([0, 255])
    ax9.set_xticklabels(['Low', 'High'])

    # 8. 添加标题和调整布局
    plt.suptitle(f'CAM Visualization - {img_path}', fontsize=16)
    plt.tight_layout()
    plt.subplots_adjust(top=0.95, hspace=0.3, wspace=0.2)

    # 9. 保存和显示
    output_path = f"cam_overlay_band{band_index}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved visualization to: {output_path}")
    plt.show()




if __name__ == '__main__':
    img_raw = "loc11_000215"
    # img_raw="loc17_000051"
    # heatmap1, heatmap2 = draw_arb(f"result/cam/{img_raw}_firenet_phy.npy.npz")
    img = voc12.datasetloader.mapper_img_to_path_dic_based(img_raw)
    visualize_cam_with_overlay(f"result/cam/{img_raw}_FDN_net.npy.npz", img)
    visualize_cam_with_overlay(f"result/cam/{img_raw}_FDN_without_BAI.npy.npz",img)
    visualize_cam_with_overlay(f"result/cam/{img_raw}_FDN_strain_guided.npy.npz",img)
    # visualize_cam_with_overlay(f"result/cam/{img_raw}_firenet_phy_guided3.npy.npz",img)

    """
    heatmap1,heatmap2=draw_arb(f"result/cam/{img_raw}_firenet.npy.npz")
    show_heatmaps(heatmap1, heatmap2)

    img = voc12.datasetloader.mapper_img_to_path_dic_based(img_raw)

    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_swir.npy", img)
    # 使用原版单标签训练的网络
    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_BCE.npy", img)
    # 使用四标签渐进式微调训练+swir引导的网络
    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_weitiao.npy", img)
    # 使用四标签渐进式微调训练+nbr引导的网络
    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_nbr.npy", img)
    """

    # 调用示例
    """

if __name__ == '__main__':
    img_raw = "loc11_000215"
    img = voc12.datasetloader.mapper_img_to_path_dic_based(img_raw)
    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_swir.npy", img)
    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_BCE.npy", img)
    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_weitiao.npy", img)
    visualize_cam(f"E:\DWSLNet-main\\result\cam\\{img_raw}_raw.npy", img)

    # loc13_000340
    # loc11_000215
    # inspect_cam_file(r"E:/DWSLNet-main/result/cam/loc2_000014.npy")
    """
    """
    import voc12.datasetloader
    cam_path='loc5_000027'
    path=voc12.datasetloader.mapper_img_to_path_dic_based(cam_path)
    cam_path=f"E:/DWSLNet-main/result/cam/{cam_path}.npy"
    show_multi_img(path,cam_path)
    """
