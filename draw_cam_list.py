import numpy as np
import matplotlib.pyplot as plt
import cv2
import rasterio
import os
import voc12.datasetloader

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


def visualize_cam(cam_path, img_path):
    # 使用rasterio读取第10波段
    with rasterio.open(img_path) as src:
        band10 = src.read(10)  # 读取第10波段
        # 保持原始数据精度进行归一化
        band10_norm = cv2.normalize(band10, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 加载CAM数据
    cam = np.load(cam_path)  # shape: [2,256,256]

    # 处理第一个类别的CAM (只取第一个类别)
    heatmap = cam[1]
    # 尺寸对齐
    if band10_norm.shape != heatmap.shape:
        heatmap = cv2.resize(heatmap, band10_norm.shape[::-1])  # 适配任意尺寸

    # 热力图处理
    heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    # 转换为RGB格式
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # 叠加显示
    blended = cv2.addWeighted(
        cv2.cvtColor(band10_norm, cv2.COLOR_GRAY2RGB),  # 灰度转RGB
        0.7,
        heatmap_rgb,
        0.3,
        0
    )

    return band10_norm, blended


def draw_arb(img_path: str):
    loaded_data = np.load(img_path)
    strided_cam = loaded_data['strided_cam']
    highres_cam = loaded_data['highres_cam']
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


def visualize_all_comparisons(img_raw_list):
    """
    可视化多个图像的不同方法对比
    img_raw_list: 图像名称列表
    """
    num_images = len(img_raw_list)
    # 创建画布，调整figsize以更好地适应内容
    fig, axes = plt.subplots(num_images, 7, figsize=(30, 4 * num_images))
    plt.subplots_adjust(wspace=0.01, hspace=0.01)  # 设置相同的行列间距

    # 设置列标题
    column_titles = [
        "原图",
        "渐进式微调无引导",
        "渐进式微调+SWIR引导",
        "单标签+SWIR引导",
        "渐进式微调+NBR引导",
        "Strided CAM",
        "Highres CAM"
    ]

    # 调整列标题位置，使其更贴近图像
    for col_idx in range(7):
        axes[0, col_idx].set_title(column_titles[col_idx], fontsize=10, pad=2)

    for i, img_raw in enumerate(img_raw_list):
        try:
            # 假设这是获取原始图像路径的函数
            img = voc12.datasetloader.mapper_img_to_path_dic_based(img_raw)

            # 1. 显示原始波段
            with rasterio.open(img) as src:
                band10 = src.read(10)
                band10_norm = cv2.normalize(band10, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            axes[i, 0].imshow(band10_norm, cmap='gray')
            axes[i, 0].axis('off')
            # 2. 渐进式微调无引导
            _, blended_bce = visualize_cam(f"E:/DWSLNet-main/result/cam/{img_raw}_weitiao_wuyindao.npy", img)
            axes[i, 1].imshow(blended_bce)
            axes[i, 1].axis('off')

            # 3. 渐进式微调+SWIR引导
            _, blended_weitiao = visualize_cam(f"E:/DWSLNet-main/result/cam/{img_raw}_weitiao.npy", img)
            axes[i, 2].imshow(blended_weitiao)
            axes[i, 2].axis('off')

            # 4. 单标签+SWIR引导
            _, blended_swir = visualize_cam(f"E:/DWSLNet-main/result/cam/{img_raw}_swir.npy", img)
            axes[i, 3].imshow(blended_swir)
            axes[i, 3].axis('off')

            # 5. 渐进式微调+NBR引导
            _, blended_nbr = visualize_cam(f"E:/DWSLNet-main/result/cam/{img_raw}_nbr.npy", img)
            axes[i, 4].imshow(blended_nbr)
            axes[i, 4].axis('off')

            # 6-7. Strided CAM和Highres CAM
            heatmap_rgb1, heatmap_rgb2 = draw_arb(f"result/cam/{img_raw}_arb.npy.npz")
            axes[i, 5].imshow(heatmap_rgb1)
            axes[i, 5].axis('off')

            axes[i, 6].imshow(heatmap_rgb2)
            axes[i, 6].axis('off')

            # 设置行标题为图像名称，进一步调整位置
            axes[i, 0].text(-0.01, 0.5, img_raw, va='center', ha='right', rotation='vertical',
                            transform=axes[i, 0].transAxes, fontsize=9)

        except Exception as e:
            print(f"处理图像 {img_raw} 时出错: {e}")
            # 如果出错，在对应的位置显示错误信息
            for j in range(7):
                axes[i, j].text(0.5, 0.5, f"Error: {str(e)}", ha='center', va='center', color='red')
                axes[i, j].axis('off')

    # 调整画布边缘，使内容更加紧凑
    plt.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)

    plt.savefig('combined_comparison.png', bbox_inches='tight', dpi=300)
    plt.show()


if __name__ == "__main__":
    # 设置要比较的图像列表
    img_raw_list = [
        "loc2_000040",
        "loc2_000041",
        "loc2_000047",
        "loc17_000068",
        "loc3_000153"
    ]

    visualize_all_comparisons(img_raw_list)