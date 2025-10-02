import torch

import step.MWGM_Net
import voc12.datasetloader

import matplotlib.pyplot as plt

# 可视化通道std分布
from torch.utils.data import DataLoader
import os
import numpy as np
import rasterio
from tqdm import tqdm
from voc12.datasetloader import mapper_img_to_path_dic_based


def _check_zero_error_visual(print_std: bool = False, visual: bool = False):

    def check_std_for_all_images(base_path="E:/mapper", st_index=2, end_index=21, num_channels=10):
        """
        检查所有图片的标准差
        """
        # 初始化存储所有通道std的字典
        channel_std = {f"channel_{i}": [] for i in range(num_channels)}
        zero_std_images = []  # 记录存在零std的图片路径
        error_images = []  # 记录读取失败的图片路径

        # 遍历所有 loc{i}patch/patch 目录
        for i in range(st_index, end_index + 1):
            loc_dir = os.path.join(base_path, f"loc{i}patch", "patch")
            if not os.path.exists(loc_dir):
                print(f"警告：目录 {loc_dir} 不存在，跳过")
                continue

            # 遍历当前目录下的所有图片
            img_list = [f for f in os.listdir(loc_dir) if f.endswith(".tif")]
            for img_name in tqdm(img_list, desc=f"处理 loc{i}"):
                img_path = os.path.join(loc_dir, img_name)
                try:
                    # 使用 rasterio 读取 .tif 图片
                    with rasterio.open(img_path) as src:
                        img = src.read()  # 读取所有通道，形状为 [C, H, W]

                    # 确保通道数正确
                    if img.shape[0] == num_channels:
                        for c in range(num_channels):
                            std_val = np.std(img[c])  # 计算当前通道的std
                            channel_std[f"channel_{c}"].append(std_val)
                            if std_val == 0:
                                zero_std_images.append((img_path, c))
                    else:
                        print(f"警告：{img_path} 的通道数不符合要求（实际：{img.shape[0]}，预期：{num_channels}），跳过")
                except Exception as e:
                    error_images.append(img_path)
                    print(f"错误：读取 {img_path} 失败，原因：{e}")
                    continue

        # 汇总统计结果
        return channel_std, zero_std_images, error_images

    base_path = "E:/mapper"
    channel_std, zero_std_images, error_images = check_std_for_all_images(base_path)

    def plot_std_distribution(channel_std):
        plt.figure(figsize=(12, 6))
        for c in range(10):
            plt.subplot(2, 5, c + 1)
            plt.hist(channel_std[f"channel_{c}"], bins=50, alpha=0.7)
            plt.title(f"Channel {c} Std Distribution")
            plt.xlabel("Std Value")
            plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

    def print_statistics(channel_std):
        """
        输出统计量
        """
        print("各通道标准差统计信息：")
        for c in range(10):
            std_values = channel_std[f"channel_{c}"]
            if len(std_values) == 0:
                print(f"通道 {c}：无有效数据")
                continue
            min_std = np.min(std_values)
            max_std = np.max(std_values)
            mean_std = np.mean(std_values)
            median_std = np.median(std_values)
            print(
                f"通道 {c}：\n"
                f"  - 最小值：{min_std:.4f}\n"
                f"  - 最大值：{max_std:.4f}\n"
                f"  - 均值：{mean_std:.4f}\n"
                f"  - 中位数：{median_std:.4f}\n"
                f"  - 零值出现次数：{sum(1 for x in std_values if x == 0)}"
            )

    # 输出异常结果
    if zero_std_images:
        print("\n以下图片的指定通道标准差为零：")
        for img_path in zero_std_images:
            print(f"图片:{img_path}")
        # for img_path, c in zero_std_images:
        #    print(f"图片：{img_path}, 通道：{c}")

    if error_images:
        print("\n以下图片读取失败：")
        for img_path in error_images:
            print(f"图片：{img_path}")

    if print_std:
        print_statistics(channel_std)
    if visual:
        plot_std_distribution(channel_std)


def _check_zero_error_visual_1(print_std: bool = False, visual: bool = False):
    import os
    import numpy as np
    import rasterio
    from tqdm import tqdm
    import matplotlib.pyplot as plt

    mapper_root = "E:/mapper"
    pre_root = "F:/dataset"
    num_channels = 10

    # ✅ 指定跳过的完整路径列表（已标准化路径分隔符）
    file_list = [
        r"E:/mapper/loc4patch/patch/patch_12_tile_0000.tif",
        r"E:/mapper/loc4patch/patch/patch_12_tile_0019.tif",
        r"E:/mapper/loc4patch/patch/patch_13_tile_0000.tif",
        r"E:/mapper/loc4patch/patch/patch_3_tile_0000.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0000.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0001.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0014.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0015.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0028.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0042.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0056.tif",
        r"E:/mapper/loc7patch/patch/patch_6_tile_0070.tif",
        r"E:/mapper/loc8patch/patch/patch_10_tile_0000.tif",
        r"E:/mapper/loc8patch/patch/patch_10_tile_0001.tif",
        r"E:/mapper/loc8patch/patch/patch_10_tile_0019.tif",
        r"E:/mapper/loc8patch/patch/patch_10_tile_0038.tif",
        r"E:/mapper/loc8patch/patch/patch_12_tile_0000.tif",
        r"E:/mapper/loc8patch/patch/patch_4_tile_0000.tif",
        r"E:/mapper/loc8patch/patch/patch_4_tile_0008.tif",
        r"E:/mapper/loc8patch/patch/patch_4_tile_0016.tif",
        r"E:/mapper/loc8patch/patch/patch_7_tile_0000.tif",
        r"E:/mapper/loc8patch/patch/patch_7_tile_0001.tif",
        r"E:/mapper/loc8patch/patch/patch_7_tile_0010.tif",
        r"E:/mapper/loc8patch/patch/patch_7_tile_0020.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0078.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0079.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0080.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0091.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0092.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0093.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0094.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0095.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0096.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0097.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0104.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0105.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0106.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0107.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0108.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0109.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0110.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0111.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0112.tif",
        r"E:/mapper/loc13patch/patch/patch_0912_tile_0113.tif"
    ]
    skip_set = set(p.replace("\\", "/") for p in file_list)

    # 初始化结果容器
    post_std = {f"channel_{i}": [] for i in range(num_channels)}
    pre_std = {f"channel_{i}": [] for i in range(num_channels)}
    zero_std_images = []
    error_images = []

    for i in range(2, 25):  # loc2 到 loc24
        post_dir = os.path.join(mapper_root, f"loc{i}patch", "patch")
        if not os.path.exists(post_dir):
            print(f"⚠️ 目录不存在: {post_dir}")
            continue

        for post_name in tqdm(os.listdir(post_dir), desc=f"处理 loc{i}"):
            if not post_name.endswith(".tif"):
                continue

            post_path = os.path.join(post_dir, post_name).replace("\\", "/")
            if post_path in skip_set:
                continue

            # 构造 pre 图像路径
            pre_name = post_name.replace("patch", "pre", 1)
            pre_path = os.path.join(pre_root, f"loc{i}_pre", "patch", pre_name)

            for path, std_dict, tag in [(post_path, post_std, 'post'), (pre_path, pre_std, 'pre')]:
                if not os.path.exists(path):
                    error_images.append((path, f"{tag} 文件不存在"))
                    continue
                try:
                    with rasterio.open(path) as src:
                        img = src.read()
                    if img.shape[0] != num_channels:
                        error_images.append((path, f"{tag} 通道数错误: {img.shape[0]}"))
                        continue
                    for c in range(num_channels):
                        std_val = np.std(img[c])
                        std_dict[f"channel_{c}"].append(std_val)
                        if std_val == 0:
                            zero_std_images.append((path, c, tag))
                except Exception as e:
                    error_images.append((path, f"{tag} 读取失败: {str(e)}"))
                    continue

    # ========================
    # 可选输出
    # ========================
    def print_statistics(channel_std, tag):
        print(f"\n📊 {tag} 图像通道标准差统计：")
        for c in range(num_channels):
            stds = channel_std[f"channel_{c}"]
            if not stds:
                print(f"通道 {c}: 无数据")
                continue
            print(
                f"通道 {c}:\n"
                f"  - 最小: {np.min(stds):.4f}\n"
                f"  - 最大: {np.max(stds):.4f}\n"
                f"  - 均值: {np.mean(stds):.4f}\n"
                f"  - 中位数: {np.median(stds):.4f}\n"
                f"  - 零值个数: {sum(s == 0 for s in stds)}"
            )

    def plot_std_distribution(channel_std, tag):
        plt.figure(figsize=(12, 6))
        for c in range(num_channels):
            plt.subplot(2, 5, c + 1)
            plt.hist(channel_std[f"channel_{c}"], bins=50, alpha=0.7)
            plt.title(f"{tag} Channel {c}")
            plt.xlabel("Std")
            plt.ylabel("Freq")
        plt.tight_layout()
        plt.show()

    # 打印结果
    if zero_std_images:
        print("\n🟠 以下图像的某些通道标准差为零：")
        for path, c, tag in zero_std_images:
            print(f"图像: {path}, 通道: {c}, 时相: {tag}")

    if error_images:
        print("\n🔴 以下图像处理失败：")
        for path, reason in error_images:
            print(f"{path} - {reason}")

    if print_std:
        print_statistics(post_std, 'Post')
        print_statistics(pre_std, 'Pre')

    if visual:
        plot_std_distribution(post_std, 'Post')
        plot_std_distribution(pre_std, 'Pre')


def _check_std_from_label(label_path, base_path="E:/mapper", num_channels=10):
    """
    根据label.txt检查图像标准差
    参数:
        label_path: 标签文件路径
        base_path: 数据集根目录
        num_channels: 通道数
    """
    # 初始化数据结构
    channel_std = {f"channel_{i}": [] for i in range(num_channels)}
    zero_std_images = []
    error_log = []
    missing_files = []

    # 读取标签文件
    try:
        with open(label_path, 'r') as f:
            lines = [line.strip().split()[0] for line in f if line.strip()]
    except Exception as e:
        error_log.append(("label_file", f"读取失败: {str(e)}"))
        return channel_std, zero_std_images, error_log, missing_files

    # 处理每个文件
    for filename in tqdm(lines, desc="处理文件"):
        # 获取文件路径
        try:
            img_path = mapper_img_to_path_dic_based(filename)

            # 验证路径是否存在
            if not os.path.exists(img_path):
                missing_files.append(filename)
                continue

            # 读取和处理图像
            with rasterio.open(img_path) as src:
                img = src.read()

                # 通道验证
                if img.shape[0] != num_channels:
                    error_log.append((filename,
                                      f"通道数错误: 预期{num_channels} 实际{img.shape[0]}"))
                    continue

                # 计算标准差
                for c in range(num_channels):
                    std_val = np.std(img[c])
                    channel_std[f"channel_{c}"].append(std_val)
                    if std_val == 0:
                        zero_std_images.append((filename, c))

        except Exception as e:
            error_log.append((filename, f"处理失败: {str(e)}"))
            continue

    return channel_std, zero_std_images, error_log, missing_files





if __name__ == '__main__':
    _check_zero_error_visual_1(True,True)