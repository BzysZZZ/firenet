import importlib
import os
from tqdm import tqdm
import rasterio
import matplotlib.pyplot as plt
import numpy as np
import torch
import random

import voc12.datasetloader


def dataset_split():
    """
    切分数据集为train_mul.txt和val_mul.txt
    按1:9比例从label_0.txt和label_1.txt抽取验证集
    验证集总数为全量数据的1/4
    """
    # 文件路径配置
    label_0_path = "voc12/label_0.txt"
    label_1_path = "voc12/label_1.txt"
    train_file_path = "voc12/train_mul.txt"
    val_file_path = "voc12/val_mul.txt"

    # 读取原始数据
    with open(label_0_path, 'r') as f0:
        data_0 = f0.readlines()
    with open(label_1_path, 'r') as f1:
        data_1 = f1.readlines()

    # 计算验证集总量（网页3的1/4划分原则）
    total = len(data_0) + len(data_1)
    val_num = total // 4

    # 按1:9比例分配验证集样本（网页2的stratify思想）
    val_0_num = int(val_num * 0.9)  # label_0占90%
    val_1_num = val_num - val_0_num  # label_1占10%

    # 随机抽取样本（网页4的随机抽样实现）
    val_0 = random.sample(data_0, val_0_num)
    val_1 = random.sample(data_1, val_1_num)

    # 生成训练集数据（剩余样本）
    train_0 = [line for line in data_0 if line not in val_0]
    train_1 = [line for line in data_1 if line not in val_1]

    # 合并数据集（网页5的多文件合并方法）
    train_data = train_0 + train_1
    val_data = val_0 + val_1

    # 打乱数据顺序（网页3的随机化处理）
    random.shuffle(train_data)
    random.shuffle(val_data)

    # 写入文件（保持网页4的文件操作方式）
    with open(train_file_path, 'w') as train_file:
        train_file.writelines(train_data)
    with open(val_file_path, 'w') as val_file:
        val_file.writelines(val_data)

    # 打印统计信息（网页2的验证方法）
    print(f"Total samples: {total}")
    print(f"Train samples: {len(train_data)} ({len(train_data) / total:.1%})")
    print(f"Validation samples: {len(val_data)} ({len(val_data) / total:.1%})")
    print(f"Class 0 in Val: {len(val_0)}/{len(data_0)} ({len(val_0) / len(data_0):.1%})")
    print(f"Class 1 in Val: {len(val_1)}/{len(data_1)} ({len(val_1) / len(data_1):.1%})")


def re_split_dataset(rate=1.0):
    """
    参数:
        rate: 正类(0)和负类(1)的数量比值（rate = num_0 / num_1）
    """
    label_0_path = "voc12/label_0.txt"
    label_1_path = "voc12/label_1.txt"
    train_file_path = "voc12/train_mul_re.txt"
    val_file_path = "voc12/val_mul_re.txt"

    # 读取原始数据
    with open(label_1_path) as f1:
        data_1 = f1.readlines()  # 负类(1)的全部数据
    with open(label_0_path) as f0:
        data_0 = f0.readlines()  # 正类(0)的全部数据

    # 计算实际需要的正类样本数（基于rate和data_1的数量）
    total_1_num = len(data_1)
    total_0_num = int(total_1_num * rate)  # rate = num_0 / num_1
    total_0_sample = random.sample(data_0, total_0_num)  # 随机抽取正类样本

    # 划分验证集和训练集（比例1:3）
    val_ratio = 0.25  # 验证集比例25%
    val_1_num = int(total_1_num * val_ratio)
    val_0_num = int(total_0_num * val_ratio)

    # 随机采样验证集
    val_1_sample = random.sample(data_1, val_1_num)
    val_0_sample = random.sample(total_0_sample, val_0_num)

    # 训练集为剩余数据
    train_1_sample = [line for line in data_1 if line not in val_1_sample]
    train_0_sample = [line for line in total_0_sample if line not in val_0_sample]

    # 合并并打乱数据
    train_data = train_1_sample + train_0_sample
    val_data = val_1_sample + val_0_sample
    random.shuffle(train_data)
    random.shuffle(val_data)

    # 保存文件
    with open(train_file_path, 'w') as train_file:
        train_file.writelines(train_data)
    with open(val_file_path, 'w') as val_file:
        val_file.writelines(val_data)

    # 打印统计信息
    print(f"负类(1)总数: {total_1_num}, 正类(0)总数: {total_0_num}")
    print(f"训练集: {len(train_data)} = 负类 {len(train_1_sample)} + 正类 {len(train_0_sample)}")
    print(f"验证集: {len(val_data)} = 负类 {len(val_1_sample)} + 正类 {len(val_0_sample)}")
    print(
        f"正负类比例: 训练集={len(train_0_sample) / len(train_1_sample):.2f}:1, 验证集={len(val_0_sample) / len(val_1_sample):.2f}:1")


class MultispectralStatsCalculator:
    def __init__(self, num_bands=10):
        self.num_bands = num_bands
        self._sum = np.zeros(num_bands, dtype=np.float64)
        self._sum_sq = np.zeros(num_bands, dtype=np.float64)
        self._count = 0
        self.mean = None
        self.std = None

    def update(self, img_data):
        """
        更新统计量（单张影像）
        输入格式：C x H x W 的numpy数组
        """
        # 转换维度为 H x W x C
        img_data = np.moveaxis(img_data, 0, -1)

        # 展平空间维度
        flattened = img_data.reshape(-1, self.num_bands)

        # 过滤无效值（假设使用rasterio的nodata）
        valid_pixels = flattened[~np.isnan(flattened).any(axis=1)]

        # 累加统计量
        self._sum += valid_pixels.sum(axis=0)
        self._sum_sq += np.square(valid_pixels).sum(axis=0)
        self._count += valid_pixels.shape[0]

    def compute(self):
        """计算最终统计量"""
        if self._count == 0:
            raise ValueError("未提供有效数据")

        self.mean = self._sum / self._count
        self.std = np.sqrt(
            (self._sum_sq / self._count) - np.square(self.mean)
        )
        # 数值稳定性处理
        self.std = np.clip(self.std, a_min=1e-7, a_max=None)

    def save_stats(self, save_path):
        """保存统计量到.npz文件"""
        np.savez(
            save_path,
            mean=self.mean,
            std=self.std
        )

    @classmethod
    def load_stats(cls, load_path):
        """从文件加载统计量"""
        data = np.load(load_path)
        calculator = cls(num_bands=data['mean'].shape[0])
        calculator.mean = data['mean']
        calculator.std = data['std']
        return calculator

def calculate_dataset_stats(base_path="E:/mapper",
                            st_index=1,
                            end_index=30,
                            save_path="dataset_stats.npz"):
    file_list = [
        r"E:/mapper/loc4patch\patch\patch_12_tile_0000.tif",
        r"E:/mapper/loc4patch\patch\patch_12_tile_0019.tif",
        r"E:/mapper/loc4patch\patch\patch_13_tile_0000.tif",
        r"E:/mapper/loc4patch\patch\patch_3_tile_0000.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0000.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0001.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0014.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0015.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0028.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0042.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0056.tif",
        r"E:/mapper/loc7patch\patch\patch_6_tile_0070.tif",
        r"E:/mapper/loc8patch\patch\patch_10_tile_0000.tif",
        r"E:/mapper/loc8patch\patch\patch_10_tile_0001.tif",
        r"E:/mapper/loc8patch\patch\patch_10_tile_0019.tif",
        r"E:/mapper/loc8patch\patch\patch_10_tile_0038.tif",
        r"E:/mapper/loc8patch\patch\patch_12_tile_0000.tif",
        r"E:/mapper/loc8patch\patch\patch_4_tile_0000.tif",
        r"E:/mapper/loc8patch\patch\patch_4_tile_0008.tif",
        r"E:/mapper/loc8patch\patch\patch_4_tile_0016.tif",
        r"E:/mapper/loc8patch\patch\patch_7_tile_0000.tif",
        r"E:/mapper/loc8patch\patch\patch_7_tile_0001.tif",
        r"E:/mapper/loc8patch\patch\patch_7_tile_0010.tif",
        r"E:/mapper/loc8patch\patch\patch_7_tile_0020.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0078.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0079.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0080.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0091.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0092.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0093.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0094.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0095.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0096.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0097.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0104.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0105.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0106.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0107.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0108.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0109.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0110.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0111.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0112.tif",
        r"E:/mapper/loc13patch\patch\patch_0912_tile_0113.tif"
    ]

    calculator = MultispectralStatsCalculator(num_bands=10)

    for loc_idx in range(st_index, end_index + 1):
        # 处理 post 图像
        post_dir = os.path.join(base_path, f"loc{loc_idx}patch", "patch")
        if not os.path.exists(post_dir):
            print(f"警告：跳过不存在的目录 {post_dir}")
        else:
            img_files = [f for f in os.listdir(post_dir) if
                         f.endswith(".tif") and os.path.join(post_dir, f).replace("\\", "/") not in file_list]
            for img_file in tqdm(img_files, desc=f"[post] loc{loc_idx}"):
                img_path = os.path.join(post_dir, img_file)
                try:
                    with rasterio.open(img_path) as src:
                        img_data = src.read().astype(np.float32)
                        img_data[img_data == src.nodata] = np.nan
                        calculator.update(img_data)
                except Exception as e:
                    print(f"错误：处理 {img_path} 失败 - {str(e)}")

        # 处理 pre 图像
        pre_dir = os.path.join("F:/dataset", f"loc{loc_idx}_pre", "patch")
        if not os.path.exists(pre_dir):
            print(f"警告：跳过不存在的目录 {pre_dir}")
        else:
            img_files = [f for f in os.listdir(pre_dir) if f.endswith(".tif")]
            for img_file in tqdm(img_files, desc=f"[pre] loc{loc_idx}"):
                img_path = os.path.join(pre_dir, img_file)
                try:
                    with rasterio.open(img_path) as src:
                        img_data = src.read().astype(np.float32)
                        img_data[img_data == src.nodata] = np.nan
                        calculator.update(img_data)
                except Exception as e:
                    print(f"错误：处理 {img_path} 失败 - {str(e)}")

    calculator.compute()
    calculator.save_stats(save_path)
    print(f"统计量已保存至 {save_path}")
    return calculator


def random_test():
    # 使用示例
    import random
    import os

    # 定义抽样比例和总量
    total_items = 1000
    ratio_1 = 0.1  # label_1占比10%
    ratio_0 = 0.9  # label_0占比90%

    # 读取label_1文件
    with open('voc12/label_1.txt', 'r') as f1:
        lines_1 = [line.strip() for line in f1 if line.strip()]

    # 读取label_0文件
    with open('voc12/label_0.txt', 'r') as f0:
        lines_0 = [line.strip() for line in f0 if line.strip()]

    # 计算抽样数量
    num_1 = int(total_items * ratio_1)  # 100个
    num_0 = total_items - num_1  # 900个

    # 随机抽样（注意：需确保数据量足够）
    selected_1 = random.sample(lines_1, min(num_1, len(lines_1)))
    selected_0 = random.sample(lines_0, min(num_0, len(lines_0)))

    # 合并并打乱顺序
    combined = selected_1 + selected_0
    random.shuffle(combined)

    # 写入目标文件
    with open('voc12/test_mul.txt', 'w') as out:
        out.write('\n'.join(combined))


def visualize_dataset_sample(dataset, index=0, band_indices=None):
    """
    数据增强效果验证
    可视化数据集样本，包括原图、标签、增强后的图像和标签

    参数:
    - dataset: MultiLabelClassificationDataset 实例
    - index: 要可视化的样本索引
    - band_indices: 用于RGB显示的波段索引（默认为[2,1,0]，即R,G,B对应波段3,2,1）
    """
    # 设置随机种子，确保增强结果可复现
    if band_indices is None:
        band_indices = [3, 2, 1]
    # random.seed(42)
    # torch.manual_seed(42)

    mode = dataset.mode
    prob = dataset.augment_prob
    # 关闭增强，获取原图和标签
    dataset.mode = None
    dataset.augment_prob = 0.0
    original_sample = dataset[index]

    # 获取原图路径并使用rasterio打开
    img_path = f"{original_sample['name']}"
    with rasterio.open(img_path) as src:
        # 读取指定波段并转为numpy数组
        img_data = src.read(band_indices)  # 读取RGB波段
        img_data = np.transpose(img_data, (1, 2, 0))  # 转为(H,W,C)格式

        # 标准化到[0,1]范围用于显示
        if img_data.max() > 1:
            img_data = img_data / img_data.max()

    # 打开增强，获取增强后的图像和标签
    dataset.mode = mode
    dataset.augment_prob = prob
    augmented_sample = dataset[index]

    # 将增强后的图像转为numpy并调整通道顺序
    augmented_img = augmented_sample['img'].numpy()
    augmented_img = np.transpose(augmented_img[band_indices], (1, 2, 0))

    # 标准化增强后的图像
    if augmented_img.max() > 1:
        augmented_img = augmented_img / augmented_img.max()

    # 创建可视化
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    # 显示原图和标签
    ax1 = axes[0]
    ax1.imshow(img_data)
    ax1.set_title(f"Original Image - Labels: TL={original_sample['tl']}, TR={original_sample['tr']}, "
                  f"BL={original_sample['bl']}, BR={original_sample['br']}")

    # 显示增强后的图像和标签
    ax2 = axes[1]
    ax2.imshow(augmented_img)
    ax2.set_title(f"Augmented Image - Labels: TL={augmented_sample['tl']}, TR={augmented_sample['tr']}, "
                  f"BL={augmented_sample['bl']}, BR={augmented_sample['br']}")

    plt.tight_layout()
    plt.show()

    # 打印增强信息
    if augmented_sample['tl'] != original_sample['tl'] or augmented_sample['tr'] != original_sample['tr']:
        print("检测到水平翻转")
    if augmented_sample['tl'] != original_sample['tl'] or augmented_sample['bl'] != original_sample['bl']:
        print("检测到垂直翻转")

    """==============================数据增强验证==================================="""

    """from voc12.datasetloader import MultiLabelClassificationDataset

    dataset = MultiLabelClassificationDataset(
        normalizer=None,
        img_name_list_path='voc12/train_multi_label.txt',
        root_path='',  # 随机增强
        mode=None,
        augment_prob=0.5
    )

    # 可视化第0个样本
    visualize_dataset_sample(dataset, index=14)
    """


def calculate_indice(x):
    eps = 1e-6
    x_4 = x[3, :, :]  # RED
    x_8 = x[7, :, :]  # NIR
    x_9 = x[8, :, :]  # SWIR
    x_10 = x[-1, :, :]

    # 对x_4和x_8进行归一化处理：(x-1000)/10000
    x_4_norm = (x_4 - 1000.0) / 10000.0
    x_8_norm = (x_8 - 1000.0) / 10000.0

    # 创建有效像素掩码：x_4或x_8为0的像素，BAI应设为0
    valid_pixels = (x_4 > 0) & (x_8 > 0)

    # 初始化BAI为全0数组
    x_bai = torch.zeros_like(x_4, dtype=torch.float32)

    # 仅对有效像素计算BAI，并处理超过1100的值
    denominator = ((0.1 - x_4_norm) ** 2) + ((0.06 - x_8_norm) ** 2) + eps
    valid_bai = 1.0 / denominator
    valid_bai[valid_bai > 1100] = 0  # 将超过1100的值设为0

    # 应用掩码到BAI
    x_bai[valid_pixels] = valid_bai[valid_pixels]

    x_nbr = (x_8 - x_9) / (x_8 + x_9 + eps)  # 使用1.6的SWIR
    x_swir = x[-1, :, :]
    x_afri = (x_8 - 0.66 * x_10) / (x_8 + 0.66 * x_10 + eps)
    x_ndvi = (x_8 - x_4) / (x_8 + x_4 + eps)

    return x_swir, x_ndvi, x_nbr, x_afri, x_bai


def save_indices():
    # 加载数据集
    dataset = voc12.datasetloader.MultiTemporalDataset(
        'voc12/label.txt', root_path='voc12')

    # 初始化全局最小最大值
    min_values = np.full(5, np.inf)  # [min_swir, min_ndvi, min_nbr, min_afri, min_bai]
    max_values = np.full(5, -np.inf)

    # 遍历所有样本
    for i in tqdm(range(len(dataset)), desc="计算统计量（post+pre）"):
        sample = dataset[i]

        for key in ['raw_img', 'raw_pre']:  # 分别处理 post 和 pre
            x = sample[key]

            try:
                # 计算各项指数
                x_swir, x_ndvi, x_nbr, x_afri, x_bai = calculate_indice(x)

                current_min = np.array([
                    torch.min(x_swir).item(), torch.min(x_ndvi).item(),
                    torch.min(x_nbr).item(), torch.min(x_afri).item(),
                    torch.min(x_bai).item()
                ])

                current_max = np.array([
                    torch.max(x_swir).item(), torch.max(x_ndvi).item(),
                    torch.max(x_nbr).item(), torch.max(x_afri).item(),
                    torch.max(x_bai).item()
                ])

                # 更新全局 min/max
                min_values = np.minimum(min_values, current_min)
                max_values = np.maximum(max_values, current_max)

            except Exception as e:
                print(f"处理样本 {i} 的 {key} 时发生错误：{e}")

    # 保存统计数据
    all_stats = np.vstack([min_values, max_values])
    np.savez('multispectral_stats.npz',
             min_swir=all_stats[0, 0], max_swir=all_stats[1, 0],
             min_ndvi=all_stats[0, 1], max_ndvi=all_stats[1, 1],
             min_nbr=all_stats[0, 2], max_nbr=all_stats[1, 2],
             min_afri=all_stats[0, 3], max_afri=all_stats[1, 3],
             min_bai=all_stats[0, 4], max_bai=all_stats[1, 4])

    # 打印结果
    print("统计量计算完成并保存到 multispectral_stats.npz")
    print("各指标的最小值和最大值:")
    print("SWIR: 最小值={:.6f}, 最大值={:.6f}".format(all_stats[0, 0], all_stats[1, 0]))
    print("NDVI: 最小值={:.6f}, 最大值={:.6f}".format(all_stats[0, 1], all_stats[1, 1]))
    print("NBR:  最小值={:.6f}, 最大值={:.6f}".format(all_stats[0, 2], all_stats[1, 2]))
    print("AFRI: 最小值={:.6f}, 最大值={:.6f}".format(all_stats[0, 3], all_stats[1, 3]))
    print("BAI:  最小值={:.10f}, 最大值={:.10f}".format(all_stats[0, 4], all_stats[1, 4]))


import seaborn as sns
from net.CBAM_resnet import fire_Net

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def visualize_stage_heatmaps(tran_cams, titles=None, save_path=None):
    """
    可视化热图：前四个分别归一化到[0,1]，第五个为均值热图（同样归一化）
    """
    # 确保至少有四个热图
    assert len(tran_cams) >= 4, "需传入至少4个热图张量"

    # 设置默认标题
    if titles is None:
        titles = [f"热图{i + 1}" for i in range(4)]
        titles.append("四图均值")

    # 创建2×3的画布
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    # 存储所有归一化后的热图数据（用于计算均值）
    normalized_data = []

    # 处理前四个热图（分别归一化）
    for i in range(4):
        cam = tran_cams[i]
        # 确保张量维度正确
        assert cam.dim() == 4 and cam.shape[:2] == (1, 1), \
            f"张量{i + 1}形状应为(1,1,256,256)，实际为{cam.shape}"

        # 分离梯度并转换为numpy
        data = cam[0, 0].detach().cpu().numpy()

        # 归一化到[0,1]
        min_val, max_val = np.min(data), np.max(data)
        normalized = (data - min_val) / (max_val - min_val + 1e-8)
        normalized_data.append(normalized)

        # 绘制热图（使用统一的颜色映射）
        sns.heatmap(normalized, ax=axes[i], cmap='jet',
                    cbar=False, square=True,
                    xticklabels=False, yticklabels=False)
        axes[i].set_title(titles[i], fontsize=14)

    # 计算均值热图（并归一化）
    mean_data = np.mean(np.array(normalized_data), axis=0)
    mean_min, mean_max = np.min(mean_data), np.max(mean_data)
    normalized_mean = (mean_data - mean_min) / (mean_max - mean_min + 1e-8)

    # 绘制均值热图
    sns.heatmap(normalized_mean, ax=axes[4], cmap='jet',
                cbar=True, square=True,
                xticklabels=False, yticklabels=False)
    axes[4].set_title(titles[4], fontsize=14)

    # 隐藏第六个子图
    if len(axes) > 5:
        axes[5].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"热图已保存至: {save_path}")
    else:
        plt.show()


def fun():
    dataset=voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/label_1.txt')
    sample=dataset[1409]
    model=fire_Net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/sess/fire_net_guided_1.pth'))
    res=model(sample['img'].unsqueeze(0),sample['raw_img'].unsqueeze(0))
    trad_cams=res[4]
    visualize_stage_heatmaps(trad_cams)


import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# 假设这是您的数据集类（需从实际模块导入）
from voc12.datasetloader import MultispectralClassificationDatasetMSF  # 替换为实际导入路径


# 计算BAI指数并检查是否存在超过1的值
def calculate_bai_and_check(raw_img_tensor):
    """
    从raw_img计算BAI指数并检查是否存在超过1的值

    参数:
        raw_img_tensor: 原始图像张量，形状应为(C, H, W)
    """
    # 假设raw_img包含所需的波段（b4和b8）
    # 假设波段索引：b4=3, b8=7（根据实际数据调整）
    if raw_img_tensor.size(0) < 8:
        raise ValueError("raw_img的波段数不足，无法提取b4和b8")

    b4 = raw_img_tensor[3].numpy()  # 提取B4波段
    b8 = raw_img_tensor[7].numpy()  # 提取B8波段

    # 创建有效像素掩码：B4和B8都大于0
    valid_pixels = (b4 > 0) & (b8 > 0)

    # 对有效像素进行归一化处理
    b4_norm = np.zeros_like(b4, dtype=np.float32)
    b8_norm = np.zeros_like(b8, dtype=np.float32)
    b4_norm[valid_pixels] = (b4[valid_pixels] - 1000.0) / 10000.0
    b8_norm[valid_pixels] = (b8[valid_pixels] - 1000.0) / 10000.0

    # 计算BAI指数，仅对有效像素进行计算
    denominator = ((0.1 - b4_norm) ** 2) + ((0.06 - b8_norm) ** 2) + 1e-6
    bai = np.zeros_like(b4_norm)
    bai[valid_pixels] = 1.0 / denominator[valid_pixels]

    # 检查是否存在BAI超过1的值
    has_exceed = np.any(bai > 2000)
    max_bai = np.max(bai) if has_exceed else 0.0

    return has_exceed, max_bai

if __name__ == '__main__':
    str="""loc26_000001 1
loc26_000003 1
loc26_000005 1
loc26_000006 1
loc26_000007 1
loc26_000008 1
loc26_000009 1
loc26_000010 1
loc26_000011 1
loc26_000012 1
loc26_000014 1
loc26_000015 1
loc26_000017 1
loc26_000018 1
loc26_000020 1
loc26_000021 1
loc26_000022 1
loc26_000023 1
loc26_000024 1
loc26_000025 1
loc26_000028 1
loc26_000029 1
loc26_000030 1
loc26_000031 1
loc26_000032 1
loc26_000033 1
loc26_000034 1
loc26_000036 1
loc26_000037 1
loc26_000040 1
loc26_000044 1
loc26_000047 1
loc26_000048 1
loc26_000051 1
loc26_000054 1
loc26_000057 1
loc26_000061 1
loc26_000063 1
loc26_000064 1
loc26_000065 1
loc26_000067 1
loc26_000072 1
loc26_000074 1
loc27_000000 1
loc27_000001 1
loc27_000002 1
loc27_000003 1"""
    lines=str.strip().splitlines()
    with open('check_file_loc.txt','w')as f:
        for line in lines:
            first_col = line.split()[0]  # 提取第一项
            result = voc12.datasetloader.mapper_img_to_path_dic_based(first_col)  # 调用函数
            f.write(result + "\n")  # 写入文件

