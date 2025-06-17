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
    from tqdm import tqdm

    # 初始化进度条（网页3、网页4、网页5）
    test_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF("voc12/test_mul.txt", root_path="voc12")
    dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    model = step.MWGM_Net.MWGM_Net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/sess/lb_weight.pth'))

    # 预加载标签字典（网页2）
    data_dict = {}
    with open('voc12/test_mul.txt', 'r') as file:
        for line in file:
            if line:
                line = line.strip().split(" ")
                key = line[0]
                value = line[1]
                data_dict[key] = value

    # 评估循环（网页3、网页4）
    total_samples = 4531
    progress_bar = tqdm(dataloader,
                        desc="Testing",
                        unit="img",
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    right_count = 0
    fire_total=0
    fault = 0
    for item in progress_bar:
        img = item['img']
        name = item['name'][0]
        label = item['label']

        # 模型推理
        with torch.no_grad():
            res = model(img)

        # 结果处理
        prob = torch.softmax(res, dim=1)
        result = torch.argmax(prob, dim=1).cpu().numpy().astype(int)
        result = str(result.item())
        name = voc12.datasetloader.mapper_path_to_img_dict_based(name)
        truth = data_dict.get(name)

        if truth=='1':
            fire_total+=1



        # 更新统计
        if truth == result:
            right_count += 1
        if truth == '1' and result == '0':
            fault += 1

        # 实时更新进度信息（网页3、网页4）
        current_acc = right_count / (progress_bar.n + 1e-7)  # 防止除零
        progress_bar.set_postfix({
            'Acc': f"{current_acc:.2%}",  # 实时准确率
            'Correct': right_count  # 正确样本数
        })

    print(
        f"\nFinal Accuracy: {right_count}/{total_samples} ({right_count / total_samples:.2%}) \n recognized acc: {fire_total-fault}/{fire_total}({(fire_total-fault)/fire_total:.2%})")
