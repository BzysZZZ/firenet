import random

import numpy as np
import torch
from torch.utils.data import Dataset
import os
from pathlib import Path

CAT_LIST = ['0', '1']
N_CAT = len(CAT_LIST)
CAT_NAME_TO_NUM = dict(zip(CAT_LIST, range(len(CAT_LIST))))
cls_labels_dict = np.load(r'E:\DWSLNet-main\voc12\cls_labels_mul.npy', allow_pickle=True).item()


def load_img_name_list(dataset_path):
    img_name_list = np.loadtxt(dataset_path, dtype=str, usecols=(0), unpack=False)
    return img_name_list


def load_image_label_list_from_txt(img_path: str = 'label.txt'):
    labels_dict = dict()
    label_item = []
    with open(img_path, 'r') as f:
        for line in f.readlines():
            line = line.strip().split()
            file_name = line[0]
            value = int(line[1])
            """
            if value == 0:
                label_item = [0, 1]
            elif value == 1:
                label_item = [1, 0]
            """
            # labels_dict[file_name] = label_item
            labels_dict[file_name] = np.array([value])
    print("映射完成")
    return labels_dict


def load_multi_label_from_txt(label_path: str):
    labels_dict = dict()
    with open(label_path, 'r') as f:
        for line in f.readlines():
            line = line.strip().split()
            file_name = line[0]
            labels_list = np.array([line[1], line[2], line[3], line[4]])
            labels_dict[file_name] = labels_list
    print("映射完成")
    return labels_dict


import numpy as np
import torch


class TorchvisionNormalize10Bands:
    def __init__(self, stats_path="E:/DWSLNet-main/dataset_stats.npz", mean=None, std=None, mode=10):
        """
        CHW格式多波段归一化器 (通道维度在前)

        Args:
            stats_path: 统计量文件路径 (.npz)
            mean: 直接指定均值 (10,)
            std: 直接指定标准差 (10,)
            mode: 使用前几个通道进行归一化（支持9或10）
        """
        self.mode = mode  # mode 控制通道数量
        if stats_path is not None:
            self._load_stats(stats_path)
        elif mean is not None and std is not None:
            self._validate_stats(mean, std)
            self.mean = np.asarray(mean, dtype=np.float32)
            self.std = np.asarray(std, dtype=np.float32)
        else:
            raise ValueError("必须提供 stats_path 或 mean/std 参数")

        # 裁剪为 mode 个通道
        self.mean = self.mean[:self.mode]
        self.std = self.std[:self.mode]

        # 防止除零
        self.std = np.clip(self.std, a_min=1e-7, a_max=None)

    def _load_stats(self, path):
        """从 .npz 文件加载统计量"""
        try:
            with np.load(path) as data:
                self.mean = data['mean'].astype(np.float32)
                self.std = data['std'].astype(np.float32)
        except FileNotFoundError:
            raise FileNotFoundError(f"统计量文件 {path} 未找到") from None
        except KeyError as e:
            raise ValueError(f"npz文件缺少必要字段: {str(e)}") from None

        self._validate_stats(self.mean, self.std)

    def _validate_stats(self, mean, std):
        """验证统计量形状和类型"""
        if mean.shape != (10,) or std.shape != (10,):
            raise ValueError(f"统计量形状应为(10,)，实际得到 mean: {mean.shape}, std: {std.shape}")
        if mean.dtype != np.float32 or std.dtype != np.float32:
            raise TypeError(f"统计量类型应为 float32，实际得到 mean: {mean.dtype}, std: {std.dtype}")

    def __call__(self, img):
        """
        执行 CHW 格式归一化
        输入形状：(C, H, W)，其中 C 可为 9 或 10（取决于 mode）
        返回归一化后的 torch.Tensor
        """
        img_arr = np.asarray(img, dtype=np.float32)

        assert img_arr.shape[0] == self.mode, f"输入应为 {self.mode} 通道 CHW 格式，实际为 {img_arr.shape}"

        res = (img_arr - self.mean[:, None, None]) / self.std[:, None, None]
        return torch.from_numpy(res)

    @property
    def stats_info(self):
        return f"CHW格式归一器 (mode={self.mode})\nMean: {self.mean.round(4)}\nStd:  {self.std.round(4)}"


def mapper_img_to_path_dic_based(img_name):
    mapper_dict = {}
    with open('E:/DWSLNet-main/voc12/mapper.txt') as f:
        for line in f.readlines():
            parts = line.strip().split(' ')
            mapper_dict[parts[0]] = parts[1]
    return mapper_dict.get(img_name, None)


def mapper_path_to_img_dict_based(path):
    # 创建正向字典（复用原逻辑）
    mapper_dict = {}
    with open('E:/DWSLNet-main/voc12/mapper.txt', 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            if len(parts) >= 2:  # 防止行格式错误
                img_name, img_path = parts[0], ' '.join(parts[1:])  # 处理路径含空格的情况
                mapper_dict[img_name] = img_path

    # 创建反向字典（路径 -> 图片名）
    reverse_mapper = {v: k for k, v in mapper_dict.items()}
    return reverse_mapper.get(path, None)


def load_image_label_list_from_npy_mul(img_name_list):
    return np.array([cls_labels_dict[img_name] for img_name in img_name_list])


def read_multispectral_image(image_path, root_dir: str = None):
    import rasterio
    if root_dir is not None:
        image_path = os.path.join(root_dir, image_path)
    with rasterio.open(image_path) as dataset:
        # 读取所有波段数据，返回形状为 (bands, height, width) 的 NumPy 数组
        img = dataset.read()
        # 转置数据，使得形状为 (height, width, bands)
        img = np.transpose(img, (1, 2, 0))

    return img


def convert_post_to_pre(post_path):
    # 替换根路径
    post_path = post_path.replace("\\", "/")  # 标准化路径分隔符
    post_path = post_path.replace("E:/mapper", "F:/dataset")

    # 替换 locXXpatch → locXX_pre
    for i in range(1, 30):  # loc2 到 loc24
        loc_patch = f"loc{i}patch"
        loc_pre = f"loc{i}_pre"
        if loc_patch in post_path:
            post_path = post_path.replace(loc_patch, loc_pre)
            break

    # 替换文件名前缀
    dirname, filename = os.path.split(post_path)
    if filename.startswith("patch_"):
        filename = filename.replace("patch_", "pre_", 1)
    pre_path = os.path.join(dirname, filename)

    return pre_path


class MultispectralDataset(Dataset):

    def __init__(self, img_name_list_path, root_dir, to_torch=True, normalizer=None, mode=10):
        self.img_name_list = load_img_name_list(img_name_list_path)
        self.root_dir = root_dir
        self.to_torch = to_torch
        self.normalizer = normalizer
        self.mode = mode
        # print(self.img_name_list)

    def __len__(self):
        return len(self.img_name_list)

    def __getitem__(self, idx):
        name = self.img_name_list[idx]
        name_str = mapper_img_to_path_dic_based(name)  # 单张图片名称

        img = np.asarray(read_multispectral_image(name_str, self.root_dir))  # img:[256,256,10]

        img = np.transpose(img, (2, 0, 1))  # HWC_to_CHW
        raw_img = img.copy()
        if self.mode == 9:
            img = img[:-1, :, :]
        img = torch.from_numpy(img).float()
        raw_img = torch.from_numpy(raw_img).float()

        return {'name': name_str, 'img': img, 'raw_img': raw_img}  # [256,256,10]


class MultispectralClassificationDataset(MultispectralDataset):
    def __init__(self, img_name_list_path, root_path, normalizer=None, mode=10):
        super().__init__(img_name_list_path, root_path, normalizer, mode)
        self.label_list = load_image_label_list_from_npy_mul(self.img_name_list)
        self.normalizer = normalizer
        # print(self.label_list)

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        out['label'] = torch.from_numpy(self.label_list[idx])
        return out  # [256,256,10]

    def __len__(self):
        return len(self.img_name_list)


def random_augment(imgs: list):
    op = random.choice(['none', 'flip_v', 'flip_h', 'rotate90', 'rotate270'])
    if op == 'flip_h':
        for item in imgs:
            item = torch.flip(item, dims=[2])
    elif op == 'flip_v':
        for item in imgs:
            item = torch.flip(item, dims=[1])
    elif op == 'rotate90':
        for item in imgs:
            item = torch.rot90(item, k=1, dims=[1, 2])
    elif op == 'rotate270':
        for item in imgs:
            item = torch.rot90(item, k=3, dims=[1, 2])
    return imgs


class MultispectralClassificationDatasetMSF(MultispectralClassificationDataset):
    def __init__(self, img_name_list_path, root_path='voc12', normalizer=TorchvisionNormalize10Bands(), mode=10):
        super().__init__(img_name_list_path, root_path, normalizer, mode)

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        name_str = sample['name']
        # print(type(ori_img))

        img_tensor = sample['img']
        raw_tensor = sample['raw_img']
        img_tensor = self.normalizer(img_tensor)  # CHW
        # print(type(img_tensor))

        return {
            'name': name_str,
            'img': img_tensor,
            'raw_img': raw_tensor,
            'label': sample['label'],
            'size': img_tensor.shape[1:]
        }


class MultiTemporalDataset(MultispectralClassificationDatasetMSF):
    def __init__(self, img_name_list_path, root_path='voc12', mode=10):
        super().__init__(img_name_list_path, root_path, TorchvisionNormalize10Bands(mode=mode), mode)
        self.mode = mode
        self.normalizer = TorchvisionNormalize10Bands(mode=self.mode)
        stats = np.load('E:/DWSLNet-main/multispectral_stats.npz')
        self.min_swir = torch.tensor(float(stats['min_swir']), dtype=torch.float32)
        self.max_swir = torch.tensor(float(stats['max_swir']), dtype=torch.float32)

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        name_str = sample['name']
        img = sample['img']
        raw_img = sample['raw_img']
        label = sample['label']
        size = sample['size']
        pre_path = convert_post_to_pre(name_str)
        pre_img = np.asarray(read_multispectral_image(pre_path, self.root_dir))  # img:[256,256,10]
        pre_img = np.transpose(pre_img, (2, 0, 1))  # HWC_to_CHW
        raw_pre = pre_img.copy()
        if self.mode == 9:
            pre_img = pre_img[:-1, :, :]
        pre_img = torch.from_numpy(pre_img).float()
        raw_pre = torch.from_numpy(raw_pre).float()
        pre_img = self.normalizer(pre_img)
        res = random_augment([img, raw_img, pre_img, raw_pre])
        img, raw_img, pre_img, raw_pre = res[0], res[1], res[2], res[3]
        swir = raw_img[-1, :, :]
        pre_swir = raw_pre[-1, :, :]
        raw_swir=swir.clone()
        swir = (swir - self.min_swir) / (self.max_swir - self.min_swir + 1e-6)
        pre_swir = (pre_swir - self.min_swir) / (self.max_swir - self.min_swir + 1e-6)
        return {
            'size': size,
            'img': img,
            'raw_img': raw_img,
            'name': name_str,
            'label': label,
            'pre_img': pre_img,
            'raw_pre': raw_pre,
            'swir': swir,
            'raw_swir':raw_swir,
            'pre_swir': pre_swir
        }


class MultiLabelClassificationDataset(MultispectralDataset):
    def __init__(self, img_name_list_path, root_path='voc12', mode=None, normalizer=TorchvisionNormalize10Bands(),
                 augment_prob=0.5):
        super().__init__(img_name_list_path, root_path, True, normalizer)
        self.normalizer = normalizer
        self.root_dir = root_path
        self.mode = mode
        self.augment_prob = augment_prob
        self.label_list = load_multi_label_from_txt(img_name_list_path)

    def __getitem__(self, item):
        out = super().__getitem__(item)
        name_str = out['name']
        img = out['img']
        raw_img = img
        if self.normalizer:
            img = self.normalizer(img)
        raw_name_str = mapper_path_to_img_dict_based(name_str)
        tl = self.label_list[raw_name_str][0]
        tr = self.label_list[raw_name_str][1]
        bl = self.label_list[raw_name_str][2]
        br = self.label_list[raw_name_str][3]

        if self.mode is None:
            if random.random() < self.augment_prob:
                img = torch.flip(img, dims=[2])
                tl, tr = tr, tl
                bl, br = br, bl
            if random.random() < self.augment_prob:
                img = torch.flip(img, dims=[1])
                tl, bl = bl, tl
                tr, br = br, tr
        elif self.mode in ['h', 'v']:
            # 固定增强模式
            if self.mode == 'h':
                img = torch.flip(img, dims=[2])
                tl, tr = tr, tl
                bl, br = br, bl
            elif self.mode == 'v':
                img = torch.flip(img, dims=[1])
                tl, bl = bl, tl
                tr, br = br, tr
        else:
            pass

        return {
            'name': name_str,
            'raw_name': raw_name_str,
            'img': img,
            'raw_img': raw_img,
            'tl': tl,
            'tr': tr,
            'bl': bl,
            'br': br
        }
