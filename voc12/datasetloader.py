import random

import numpy as np
import torch
from torch.utils.data import Dataset
import os

CAT_LIST = ['0', '1']
N_CAT = len(CAT_LIST)
CAT_NAME_TO_NUM = dict(zip(CAT_LIST, range(len(CAT_LIST))))
cls_labels_dict = np.load(r'E:\DWSLNet-main\voc12\cls_labels_mul.npy', allow_pickle=True).item()


def load_img_name_list(dataset_path):
    img_name_list = np.loadtxt(dataset_path, dtype=str, usecols=(0), unpack=False)
    return img_name_list


def decode_int_filename(int_filename):
    pass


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


class NoneNormalizer():
    def __init__(self):
        pass

    def __call__(self, img):
        return img


class TorchvisionNormalize10Bands:
    def __init__(self, stats_path="E:/DWSLNet-main/dataset_stats.npz", mean=None, std=None):
        """
        CHW格式10波段归一化器 (通道维度在前)

        Args:
            stats_path: 统计量文件路径 (.npz)
            mean: 直接指定均值 (10,)
            std: 直接指定标准差 (10,)
        """
        # 优先级：stats_path > 直接指定参数
        if stats_path is not None:
            self._load_stats(stats_path)
        elif mean is not None and std is not None:
            self._validate_stats(mean, std)
            self.mean = np.asarray(mean, dtype=np.float32)
            self.std = np.asarray(std, dtype=np.float32)
        else:
            raise ValueError("必须提供stats_path或mean/std参数")

        # 预处理标准差 (添加微小值防止除零)
        self.std = np.clip(self.std, a_min=1e-7, a_max=None)

    def _load_stats(self, path):
        """从npz文件加载统计量"""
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
            raise TypeError(f"统计量类型应为float32，实际得到 mean: {mean.dtype}, std: {std.dtype}")

    def __call__(self, img):
        """
        执行CHW格式归一化
        输入形状：(10, H, W)
        输出形状：(10, H, W) float32
        """
        img_arr = np.asarray(img, dtype=np.float32)
        assert img_arr.shape[0] == 10, f"输入应为CHW格式，实际形状 {img_arr.shape}"

        # 利用广播机制自动对齐维度
        res = (img_arr - self.mean[:, None, None]) / self.std[:, None, None]
        return torch.from_numpy(res)

    @property
    def stats_info(self):
        """返回统计量摘要信息"""
        return f"CHW格式归一器统计量:\nMean: {self.mean.round(4)}\nStd:  {self.std.round(4)}"


def mapper_img_to_path_dic_based(img_name):
    mapper_dict = {}
    with open('E:/mapper/mapper.txt') as f:
        for line in f.readlines():
            parts = line.strip().split(' ')
            mapper_dict[parts[0]] = parts[1]
    return mapper_dict.get(img_name, None)


def mapper_path_to_img_dict_based(path):
    # 创建正向字典（复用原逻辑）
    mapper_dict = {}
    with open('E:/mapper/mapper.txt', 'r') as f:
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


def read_multispectral_image(image_path, root_dir: str):
    import rasterio

    image_path = os.path.join(root_dir, image_path)
    with rasterio.open(image_path) as dataset:
        # 读取所有波段数据，返回形状为 (bands, height, width) 的 NumPy 数组
        img = dataset.read()
        # 转置数据，使得形状为 (height, width, bands)
        img = np.transpose(img, (1, 2, 0))

    return img


class MultispectralDataset(Dataset):

    def __init__(self, img_name_list_path, root_dir, to_torch=True, normalizer=None):
        self.img_name_list = load_img_name_list(img_name_list_path)
        self.root_dir = root_dir
        self.to_torch = to_torch
        self.normalizer = normalizer
        # print(self.img_name_list)

    def __len__(self):
        return len(self.img_name_list)

    def __getitem__(self, idx):
        name = self.img_name_list[idx]
        name_str = mapper_img_to_path_dic_based(name)  # 单张图片名称

        img = np.asarray(read_multispectral_image(name_str, self.root_dir))  # img:[256,256,10]

        img = np.transpose(img, (2, 0, 1))  # HWC_to_CHW
        img = torch.from_numpy(img).float()

        # if self.normalizer==TorchvisionNormalize10Bands:
        #    img = self.normalizer(img)

        return {'name': name_str, 'img': img}  # [256,256,10]


class MultispectralClassificationDataset(MultispectralDataset):
    def __init__(self, img_name_list_path, root_path, normalizer=None):
        super().__init__(img_name_list_path, root_path, normalizer)
        self.label_list = load_image_label_list_from_npy_mul(self.img_name_list)
        self.normalizer = normalizer
        # print(self.label_list)

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        out['label'] = torch.from_numpy(self.label_list[idx])
        return out  # [256,256,10]

    def __len__(self):
        return len(self.img_name_list)


class MultispectralClassificationDatasetMSF(MultispectralClassificationDataset):
    def __init__(self, img_name_list_path, root_path='voc12', normalizer=TorchvisionNormalize10Bands()):
        super().__init__(img_name_list_path, root_path, normalizer)

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        name_str = sample['name']
        ori_img = sample['img'].squeeze(0)  # CHW
        # print(type(ori_img))

        ms_img_list = []
        img_tensor = ori_img.clone()  # CHW
        raw_tensor = img_tensor.clone()
        # print(type(img_tensor))

        # 转换为Tensor
        # 检查输入输出范围一致性
        # print(name_str,':',scaled_img.shape)
        # img_tensor = torch.from_numpy(scaled_img.transpose((2, 0, 1))).float()  # HWC->CHW

        # 归一化处理
        img_tensor = self.normalizer(img_tensor)  # CHW
        # print(type(img_tensor))

        return {
            'name': name_str,
            'img': img_tensor,
            'raw_img': raw_tensor,
            'label': sample['label'],
            'size': ori_img.shape[1:]
        }


class MultiLabelClassificationDataset(MultispectralDataset):
    def __init__(self, img_name_list_path, root_path, mode=None, normalizer=TorchvisionNormalize10Bands(),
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
            'tl': tl,
            'tr': tr,
            'bl': bl,
            'br': br
        }
