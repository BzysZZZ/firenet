import torch
from torch import multiprocessing, cuda
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.backends import cudnn

import numpy as np
import importlib
import os

import voc12.dataloader
from misc import torchutils, imutils

# 开启cuDNN的GPU加速
cudnn.enabled = True
torch.cuda.device_count()
import voc12.datasetloader


def _work(process_id, model, dataset, args):
    """定义工作函数，处理数据并计算CAM"""
    # 获取分配给当前进程的数据子集
    databin = dataset[process_id]
    n_gpus = torch.cuda.device_count()
    # 加载数据子集
    data_loader = DataLoader(databin, shuffle=False, num_workers=args.num_workers // n_gpus, pin_memory=False)

    with torch.no_grad(), cuda.device(process_id):

        model.cuda()

        for iter, pack in enumerate(data_loader):

            # img_name = pack['name'][0]
            img_name = pack['name'][0]
            # label = pack['label'][0]
            label = pack['label']
            size = pack['size']

            # print("the size is :",size)

            # 计算图像尺寸，以适应步幅为4和16的要求
            strided_size = imutils.get_strided_size(size, 4)
            strided_up_size = imutils.get_strided_up_size(size, 16)

            # 得到CAM
            # outputs = [model(img[0].cuda(non_blocking=True))
            #           for img in pack['img']]
            for img in pack['img']:
                pass

            outputs = [model(img[0].cuda(non_blocking=True)) for img in pack['img']]

            # print("the length is:",outputs.__len__())
            # print("the outputs size is:",outputs[1].shape)  #   [n,2,9,16]

            # 对低分辨率CAM进行插值处理
            # strided_cam = torch.sum(torch.stack(
            #    [F.interpolate(torch.unsqueeze(o, 0), strided_size, mode='bilinear', align_corners=False)[0] for o
            #     in outputs]), 0)

            strided_cam = [F.interpolate(torch.unsqueeze(o, 0), strided_size, mode='bilinear', align_corners=False) for
                           o in outputs]
            strided_cam = torch.sum(torch.stack(strided_cam, 0), 0)[:, 0, :size[0], :size[1]]
            # print(strided_cam.shape)

            # 对高分辨率CAM进行插值处理
            # highres_cam = [F.interpolate(torch.unsqueeze(o, 1), strided_up_size,
            #                             mode='bilinear', align_corners=False) for o in outputs]

            highres_cam = [F.interpolate(torch.unsqueeze(o, 1), strided_up_size, mode='bilinear', align_corners=False)
                           for o in outputs]
            highres_cam = torch.sum(torch.stack(highres_cam, 0), 0)[:, 0, :size[0], :size[1]]
            # print(highres_cam.shape)

            # 提取有效的类别标签索引
            valid_cat = torch.nonzero(label)[:, 0]

            # CAM归一化
            strided_cam = strided_cam[valid_cat]
            # print("strided_cam.shape:",strided_cam.shape)

            strided_cam /= F.adaptive_max_pool2d(strided_cam, (1, 1)) + 1e-5

            highres_cam = highres_cam[valid_cat]

            highres_cam /= F.adaptive_max_pool2d(highres_cam, (1, 1)) + 1e-5
            # print("highres_cam.shape:",highres_cam.shape)

            # save cams

            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name)
            """
            np.save(os.path.join(args.cam_out_dir, img_name + '.npy'),
                    {"keys": valid_cat, "cam": strided_cam.cpu(), "high_res": highres_cam.cpu().numpy()})
            print("save at dir:",args.cam_out_dir,img_name,'.npy')
            """

            def save_cam_data(path, valid_cat, strided_cam, high_res):
                """保存CAM数据的正确格式"""
                # 去除多余维度
                strided_cam = strided_cam.squeeze(0).cpu().numpy()  # [1,136,136] → [136,136]
                high_res = high_res.squeeze(0).cpu().numpy()  # [1,544,544] → [544,544]

                # 转换为结构化数组
                cam_data = np.array((valid_cat, strided_cam, high_res),
                                    dtype=[('keys', 'i4'), ('cam', 'f4', strided_cam.shape),
                                           ('high_res', 'f4', high_res.shape)])

                np.save(path, cam_data)

            save_cam_data(os.path.join(args.cam_out_dir, img_name + '.npy'), valid_cat, strided_cam, highres_cam)

            # 处理进度
            if process_id == n_gpus - 1 and iter % (len(databin) // 20) == 0:
                print("%d " % ((5 * iter + 1) // (len(databin) // 20)), end='')


def run(args):
    model = getattr(importlib.import_module(args.lb_network), 'CAM')()

    model.load_state_dict(torch.load(args.lb_weights_name + '.pth'), strict=True)
    model.eval()

    n_gpus = torch.cuda.device_count()

    # dataset = voc12.dataloader.VOC12ClassificationDatasetMSF(args.train_list,
    #                                              voc12_root=args.voc12_root, scales=args.cam_scales)
    # 分割数据集
    dataset = voc12.datasetloader.MultiSpectralClassificationDatasetMSF(args.train_list, args.voc12_root, scales=(1.0,))
    dataset = torchutils.split_dataset(dataset, n_gpus)

    print('[ ', end='')
    multiprocessing.spawn(_work, nprocs=n_gpus, args=(model, dataset, args), join=True)
    print(']')

    # 清理CUDA缓存
    torch.cuda.empty_cache()
