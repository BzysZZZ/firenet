"""
生成CAM
"""
import cv2
import torch
from matplotlib import cm, pyplot as plt
from torch import multiprocessing, cuda
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.backends import cudnn

import numpy as np
import importlib
import os

import voc12.datasetloader
from misc import torchutils, imutils

cudnn.enabled = True


def work(model, dataset, args):

    # ==================读取txt文件构建列表================== #
    filelist_path="C:/Users/dell/Desktop/files.txt"
    with open(filelist_path,'r') as f:
        valid_names = [os.path.splitext(os.path.basename(line.strip().replace('*', '').strip()))[0]
                       for line in f.readlines() if line.strip()]
    # 创建热图保存目录
    heatmap_dir = os.path.join(args.output_dir, "cam_heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)
    os.makedirs(os.path.join(heatmap_dir, "cam1"), exist_ok=True)  # cam1热图目录
    os.makedirs(os.path.join(heatmap_dir, "cam2"), exist_ok=True)  # cam2热图目录
    os.makedirs(f"F:/val/DWSL",exist_ok=True)

    data_loader = DataLoader(dataset, shuffle=False, num_workers=8, pin_memory=True)

    with torch.no_grad():
        model.cuda()
        for iter, pack in enumerate(data_loader):
            img_name = pack['name']
            label = pack['label']
            size = pack['size']
            swir=pack['raw_swir']

            strided_size = imutils.get_strided_size(size, 4)
            strided_up_size = imutils.get_strided_up_size(size, 16)
            img = pack['img'].cuda()

            outputs = model(img)
            output1 = outputs[0]  # cam1
            output2 = outputs[1]  # cam2

            # 插值到不同尺寸
            stried_cam1 = F.interpolate(output1, strided_size, mode='bilinear', align_corners=False)
            stried_cam2 = F.interpolate(output2, strided_size, mode='bilinear', align_corners=False)
            highres_cam1 = F.interpolate(output1, strided_up_size, mode='bilinear', align_corners=False)
            highres_cam2 = F.interpolate(output2, strided_up_size, mode='bilinear', align_corners=False)

            # 归一化处理
            stried_cam1 /= F.adaptive_max_pool2d(stried_cam1, (1, 1)) + 1e-5
            stried_cam2 /= F.adaptive_max_pool2d(stried_cam2, (1, 1)) + 1e-5
            highres_cam1 /= F.adaptive_max_pool2d(highres_cam1, (1, 1)) + 1e-5
            highres_cam2 /= F.adaptive_max_pool2d(highres_cam2, (1, 1)) + 1e-5

            # 加权融合
            strided_cam_weight = stried_cam1 * args.weight + stried_cam2 * (1 - args.weight)
            highres_cam_weight = highres_cam1 * args.weight + highres_cam2 * (1 - args.weight)

            # 处理图像名称
            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name[0])
            pure_name=os.path.splitext(os.path.basename(img_name))[0]

            # ======================= 判断是否在txt列表中 ======================= #
            cam2_np = highres_cam2.squeeze().cpu().numpy()  # 获取 cam2
            cam2_np = (cam2_np - cam2_np.min()) / (cam2_np.max() - cam2_np.min() + 1e-6)  # 归一化到 [0,1]

            # 1. 处理 SWIR 图像
            swir = swir.squeeze().cpu().numpy()  # (H, W)
            swir = (swir - swir.min()) / (swir.max() - swir.min() + 1e-6)  # 归一化
            swir = (swir * 255).astype(np.uint8)  # 转换为 uint8 类型（0~255）

            # 2. 将 CAM2 热力图映射到颜色
            cam2_color = cv2.applyColorMap((cam2_np * 255).astype(np.uint8), cv2.COLORMAP_JET)  # 热力图

            # 3. 叠加 SWIR 图像和 CAM2 热力图
            swir_rgb = cv2.cvtColor(swir, cv2.COLOR_GRAY2BGR)  # 将 SWIR 转换为 3 通道
            overlay = cv2.addWeighted(swir_rgb, 0.55, cam2_color, 0.45, 0)  # 叠加图像

            # 4. 保存结果
            save_path = f"F:/val/visual/DWSL/{img_name}.png"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, overlay)

            print(f"Saved: {save_path}")


            # 保存npy文件
            # cam_dict = {
            #     'strided_cam': strided_cam_weight.cpu().detach().numpy(),
            #     'highres_cam': highres_cam_weight.cpu().detach().numpy(),
            #     'cam1': highres_cam1.squeeze().cpu().detach().numpy(),  # 保存原始cam1
            #     'cam2': highres_cam2.squeeze().cpu().detach().numpy()  # 保存原始cam2
            # }
            # save_path = f"F:/DWSLNet-main/result/cam/DWSL/{img_name}_arb.npz"
            # np.savez(save_path, **cam_dict)

            # 进度提示
            if iter % (len(dataset) // 20) == 0:
                print("%d " % ((5 * iter + 1) // (len(dataset) // 20)), end='')

    print(f"\n处理完成！热图已保存至: {heatmap_dir}")

def _work(process_id, model, dataset, args):
    databin = dataset[process_id]
    n_gpus = torch.cuda.device_count()
    data_loader = DataLoader(databin, shuffle=True, num_workers=args.num_workers // n_gpus, pin_memory=True)

    with torch.no_grad(), cuda.device(process_id):

        model.cuda()

        for iter, pack in enumerate(data_loader):

            img_name = pack['name']
            label = pack['label']
            size = pack['size']

            strided_size = imutils.get_strided_size(size, 4)
            strided_up_size = imutils.get_strided_up_size(size, 16)

            outputs = [model(img.cuda(non_blocking=True))
                       for img in pack['img']]
            outputs1 = [outputs[i][0] for i in range(1)]
            outputs2 = [outputs[i][1] for i in range(1)]

            strided_cam1 = torch.sum(torch.stack(
                [F.interpolate(torch.unsqueeze(o, 0), strided_size, mode='bilinear', align_corners=False)[0] for o
                 in outputs1]), 0)

            strided_cam2 = torch.sum(torch.stack(
                [F.interpolate(torch.unsqueeze(o, 0), strided_size, mode='bilinear', align_corners=False)[0] for o
                 in outputs2]), 0)

            highres_cam1 = [F.interpolate(torch.unsqueeze(o, 1), strided_up_size,
                                          mode='bilinear', align_corners=False) for o in outputs1]
            highres_cam1 = torch.sum(torch.stack(highres_cam1, 0), 0)[:, 0, :size[0], :size[1]]

            highres_cam2 = [F.interpolate(torch.unsqueeze(o, 1), strided_up_size,
                                          mode='bilinear', align_corners=False) for o in outputs2]
            highres_cam2 = torch.sum(torch.stack(highres_cam2, 0), 0)[:, 0, :size[0], :size[1]]

            valid_cat = torch.nonzero(label)[:, 0]

            strided_cam1 = strided_cam1[valid_cat]
            strided_cam1 /= F.adaptive_max_pool2d(strided_cam1, (1, 1)) + 1e-5

            strided_cam2 = strided_cam2[valid_cat]
            strided_cam2 /= F.adaptive_max_pool2d(strided_cam2, (1, 1)) + 1e-5

            highres_cam1 = highres_cam1[valid_cat]
            highres_cam1 /= F.adaptive_max_pool2d(highres_cam1, (1, 1)) + 1e-5

            highres_cam2 = highres_cam2[valid_cat]
            highres_cam2 /= F.adaptive_max_pool2d(highres_cam2, (1, 1)) + 1e-5

            strided_cam_weight = strided_cam1 * args.weight + strided_cam2 * (1 - args.weight)
            highres_cam_weight = highres_cam1 * args.weight + highres_cam2 * (1 - args.weight)

            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name)

            def save_cam_data(path, valid_cat, strided_cam, highres_cam):
                """保存CAM数据的正确格式"""
                # 去除多余维度
                strided_cam = strided_cam.squeeze(0).cpu().numpy()  # [1,136,136] → [136,136]
                high_res = highres_cam.squeeze(0).cpu().numpy()  # [1,544,544] → [544,544]

                # 转换为结构化数组
                cam_data = np.array((valid_cat, strided_cam, high_res),
                                    dtype=[('keys', 'i4'), ('cam', 'f4', strided_cam.shape),
                                           ('high_res', 'f4', high_res.shape)])

                np.save(path, cam_data)

            save_cam_data(os.path.join(args.cam_out_dir, img_name + '.npy'), valid_cat, strided_cam_weight,
                          highres_cam_weight)

            if process_id == n_gpus - 1 and iter % (len(databin) // 20) == 0:
                print("%d " % ((5 * iter + 1) // (len(databin) // 20)), end='')


def run(args):
    model = getattr(importlib.import_module(args.arb_network), 'CAM')()
    model.load_state_dict(torch.load('dict/arb.pth'), strict=True)
    model.eval()

    n_gpus = torch.cuda.device_count()

    # dataset = voc12.dataloader.VOC12ClassificationDatasetMSF(args.train_list,
    #                                                         voc12_root=args.voc12_root, scales=args.cam_scales)
    dataset = voc12.datasetloader.MultiTemporalDataset('C:/Users/dell/Desktop/files2.txt', args.voc12_root)
    # dataset = torchutils.split_dataset(dataset, n_gpus)

    print('[ ', end='')
    work(model, dataset, args)
    print(']')

    torch.cuda.empty_cache()
