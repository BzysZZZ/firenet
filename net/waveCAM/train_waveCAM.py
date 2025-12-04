import cv2
import time
import torch
import numpy as np
import os.path as osp
from torch.backends import cudnn


cudnn.enabled = True
from torch.utils.data import DataLoader
import torch.nn.functional as F
from chainercv.datasets import VOCSemanticSegmentationDataset
from chainercv.evaluations import calc_semantic_segmentation_confusion
import matplotlib.pyplot as plt
import voc12.datasetloader


import importlib

import voc12.dataloader
import net.waveCAM.resnet50_cam
from misc import pyutils, torchutils, imutils
from torch import autograd
import os


def validate(model, data_loader):
    print('validating ... ', flush=True, end='')

    val_loss_meter = pyutils.AverageMeter('loss1')

    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img']
            label = pack['label'].cuda(non_blocking=True)
            x, _, _, _ = model(img)
            loss1 = F.multilabel_soft_margin_loss(x, label)
            val_loss_meter.add({'loss1': loss1.item()})

    model.train()
    val_loss = val_loss_meter.pop('loss1')
    print('loss: %.4f' % val_loss)

    return val_loss



def run():
    batch_size = 16
    epoches = 200
    lr = 0.001

    print('train_wavecam')
    model = net.waveCAM.resnet50_cam.Net_CAM_Feature()
    param_groups = model.trainable_parameters()
    model.load_state_dict(torch.load("E:/DWSLNet-main/dict/waveCAM/resnet50.pth"), strict=False)
    model = torch.nn.DataParallel(model).cuda()

    wavecam_predictor = net.waveCAM.resnet50_cam.Class_Predictor_wavecam(2, 2048)
    wavecam_predictor = torch.nn.DataParallel(wavecam_predictor).cuda()
    wavecam_predictor.train()

    train_dataset = voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/train_mul_re.txt", mode=10)
    train_data_loader = DataLoader(train_dataset, batch_size=batch_size,
                                   shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    val_dataset = voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/val_mul_re.txt", mode=10)
    val_data_loader = DataLoader(val_dataset, batch_size=batch_size,
                                 shuffle=False, num_workers=8, pin_memory=True, drop_last=True)

    max_step = (len(train_dataset) // batch_size) * epoches

    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': 0.1 * lr, 'weight_decay': 1e-5},
        {'params': param_groups[1], 'lr': 0.1 * lr, 'weight_decay': 1e-5},
        {'params': wavecam_predictor.parameters(), 'lr': lr, 'weight_decay': 1e-5},
    ], lr=lr, weight_decay=1e-5, max_step=max_step)

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    global_step = 0

    # ---------------------------------------------
    # 🔥 新增：损失记录
    # ---------------------------------------------
    train_loss_list = []
    val_loss_list = []
    # ---------------------------------------------

    for ep in range(epoches):

        print('Epoch %d/%d' % (ep + 1, epoches))
        model.train()

        epoch_train_loss = 0
        cnt = 0

        for step, pack in enumerate(train_data_loader):

            img = pack['img'].cuda()
            label = pack['label'].cuda()

            # 自动判断并 one-hot
            if label.dim() == 1:
                label = F.one_hot(label.long(), num_classes=2).float()
            elif label.size(1) == 1:
                label = F.one_hot(label[:, 0].long(), num_classes=2).float()

            x, cam, cams, features = model(img)
            loss_cls = F.multilabel_soft_margin_loss(x, label)
            loss_ce, acc = wavecam_predictor(cam, label, features)

            loss = loss_cls + 1.0 * loss_ce

            epoch_train_loss += loss.item()
            cnt += 1

            avg_meter.add({'loss_cls': loss_cls.item()})
            avg_meter.add({'loss_ce': loss_ce.item()})
            avg_meter.add({'acc': acc.item()})

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            global_step += 1

            if (global_step - 1) % 100 == 0:
                timer.update_progress(global_step / max_step)

                print('step:%5d/%5d' % (global_step - 1, max_step),
                      'loss_cls:%.4f' % (avg_meter.pop('loss_cls')),
                      'loss_ce:%.4f' % (avg_meter.pop('loss_ce')),
                      'acc:%.4f' % (avg_meter.pop('acc')),
                      'imps:%.1f' % ((step + 1) * batch_size / timer.get_stage_elapsed()),
                      'lr: %.4f' % (optimizer.param_groups[2]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)

        # 本 epoch 训练损失
        avg_train_loss = epoch_train_loss / cnt
        train_loss_list.append(avg_train_loss)
        print("Train Loss:", avg_train_loss)

        # 验证 loss
        val_loss = validate(model, val_data_loader)
        val_loss_list.append(val_loss)

        timer.reset_stage()

        # 保存权重
        torch.save(model.module.state_dict(),
                   osp.join("F:/dict/resnet50", f'res50_wavecam_{ep + 1}.pth'))
        torch.save(wavecam_predictor.module.state_dict(),
                   osp.join("F:/dict/waveCAM", f'wavecam_predictor_{ep + 1}.pth'))

    torch.cuda.empty_cache()

    # -------------------------------------------------------
    # 🔥 最后：画训练/验证曲线
    # -------------------------------------------------------
    plt.figure(figsize=(8, 6))
    plt.plot(train_loss_list, label="Train Loss")
    plt.plot(val_loss_list, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"E:/DWSLNet-main/dict/waveCAM/wave_loss.png", dpi=300)
    plt.close()
    print("Loss curve saved to loss_curve.png")

if __name__ == '__main__':
    from net.waveCAM.resnet50 import train_basenet
    run()