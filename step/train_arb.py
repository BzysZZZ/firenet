"""
arb分支，关于融合注意力机制
"""
import numpy as np

import voc12.datasetloader
import os
import cv2
from apex import amp
import torch
from torch.backends import cudnn

cudnn.enabled = True
from torch.utils.data import DataLoader
import torch.nn.functional as F
import importlib
import matplotlib.pyplot as plt

import voc12.dataloader
from misc import pyutils, torchutils
import torch.nn as nn

train_losses = {'loss1': [], 'losscls2': [], 'losscps': []}
val_losses = {'loss': [], 'loss1': [], 'loss2': [], 'loss3': []}


def validate(model, data_loader):
    print('validating ... ', flush=True)

    val_loss_meter = pyutils.AverageMeter('loss', 'loss1', 'loss2', 'loss3')

    model.eval()

    with torch.no_grad():
        for pack in data_loader:
            img = pack['img']
            img = img.cuda()

            label = pack['label'].cuda(non_blocking=True)

            logits1, cam1, logits2, cam2 = model(img)
            logits1=logits1.squeeze()
            logits2=logits2.squeeze()
            label=label.float().squeeze()

            losscls1 = nn.BCEWithLogitsLoss()(logits1, label)
            losscls2 = nn.BCEWithLogitsLoss()(logits2, label)

            # print(cam1.shape)
            # loss_cps = torch.mean(torch.abs(cam1[1:,:,:]-cam2[1:,:,:]))
            loss_cps = torch.mean(torch.abs(cam1 - cam2))

            loss1 = losscls2 + 0.1 * loss_cps

            """
            L_arb = L_class + λL_guidance  (主要)   loss
            L_guidance = || M_lb - M_arb ||        loss_cps
            L_class多标签软际损失             两个分支  loss1 loss2
            """

            val_loss_meter.add({'loss': loss1.item()})  # 主要验证损失，loss2和loss3的加权
            val_loss_meter.add({'loss1': losscls1.item()})  # logits1和真实标签的差距
            val_loss_meter.add({'loss2': losscls2.item()})  # logits2和真实标签的差距
            val_loss_meter.add({'loss3': loss_cps.item()})  # 两个cam之间的差距

    model.train()

    # 记录验证损失
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    val_losses['loss1'].append(val_loss_meter.pop('loss1'))
    val_losses['loss2'].append(val_loss_meter.pop('loss2'))
    val_losses['loss3'].append(val_loss_meter.pop('loss3'))

    print('loss: %.4f' % val_losses['loss'][-1])
    print('loss1: %.4f' % val_losses['loss1'][-1])
    print('loss2: %.4f' % val_losses['loss2'][-1])
    print('loss3: %.4f' % val_losses['loss3'][-1])
    return


def run(args):
    global loss, losscls2, loss_cps
    model = getattr(importlib.import_module(args.arb_network), 'Net')()

    def load_pretrained_with_branch_mapping(model, pretrained_path):
        # 加载预训练权重
        pretrained_dict = torch.load(pretrained_path)

        # 获取模型当前参数
        model_dict = model.state_dict()

        # 定义branch1到branch2的参数映射
        param_mapping = {
            # stage1 -> stage2_1
            'stage1.': 'stage2_1.',
            # stage2 -> stage2_2
            'stage2.': 'stage2_2.',
            # stage3 -> stage2_3
            'stage3.': 'stage2_3.',
            # stage4 -> stage2_4
            'stage4.': 'stage2_4.',
        }

        # 遍历预训练权重，将branch1的参数映射到branch2
        for name, param in pretrained_dict.items():
            # 只处理branch1的参数
            if any(src_prefix in name for src_prefix in param_mapping.keys()):
                # 查找对应的branch2参数名
                for src_prefix, dst_prefix in param_mapping.items():
                    if name.startswith(src_prefix):
                        new_name = name.replace(src_prefix, dst_prefix)
                        # 确保目标参数存在于模型中
                        if new_name in model_dict:
                            model_dict[new_name] = param
                            print(f"参数映射: {name} -> {new_name}")
                        break

        # 加载映射后的参数
        model.load_state_dict(model_dict)
        return model

    # 使用示例
    model = load_pretrained_with_branch_mapping(model, 'dict/lb_branch.pth')


    # train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF(args.train_list,
    #                                                                          root_path=args.voc12_root)

    train_dataset=voc12.datasetloader.MultiTemporalDataset('E:/DWSLNet-main/voc12/train_mul_re.txt',mode=10)
    # train_dataset = voc12.dataloader.VOC12ClassificationDataset(args.train_list, voc12_root=args.voc12_root,
    #                                                            resize_long=(320, 640), hor_flip=True,
    #                                                            crop_size=512, crop_method="random")
    train_data_loader = DataLoader(train_dataset, batch_size=args.arb_batch_size,
                                   shuffle=True, num_workers=args.num_workers, pin_memory=False, drop_last=True)
    max_step = (len(train_dataset) // args.arb_batch_size) * args.arb_num_epoches

    # val_dataset = voc12.dataloader.VOC12ClassificationDataset(args.val_list, voc12_root=args.voc12_root,
    #                                                          crop_size=512)
    # val_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF(args.val_list, root_path=args.voc12_root)
    val_dataset=voc12.datasetloader.MultiTemporalDataset('E:/DWSLNet-main/voc12/val_mul_re.txt',mode=10)
    val_data_loader = DataLoader(val_dataset, batch_size=args.arb_batch_size,
                                 shuffle=False, num_workers=args.num_workers, pin_memory=False, drop_last=True)

    param_groups = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': args.arb_learning_rate, 'weight_decay': args.cam_weight_decay},
        {'params': param_groups[1], 'lr': 10 * args.arb_learning_rate, 'weight_decay': args.cam_weight_decay},
    ], lr=args.arb_learning_rate, weight_decay=args.cam_weight_decay, max_step=max_step)

    model.to("cuda")
    model, optimizer = amp.initialize(model, optimizer, opt_level="O2")

    model = torch.nn.DataParallel(model).cuda()
    model.train()

    avg_meter = pyutils.AverageMeter()

    timer = pyutils.Timer()

    for ep in range(args.arb_num_epoches):

        print('Epoch %d/%d' % (ep + 1, args.arb_num_epoches))

        for step, pack in enumerate(train_data_loader):

            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            model.zero_grad()
            logits1, cam1, logits2, cam2 = model(img)

            optimizer.zero_grad()
            logits1=logits1.squeeze()
            logits2=logits2.squeeze()
            label=label.float().squeeze()

            losscls2 = nn.BCEWithLogitsLoss()(logits2, label)

            loss_cps = torch.mean(torch.abs(cam1 - cam2))

            loss = losscls2 + 0.1 * loss_cps

            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            avg_meter.add({'loss1': loss.item()})

            optimizer.step()
            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)

                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss1')),
                      'imps:%.1f' % ((step + 1) * args.arb_batch_size / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)

        else:
            # 记录训练损失
            train_losses['loss1'].append(loss.item())
            train_losses['losscls2'].append(losscls2.item())
            train_losses['losscps'].append(loss_cps.item())

            validate(model, val_data_loader)
            timer.reset_stage()

    torch.save(model.module.state_dict(), args.arb_weights_name + '.pth')
    torch.cuda.empty_cache()
    # 绘制损失曲线
    plt.figure()
    plt.plot(train_losses['loss1'], label='Train Loss1')
    plt.plot(train_losses['losscls2'], label='Train Losscls2')
    plt.plot(train_losses['losscps'], label='Train LossCPS')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.plot(val_losses['loss1'], label='Val Loss1')
    plt.plot(val_losses['loss2'], label='Val Loss2')
    plt.plot(val_losses['loss3'], label='Val Loss3')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('loss_arb_0001_150.png')
    plt.close()
