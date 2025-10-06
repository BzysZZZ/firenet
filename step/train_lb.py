"""
lb分支
"""

import cv2
from apex import amp  # apex库进行混合精度训练
import torch
from torch.backends import cudnn  # cuDNN后端加速深度学习计算

cudnn.enabled = True  # 启用cuDNN加速计算
from torch.utils.data import DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt

import importlib
import torch.nn as nn

import voc12.datasetloader
import voc12.dataloader
from misc import pyutils, torchutils
from torch import autograd
import os


def compute_confusion_matrix_new(preds, labels):
    """
    输入:
        preds: 预测值列表，形状为 [batch_size, 4]（0或1）
        labels: 真实值列表，形状为 [batch_size, 4]（0或1）
    输出:
        confusion_matrix: [[TN, FP], [FN, TP]]
    """
    # 将输入转换为NumPy数组
    pred_class = preds.flatten()
    true_class = labels.flatten()

    # 使用NumPy的布尔数组操作
    tn = ((pred_class == 0) & (true_class == 0)).sum().item()
    fp = ((pred_class == 1) & (true_class == 0)).sum().item()
    fn = ((pred_class == 0) & (true_class == 1)).sum().item()
    tp = ((pred_class == 1) & (true_class == 1)).sum().item()

    return [[tn, fp], [fn, tp]]


def validate(model, data_loader):
    """验证模型在数据集上的性能"""
    print('validating ... ', flush=True, end='')

    # 初始化记录验证损失的计量器
    val_loss_meter = pyutils.AverageMeter('loss1', 'loss2')

    # 设定为评估模式，不计算梯度
    model.eval()

    with torch.no_grad():  # 关闭梯度计算，提高推理速度
        for pack in data_loader:
            img = pack['img'].cuda()  # 输入图像

            label = pack['label'].cuda(non_blocking=True)  # 获取标签并移动到GPU上

            x = model(img)

            loss_fn = nn.BCEWithLogitsLoss(reduction='mean')

            loss1 = loss_fn(x.squeeze(), label.float().squeeze())  # 计算该批次的损失

            val_loss_meter.add({'loss1': loss1.item()})  # 更新损失值

    model.train()  # 恢复成训练模式

    val_loss = val_loss_meter.pop('loss1')  # 获取平均验证损失
    print('loss: %.4f' % val_loss)

    return val_loss


def run(args):
    """主训练过程"""

    model = getattr(importlib.import_module(args.lb_network), 'Net')()

    # 训练数据集
    """
    train_dataset = voc12.dataloader.VOC12ClassificationDataset(args.train_list, voc12_root=args.voc12_root,
                                                                resize_long=(320, 640), hor_flip=True,
                                                                crop_size=512, crop_method="random", cutout=128)
    """
    # train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF(args.train_list, root_path=args.voc12_root)
    train_dataset=voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/train_mul_re.txt",mode=10)

    train_data_loader = DataLoader(train_dataset, batch_size=args.lb_batch_size,
                                   shuffle=True, pin_memory=False, num_workers=args.num_workers, drop_last=True)
    # 最大训练步数
    max_step = (len(train_dataset) // args.lb_batch_size) * args.lb_num_epoches
    # 验证数据集
    # val_dataset = voc12.dataloader.VOC12ClassificationDataset(args.val_list, voc12_root=args.voc12_root,
    #                                                           crop_size=512)
    # val_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF(args.val_list, root_path=args.voc12_root)
    val_dataset=voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/val_mul_re.txt",mode=10)


    val_data_loader = DataLoader(val_dataset, batch_size=args.lb_batch_size,
                                 shuffle=False, pin_memory=False, num_workers=args.num_workers, drop_last=True)
    # 获取模型的可训练参数，并配置不同的学习率组
    param_groups = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': args.lb_learning_rate, 'weight_decay': args.cam_weight_decay},
        {'params': param_groups[1], 'lr': 10 * args.lb_learning_rate, 'weight_decay': args.cam_weight_decay},
    ], lr=args.lb_learning_rate, weight_decay=args.cam_weight_decay, max_step=max_step)

    avg_meter = pyutils.AverageMeter()  # 记录训练过程中的平均损失
    timer = pyutils.Timer()  # 记录和打印训练时间
    model.to("cuda")  # 将模型移动到GPU上

    # 使用Apex进行混合精度训练的初始化
    model, optimizer = amp.initialize(model, optimizer, opt_level="O2")
    model = torch.nn.DataParallel(model).cuda()  # 使用DataParallel在多个GPU上并行训练
    model.train()  # 设定为训练模式

    train_losses = []  # 训练损失
    val_losses = []  # 验证损失

    for ep in range(args.lb_num_epoches):

        print('Epoch %d/%d' % (ep + 1, args.lb_num_epoches))
        epoch_train_losses = []  # 当前epoch的训练损失

        for step, pack in enumerate(train_data_loader):  # 迭代每个批次

            img = pack['img'].cuda()

            label = pack['label'].cuda(non_blocking=True)
            model.zero_grad()  # 清空模型的梯度

            x = model(img)
            # print(x)

            optimizer.zero_grad()  # 清空优化器的梯度

            loss_fn = nn.BCEWithLogitsLoss(reduction='mean')

            loss = loss_fn(x.squeeze(), label.float().squeeze())  # 计算该批次的损失

            # 使用Apex进行混合精度训练的反向传播
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            avg_meter.add({'loss1': loss.item()})  # 更新损失计量器
            epoch_train_losses.append(loss.item())  # 记录当前批次的损失

            optimizer.step()  # 更新模型参数
            if (optimizer.global_step - 1) % 50 == 0:  # 每训练50步打印一次训练状态
                timer.update_progress(optimizer.global_step / max_step)  # 更新训练进度

                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss1')),
                      'imps:%.1f' % ((step + 1) * args.lb_batch_size / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)

        else:
            # 计算当前epoch的平均训练损失并保存
            avg_epoch_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)
            train_losses.append(avg_epoch_train_loss)
            # 进行验证并保存验证损失
            val_loss = validate(model, val_data_loader)
            val_losses.append(val_loss)
            # 重置计时器阶段
            timer.reset_stage()

    # 保存训练完成后模型权重
    torch.save(model.module.state_dict(), 'dict/lb_branch' + '.pth')
    # 清空GPU缓存
    torch.cuda.empty_cache()

    epochs = range(1, args.lb_num_epoches + 1)
    plt.figure()
    plt.plot(epochs, train_losses, 'bo-', label='Training loss')
    plt.plot(epochs, val_losses, 'ro-', label='Validation loss')
    plt.title('Training and Validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('loss_lb_00015_150.png')
    plt.close()
