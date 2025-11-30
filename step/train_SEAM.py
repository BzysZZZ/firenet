
# -*- coding: utf-8 -*-
"""
SEAM模型训练入口脚本
实现了SEAM(Self-supervised Equivariant Attention Mechanism)的训练流程
通过自监督等变注意力机制进行弱监督语义分割模型训练
"""
import numpy as np
import torch
import random
import cv2
import os
from torch.utils.data import DataLoader
from torchvision import transforms

import voc12.datasetloader
from tool import pyutils, imutils, torchutils, visualization  # 工具函数库
import argparse  # 命令行参数解析
import importlib  # 动态导入模块
from tensorboardX import SummaryWriter  # Tensorboard可视化
import torch.nn.functional as F  # PyTorch函数库
import matplotlib.pyplot as plt
# 设置matplotlib为非交互式后端
plt.switch_backend('Agg')
# 从train_MWGM导入F1分数计算相关函数
from step.train_MWGM import print_confusion_matrix


def worker_init_fn(worker_id):
    np.random.seed(1 + worker_id)  # 为每个worker设置不同的随机种子

def adaptive_min_pooling_loss(x):
    """
    自适应最小池化损失函数
    用于优化模型对背景区域的分割性能
    注：此损失不影响最高性能，但会改变最优的背景分数(alpha)
    
    参数:
        x: 输入特征图 [batch_size, num_classes, height, width]
    返回:
        loss: 计算得到的损失值
    """
    n,c,h,w = x.size()  # 获取输入张量的维度
    k = h*w//4  # 选择1/4的像素用于计算损失
    x = torch.max(x, dim=1)[0]  # 在类别维度上取最大值
    y = torch.topk(x.view(n,-1), k=k, dim=-1, largest=False)[0]  # 选择k个最小的值
    y = F.relu(y, inplace=False)  # 应用ReLU激活函数
    loss = torch.sum(y)/(k*n)  # 计算平均损失
    return loss

def max_onehot(x):
    """
    将输入特征图转换为类独热编码格式
    对于每个空间位置，只保留最大值对应的类别，其他类别置0
    
    参数:
        x: 输入特征图 [batch_size, num_classes, height, width]
    返回:
        转换后的类独热编码特征图
    """
    n,c,h,w = x.size()  # 获取输入张量的维度
    x_max = torch.max(x[:,1:,:,:], dim=1, keepdim=True)[0]  # 计算每个位置的最大值(跳过背景类)
    x[:,1:,:,:][x[:,1:,:,:] != x_max] = 0  # 将非最大值位置置0
    return x

def compute_confusion_matrix(preds, labels):
    """
    输入:
        preds: 预测值，形状为 [batch_size]（0或1）
        labels: 真实值，形状为 [batch_size]（0或1）
    输出:
        confusion_matrix: [[TN, FP], [FN, TP]]
    """
    pred_class = preds  # 直接使用一维预测结果
    true_class = labels.squeeze()

    tn = ((pred_class == 0) & (true_class == 0)).sum().item()
    fp = ((pred_class == 1) & (true_class == 0)).sum().item()
    fn = ((pred_class == 0) & (true_class == 1)).sum().item()
    tp = ((pred_class == 1) & (true_class == 1)).sum().item()

    return [[tn, fp], [fn, tp]]

def validate(model, data_loader):
    """
    验证模型在数据集上的性能
    
    参数:
        model: 要验证的模型
        data_loader: 验证数据加载器
    返回:
        val_loss: 平均验证损失
        val_f1: 验证集的F1分数
    """
    print('validating ... ', flush=True, end='')

    # 初始化记录验证损失的计量器
    val_loss_meter = pyutils.AverageMeter('loss', 'loss_cls', 'loss_er', 'loss_ecr')

    # 设定为评估模式，不计算梯度
    model.eval()
    
    # 用于存储预测结果和真实标签，以便计算F1分数
    all_preds = []
    all_labels = []

    with torch.no_grad():  # 关闭梯度计算，提高推理速度
        for pack in data_loader:
            # 缩放因子，用于创建不同尺度的输入
            scale_factor = 0.3
            img1 = pack['img']  # 获取原始尺寸图像
            # 创建缩放后的图像(用于等变正则化训练)
            img2 = F.interpolate(img1, scale_factor=scale_factor, mode='bilinear', align_corners=True)
            
            # 获取图像尺寸和标签
            N,C,H,W = img1.size()
            label = pack['label']  # 获取类别标签
            # 保存标签用于F1计算
            all_labels.append(label.cpu())
            
            bg_score = torch.ones((N,1))  # 创建背景类标签
            label_with_bg = torch.cat((bg_score, label), dim=1)  # 将背景类添加到标签前
            # 转换标签形状并移至GPU
            label_with_bg = label_with_bg.cuda(non_blocking=True).unsqueeze(2).unsqueeze(3)

            # 通过模型处理原始尺寸图像，获取类激活图(CAM)和反转类激活图(CAM_RV)
            cam1, cam_rv1 = model(img1)
            
            # 计算分类损失
            label1 = F.adaptive_avg_pool2d(cam1, (1,1))  # 对CAM进行全局平均池化得到分类分数
            # 获取预测结果用于F1计算
            pred = torch.sigmoid(label1[:,1:,:,:].squeeze()) > 0.5
            all_preds.append(pred.cpu().long())
            
            # 计算反转图的最小池化损失
            loss_rvmin1 = adaptive_min_pooling_loss((cam_rv1*label_with_bg)[:,1:,:,:])
            
            # 对CAM和反转图进行缩放并应用标签掩码
            cam1 = F.interpolate(visualization.max_norm(cam1), scale_factor=scale_factor, mode='bilinear', align_corners=True)*label_with_bg
            cam_rv1 = F.interpolate(visualization.max_norm(cam_rv1), scale_factor=scale_factor, mode='bilinear', align_corners=True)*label_with_bg

            # 通过模型处理缩放后的图像，获取类激活图和反转类激活图
            cam2, cam_rv2 = model(img2)
            
            # 计算分类损失
            label2 = F.adaptive_avg_pool2d(cam2, (1,1))
            # 计算反转图的最小池化损失
            loss_rvmin2 = adaptive_min_pooling_loss((cam_rv2*label_with_bg)[:,1:,:,:])
            
            # 对CAM和反转图应用标签掩码
            cam2 = visualization.max_norm(cam2)*label_with_bg
            cam_rv2 = visualization.max_norm(cam_rv2)*label_with_bg

            # 计算原始尺寸和缩放尺寸图像的多标签分类损失
            loss_cls1 = F.multilabel_soft_margin_loss(label1[:,1:,:,:], label_with_bg[:,1:,:,:])
            loss_cls2 = F.multilabel_soft_margin_loss(label2[:,1:,:,:], label_with_bg[:,1:,:,:])

            # 获取缩放后CAM的尺寸
            ns,cs,hs,ws = cam2.size()
            
            # 计算等变正则化损失(确保不同尺度下的CAM一致性)
            loss_er = torch.mean(torch.abs(cam1[:,1:,:,:]-cam2[:,1:,:,:]))  # L1损失
            
            # 更新背景类分数(背景 = 1 - max(前景类))
            cam1[:,0,:,:] = 1-torch.max(cam1[:,1:,:,:],dim=1)[0]
            cam2[:,0,:,:] = 1-torch.max(cam2[:,1:,:,:],dim=1)[0]
            
            # 计算等变互补正则化损失
            # 将一个尺度的CAM转换为独热编码，与另一个尺度的反转CAM计算差异
            tensor_ecr1 = torch.abs(max_onehot(cam2.detach()) - cam_rv1)
            tensor_ecr2 = torch.abs(max_onehot(cam1.detach()) - cam_rv2)
            
            # 选择差异最大的20%像素计算损失
            loss_ecr1 = torch.mean(torch.topk(tensor_ecr1.view(ns,-1), k=(int)(2*hs*ws*0.2), dim=-1)[0])
            loss_ecr2 = torch.mean(torch.topk(tensor_ecr2.view(ns,-1), k=(int)(2*hs*ws*0.2), dim=-1)[0])
            
            # 总等变互补正则化损失
            loss_ecr = loss_ecr1 + loss_ecr2

            # 合并分类损失和反转图损失
            loss_cls = (loss_cls1 + loss_cls2)/2 + (loss_rvmin1 + loss_rvmin2)/2 
            
            # 总损失 = 分类损失 + 等变正则化损失 + 等变互补正则化损失
            loss = loss_cls + loss_er + loss_ecr

            # 更新平均损失记录器
            val_loss_meter.add({'loss': loss.item(), 'loss_cls': loss_cls.item(), 'loss_er': loss_er.item(), 'loss_ecr': loss_ecr.item()})

    model.train()  # 恢复成训练模式

    # 计算F1分数
    all_preds = torch.cat(all_preds, dim=0).flatten()
    all_labels = torch.cat(all_labels, dim=0).flatten()
    conf_matrix = compute_confusion_matrix(all_preds, all_labels)
    
    # 打印混淆矩阵和F1分数
    val_f1 = print_confusion_matrix(conf_matrix)
    
    # 获取平均验证损失
    val_loss = val_loss_meter.pop('loss')  # 获取平均验证损失
    print('loss: %.4f' % val_loss)
    
    return val_loss, val_f1

if __name__ == '__main__':
    """
    主函数入口
    配置训练参数、初始化模型、数据加载器、优化器，并执行训练流程
    """
    # 配置命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", default=32, type=int, help="训练批次大小")
    parser.add_argument("--max_epoches", default=150, type=int, help="最大训练轮数")
    parser.add_argument("--network", default="net.resnet38_SEAM", type=str, help="使用的网络模型")
    parser.add_argument("--lr", default=0.0005, type=float, help="学习率")
    parser.add_argument("--num_workers", default=8, type=int, help="数据加载的线程数")
    parser.add_argument("--wt_dec", default=5e-4, type=float, help="权重衰减系数")
    parser.add_argument("--train_list", default="voc12/train_aug.txt", type=str, help="训练集列表文件")
    parser.add_argument("--val_list", default="voc12/val.txt", type=str, help="验证集列表文件")
    parser.add_argument("--session_name", default="resnet38_SEAM", type=str, help="会话名称")
    parser.add_argument("--crop_size", default=448, type=int, help="裁剪尺寸")
    # parser.add_argument("--weights", required=True, type=str, help="预训练权重路径")
    parser.add_argument("--voc12_root", default='VOC2012', type=str, help="VOC12数据集根目录")
    parser.add_argument("--tblog_dir", default='./tblog', type=str, help="Tensorboard日志目录")
    args = parser.parse_args()

    # 初始化日志记录器
    pyutils.Logger(args.session_name + '.log')

    # 打印配置参数
    print(vars(args))
    
    # 动态导入并初始化网络模型
    model = getattr(importlib.import_module(args.network), 'Net')()

    # 打印模型结构
    print(model)

    # 初始化Tensorboard可视化工具
    tblogger = SummaryWriter(args.tblog_dir)    

    # 创建训练集和验证集数据集
    train_dataset = voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/train_mul_re.txt", mode=10)
    val_dataset = voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/val_mul_re.txt", mode=10)

    # 创建数据加载器
    train_data_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size,
        shuffle=True,  # 打乱数据顺序
        num_workers=args.num_workers,  # 使用多线程加载数据
        pin_memory=True,  # 锁页内存以加速数据传输
        drop_last=True,  # 丢弃最后一个不完整的批次
        worker_init_fn=worker_init_fn
    )
    
    # 创建验证数据加载器
    val_data_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size,
        shuffle=False,  # 验证集不需要打乱顺序
        num_workers=args.num_workers,  # 使用多线程加载数据
        pin_memory=True,  # 锁页内存以加速数据传输
        drop_last=False,  # 不丢弃最后一个不完整的批次
        worker_init_fn=worker_init_fn
    )
    # 计算总训练步数
    max_step = len(train_dataset) // args.batch_size * args.max_epoches

    # 获取模型的参数组(不同组可能有不同的学习率和权重衰减)
    param_groups = model.get_parameter_groups()
    
    # 初始化优化器(多项式学习率衰减)
    optimizer = torchutils.PolyOptimizer(
        [
            {'params': param_groups[0], 'lr': args.lr, 'weight_decay': args.wt_dec},
            {'params': param_groups[1], 'lr': 2*args.lr, 'weight_decay': 0},
            {'params': param_groups[2], 'lr': 10*args.lr, 'weight_decay': args.wt_dec},
            {'params': param_groups[3], 'lr': 20*args.lr, 'weight_decay': 0}
        ], 
        lr=args.lr, 
        weight_decay=args.wt_dec, 
        max_step=max_step
    )

    # VOC12CLsDataset的数据格式:
    # 每个数据项包含: name(文件名), img(图像数据), label(标签)

    
    # 封装模型为DataParallel以支持多GPU训练
    model = torch.nn.DataParallel(model).cuda()
    
    # 设置模型为训练模式
    model.train()

    # VOC12CLsDataset的数据格式:
    # 每个数据项包含: name(文件名), img(图像数据), label(标签)

    # 初始化平均指标记录器，用于记录不同类型的损失
    avg_meter = pyutils.AverageMeter('loss', 'loss_cls', 'loss_er', 'loss_ecr')

    # 初始化计时器，用于监控训练进度
    timer = pyutils.Timer("Session started: ")
    
    # 初始化损失记录列表
    train_losses = []
    val_losses = []
    # 初始化F1分数记录列表
    val_f1_scores = []
    # 初始化最高F1分数和对应的epoch
    best_val_f1 = 0.0
    best_val_epoch = 0
    # 开始训练循环(按轮次)
    for ep in range(args.max_epoches):
        # 每个epoch开始时，初始化用于记录该轮训练损失的计量器
        epoch_avg_meter = pyutils.AverageMeter('loss')
        
        # 遍历训练数据加载器
        for iter, pack in enumerate(train_data_loader):
            # 缩放因子，用于创建不同尺度的输入
            scale_factor = 0.3
            img1 = pack['img']  # 获取原始尺寸图像
            # 创建缩放后的图像(用于等变正则化训练)
            img2 = F.interpolate(img1, scale_factor=scale_factor, mode='bilinear', align_corners=True)
            
            # 获取图像尺寸和标签
            N,C,H,W = img1.size()
            label = pack['label']  # 获取类别标签
            bg_score = torch.ones((N,1))  # 创建背景类标签
            label = torch.cat((bg_score, label), dim=1)  # 将背景类添加到标签前
            # 转换标签形状并移至GPU
            label = label.cuda(non_blocking=True).unsqueeze(2).unsqueeze(3)

            # 通过模型处理原始尺寸图像，获取类激活图(CAM)和反转类激活图(CAM_RV)
            cam1, cam_rv1 = model(img1)
            
            # 计算分类损失
            label1 = F.adaptive_avg_pool2d(cam1, (1,1))  # 对CAM进行全局平均池化得到分类分数
            # 计算反转图的最小池化损失
            loss_rvmin1 = adaptive_min_pooling_loss((cam_rv1*label)[:,1:,:,:])
            
            # 对CAM和反转图进行缩放并应用标签掩码
            cam1 = F.interpolate(visualization.max_norm(cam1), scale_factor=scale_factor, mode='bilinear', align_corners=True)*label
            cam_rv1 = F.interpolate(visualization.max_norm(cam_rv1), scale_factor=scale_factor, mode='bilinear', align_corners=True)*label

            # 通过模型处理缩放后的图像，获取类激活图和反转类激活图
            cam2, cam_rv2 = model(img2)
            
            # 计算分类损失
            label2 = F.adaptive_avg_pool2d(cam2, (1,1))
            # 计算反转图的最小池化损失
            loss_rvmin2 = adaptive_min_pooling_loss((cam_rv2*label)[:,1:,:,:])
            
            # 对CAM和反转图应用标签掩码
            cam2 = visualization.max_norm(cam2)*label
            cam_rv2 = visualization.max_norm(cam_rv2)*label

            # 计算原始尺寸和缩放尺寸图像的多标签分类损失
            loss_cls1 = F.multilabel_soft_margin_loss(label1[:,1:,:,:], label[:,1:,:,:])
            loss_cls2 = F.multilabel_soft_margin_loss(label2[:,1:,:,:], label[:,1:,:,:])

            # 获取缩放后CAM的尺寸
            ns,cs,hs,ws = cam2.size()
            
            # 计算等变正则化损失(确保不同尺度下的CAM一致性)
            loss_er = torch.mean(torch.abs(cam1[:,1:,:,:]-cam2[:,1:,:,:]))  # L1损失
            #loss_er = torch.mean(torch.pow(cam1[:,1:,:,:]-cam2[:,1:,:,:], 2))  # 可选的L2损失
            
            # 更新背景类分数(背景 = 1 - max(前景类))
            cam1[:,0,:,:] = 1-torch.max(cam1[:,1:,:,:],dim=1)[0]
            cam2[:,0,:,:] = 1-torch.max(cam2[:,1:,:,:],dim=1)[0]
            # 可选的等变掩码(当前未使用)
            #with torch.no_grad():
            #    eq_mask = (torch.max(torch.abs(cam1-cam2),dim=1,keepdim=True)[0]<0.7).float()
            
            # 计算等变互补正则化损失
            # 将一个尺度的CAM转换为独热编码，与另一个尺度的反转CAM计算差异
            tensor_ecr1 = torch.abs(max_onehot(cam2.detach()) - cam_rv1)#*eq_mask
            tensor_ecr2 = torch.abs(max_onehot(cam1.detach()) - cam_rv2)#*eq_mask
            
            # 选择差异最大的20%像素计算损失
            loss_ecr1 = torch.mean(torch.topk(tensor_ecr1.view(ns,-1), k=(int)(2*hs*ws*0.2), dim=-1)[0])
            loss_ecr2 = torch.mean(torch.topk(tensor_ecr2.view(ns,-1), k=(int)(2*hs*ws*0.2), dim=-1)[0])
            
            # 总等变互补正则化损失
            loss_ecr = loss_ecr1 + loss_ecr2

            # 合并分类损失和反转图损失
            loss_cls = (loss_cls1 + loss_cls2)/2 + (loss_rvmin1 + loss_rvmin2)/2 
            
            # 总损失 = 分类损失 + 等变正则化损失 + 等变互补正则化损失
            loss = loss_cls + loss_er + loss_ecr

            # 梯度清零并执行反向传播和参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 更新平均损失记录器
            avg_meter.add({'loss': loss.item(), 'loss_cls': loss_cls.item(), 'loss_er': loss_er.item(), 'loss_ecr': loss_ecr.item()})
            # 更新当前epoch的平均损失记录器
            epoch_avg_meter.add({'loss': loss.item()})

            # 每50个迭代打印一次训练状态
            if (optimizer.global_step - 1) % 50 == 0:
                # 更新进度计时器
                timer.update_progress(optimizer.global_step / max_step)

                # 打印当前训练状态
                print('Iter:%5d/%5d' % (optimizer.global_step-1, max_step),
                      'loss:%.4f %.4f %.4f %.4f' % avg_meter.get('loss', 'loss_cls', 'loss_er', 'loss_ecr'),
                      'imps:%.1f' % ((iter+1) * args.batch_size / timer.get_stage_elapsed()),
                      'Fin:%s' % (timer.str_est_finish()),
                      'lr: %.4f' % (optimizer.param_groups[0]['lr']), flush=True)

                # 重置平均损失记录器
                avg_meter.pop()

                
                # 准备损失数据用于Tensorboard记录
                loss_dict = {
                    'loss':loss.item(), 
                    'loss_cls':loss_cls.item(),
                    'loss_er':loss_er.item(),
                    'loss_ecr':loss_ecr.item()
                }
                itr = optimizer.global_step - 1
                
                # 将各种指标和可视化结果写入Tensorboard
                tblogger.add_scalars('loss', loss_dict, itr)  # 记录损失
                tblogger.add_scalar('lr', optimizer.param_groups[0]['lr'], itr)  # 记录学习率


        else:
            # 一轮训练完成后，记录该轮的平均训练损失
            avg_epoch_loss = epoch_avg_meter.pop('loss')
            train_losses.append(avg_epoch_loss)
            # 将训练损失写入Tensorboard
            tblogger.add_scalar('train_loss_epoch', avg_epoch_loss, ep+1)
            
            # 在验证集上评估模型性能
            val_loss, val_f1 = validate(model, val_data_loader)
            val_losses.append(val_loss)
            val_f1_scores.append(val_f1)
            
            # 将验证损失和F1分数写入Tensorboard
            tblogger.add_scalar('val_loss', val_loss, ep+1)
            tblogger.add_scalar('val_f1', val_f1, ep+1)
            
            # 更新最佳验证F1分数和对应的epoch
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_epoch = ep + 1  # +1是因为ep从0开始
                # 保存最佳模型权重
                torch.save(model.module.state_dict(), args.session_name + '_best_f1.pth')
                print(f'新的最佳F1分数: {best_val_f1:.4f}，已保存模型权重')
            
            # 每轮更新损失图像
            plt.figure()
            plt.plot(range(1, ep+2), train_losses, 'bo-', label='Training loss')
            plt.plot(range(1, ep+2), val_losses, 'ro-', label='Validation loss')
            plt.title('Training and Validation loss')
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.legend()
            plt.savefig(args.session_name + '_loss.png')
            plt.close()
            
            # 每轮更新F1分数图像
            plt.figure(figsize=(10, 6))
            plt.plot(range(1, ep+2), val_f1_scores, 'g*-', linewidth=2, markersize=8)
            plt.title('Validation F1 Score', fontsize=14)
            plt.xlabel('Epochs', fontsize=12)
            plt.ylabel('F1 Score', fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.ylim(0, 1)
            plt.axhline(y=best_val_f1, color='r', linestyle='--', label=f'Best F1: {best_val_f1:.4f}')
            plt.axvline(x=best_val_epoch, color='r', linestyle=':', label=f'Epoch: {best_val_epoch}')
            plt.legend(fontsize=10)
            plt.tight_layout()
            plt.savefig(args.session_name + '_f1.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # 打印空行并重置阶段计时器
            print('')
            timer.reset_stage()

    # 训练完成后，保存最终模型权重
    torch.save(model.module.state_dict(), args.session_name + '_final.pth')
    
    # 记录训练信息
    with open('train_log.txt', 'a') as f:
        f.write(f"SEAM模型训练\n")
        f.write(f"初始学习率: {args.lr}\n")
        f.write(f"总Epoch数: {args.max_epoches}\n")
        f.write(f"最高F1分数: {best_val_f1:.4f}\n")
        f.write(f"达到最高F1分数的Epoch: {best_val_epoch}\n")
        f.write("-" * 50 + "\n")  # 添加分隔线，方便查看多次训练记录
    
    # 清空GPU缓存
    torch.cuda.empty_cache()

         
