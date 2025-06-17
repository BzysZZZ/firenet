import importlib

import voc12.datasetloader
from misc import pyutils, torchutils
import torch
import torch.nn as nn
from apex import amp
from torch.backends import cudnn

cudnn.enabled = True
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import torch.nn.functional as F

from net.loss_function import BCEDiceLoss, WeightDiceLoss, DiceLoss, FocalLoss, FocalDiceLoss,WaterMatchingCAMLoss
from net.multi_label_net import Multi_GradCAM
from step.MWGM_Net import MWGM_GradCAM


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


def print_confusion_matrix(cm):
    """打印混淆矩阵并计算相关指标"""
    tn, fp = cm[0]
    fn, tp = cm[1]

    print("混淆矩阵:")
    print(f"TN={tn}, FP={fp}")
    print(f"FN={fn}, TP={tp}")

    # 计算准确率、精确率、召回率和F1分数
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    return f1


def validate(model, data_loader, lambda_ntc=0.3):
    print('validating ... ', flush=True, end='')

    val_loss_meter = pyutils.AverageMeter('loss1', 'loss2')
    model.eval()
    correct = 0
    total = 0

    # 初始化混淆矩阵相关变量
    all_preds = []
    all_labels = []

    # 初始化WaterMatchingCAMLoss
    loss_fn = WaterMatchingCAMLoss(lambda_ntc=lambda_ntc)
    bce_dice_loss=BCEDiceLoss()

    # 用于NTCM损失的历史特征
    prev_features = None
    prev_labels = None

    with torch.no_grad():
        for pack in data_loader:
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True).squeeze()  # 形状 [batch]

            # 获取模型输出（假设模型返回logits和特征）
            x, features = model(img)  # 修改为获取特征

            # 压缩logits维度并计算概率
            x_squeezed = x.squeeze()  # 形状 [batch]
            probs = torch.sigmoid(x_squeezed)  # 使用sigmoid

            # 收集预测和标签
            all_preds.append(probs.cpu())
            all_labels.append(label.cpu())

            # 生成类别判定（阈值0.5）
            pred_class = (probs > 0.5).long()  # 形状 [batch]

            correct += (pred_class == label).sum().item()

            # 计算损失（使用WaterMatchingCAMLoss）
            if prev_features is not None and prev_labels is not None:
                # 拼接当前批次和前一批次的标签（用于计算Gate函数）
                batch_labels = torch.cat([prev_labels, label])
                loss = loss_fn(x, label.float(), features, prev_features, batch_labels)
            else:
                # 第一批次无历史特征，仅计算BCE-Dice损失
                loss=bce_dice_loss(x,label.float())

            val_loss_meter.add({'loss1': loss.item()})
            total += label.size(0)

            # 保存当前批次的特征和标签，用于下一批次的NTCM计算
            prev_features = features.detach()
            prev_labels = label.detach()

    # 合并结果时保持一维
    all_preds = torch.cat(all_preds, dim=0)  # 形状 [N]
    all_labels = torch.cat(all_labels, dim=0)  # 形状 [N]

    # 生成最终类别判定
    final_preds = (all_preds > 0.5).long()  # 转换为0/1
    conf_matrix = compute_confusion_matrix(final_preds, all_labels)

    model.train()
    val_loss = val_loss_meter.pop('loss1')
    val_acc = correct / total
    print(f'loss:{val_loss:.4f}, acc:{val_acc:.2%}')

    # 打印验证集混淆矩阵
    print("验证集混淆矩阵:")
    val_f1 = print_confusion_matrix(conf_matrix)

    return val_loss, val_f1


def run(args):
    model = MWGM_GradCAM()

    #for params in model.classifier2.parameters():
    #    params.requires_grad = False

    train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('voc12/train_mul_re.txt',
                                                                              root_path=args.voc12_root)
    train_data_loader = DataLoader(train_dataset, batch_size=args.arb_batch_size, shuffle=True, pin_memory=True,
                                   num_workers=8, persistent_workers=True, prefetch_factor=4, drop_last=True)
    max_step = (len(train_dataset) // args.arb_batch_size) * args.arb_num_epoches
    val_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('voc12/val_mul_re.txt',
                                                                            root_path=args.voc12_root)

    val_data_loader = DataLoader(val_dataset, batch_size=args.arb_batch_size,
                                 shuffle=False, pin_memory=True, num_workers=8, drop_last=True)

    # 获取模型的可训练参数，并配置不同的学习率组
    param_groups = model.trainable_parameters()

    # 记录初始学习率，供后续写入日志使用
    initial_lr = args.arb_learning_rate

    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': args.arb_learning_rate, 'weight_decay': args.cam_weight_decay},
        {'params': param_groups[1], 'lr': 10 * args.arb_learning_rate, 'weight_decay': args.cam_weight_decay},
    ], lr=args.arb_learning_rate, weight_decay=args.cam_weight_decay, max_step=max_step)

    avg_meter = pyutils.AverageMeter()  # 记录训练过程中的平均损失
    timer = pyutils.Timer()  # 记录和打印训练时间
    model = model.cuda()  # 将模型移动到GPU上

    # 使用Apex进行混合精度训练的初始化
    model, optimizer = amp.initialize(model, optimizer, opt_level="O2")
    model = torch.nn.DataParallel(model).cuda()  # 使用DataParallel在多个GPU上并行训练
    model.train()  # 设定为训练模式

    train_losses = []  # 训练损失
    val_losses = []  # 验证损失
    val_f1_scores = []

    # 记录最高验证F1分数及其对应的epoch
    best_val_f1 = 0.0
    best_val_epoch = 0

    # 初始化WaterMatchingCAMLoss
    criterion = WaterMatchingCAMLoss(lambda_ntc=0.3)  # 从args获取lambda_ntc
    bce_dice_loss=BCEDiceLoss()

    for ep in range(args.arb_num_epoches):
        print('Epoch %d/%d' % (ep + 1, args.arb_num_epoches))
        epoch_train_losses = []  # 当前epoch的训练损失

        # 用于NTCM损失的历史特征
        prev_features = None
        prev_labels = None

        for step, pack in enumerate(train_data_loader):  # 迭代每个批次
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True)

            model.zero_grad()  # 清空模型的梯度

            # 获取模型输出（假设模型返回logits和特征）
            x, features = model(img)  # 修改为获取特征

            optimizer.zero_grad()  # 清空优化器的梯度

            # 计算损失（使用WaterMatchingCAMLoss）
            if prev_features is not None and prev_labels is not None:
                # 拼接当前批次和前一批次的标签（用于计算Gate函数）
                batch_labels = torch.cat([prev_labels, label])
                loss = criterion(x, label.float(), features, prev_features, batch_labels)
            else:
                # 第一批次无历史特征，仅计算BCE-Dice损失
                loss = bce_dice_loss(x,label.float())

            # 使用Apex进行混合精度训练的反向传播
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            avg_meter.add({'loss1': loss.item()})  # 更新损失计量器
            epoch_train_losses.append(loss.item())  # 记录当前批次的损失
            optimizer.step()  # 更新模型参数

            # 保存当前批次的特征和标签，用于下一批次的NTCM计算
            prev_features = features.detach()
            prev_labels = label.detach()

            if (optimizer.global_step - 1) % 50 == 0:  # 每训练50步打印一次训练状态
                timer.update_progress(optimizer.global_step / max_step)  # 更新训练进度

                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss1')),
                      'imps:%.1f' % ((step + 1) * args.arb_batch_size / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)

        else:
            # 计算当前epoch的平均训练损失并保存
            avg_epoch_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)

            train_losses.append(avg_epoch_train_loss)
            # 进行验证并保存验证损失
            val_loss, val_f1 = validate(model, val_data_loader, lambda_ntc=0.3)
            val_losses.append(val_loss)
            val_f1_scores.append(val_f1)

            # 更新最佳验证F1分数和对应的epoch
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_epoch = ep + 1  # +1是因为ep从0开始

            # 重置计时器阶段
            timer.reset_stage()

    # 保存训练完成后模型权重
    torch.save(model.module.state_dict(), 'sess/raw_classifier_101.pth')

    # 将训练信息写入日志文件
    with open('train_log.txt', 'a') as f:
        f.write(f"主干网络训练\n")
        f.write(f"初始学习率: {initial_lr}\n")
        f.write(f"总Epoch数: {args.arb_num_epoches}\n")
        f.write(f"最高F1分数: {best_val_f1:.4f}\n")
        f.write(f"达到最高F1分数的Epoch: {best_val_epoch}\n")
        f.write("-" * 50 + "\n")  # 添加分隔线，方便查看多次训练记录

    # 清空GPU缓存
    torch.cuda.empty_cache()

    epochs = range(1, args.arb_num_epoches + 1)
    plt.figure()
    plt.plot(epochs, train_losses, 'bo-', label='Training loss')
    plt.plot(epochs, val_losses, 'ro-', label='Validation loss')
    plt.title('Training and Validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('raw_net_loss.png')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_f1_scores, 'g*-', linewidth=2, markersize=8)
    plt.title('Validation F1 Score', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1)
    plt.axhline(y=best_val_f1, color='r', linestyle='--', label=f'Best F1: {best_val_f1:.4f}')
    plt.axvline(x=best_val_epoch, color='r', linestyle=':', label=f'Epoch: {best_val_epoch}')
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('multi_label_main_f1_101.png', dpi=300, bbox_inches='tight')
    plt.close()
