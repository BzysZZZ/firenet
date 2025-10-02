import importlib

import numpy as np

import voc12.datasetloader
from misc import pyutils, torchutils
import torch
import torch.nn as nn
from apex import amp
from torch.backends import cudnn

cudnn.enabled = True
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from net.multi_label_net import Multi_GradCAM
from step.train_MWGM import print_confusion_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


from net.loss_function import DiceLoss, BCEDiceLoss


def validate(model, data_loader):
    print('validating ... ', flush=True, end='')

    val_loss_meter = pyutils.AverageMeter('loss')
    model.eval()
    all_preds = []
    all_labels = []

    pos_w = torch.tensor([4]).cuda()
    # loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction='mean')
    # loss_fn=DiceLoss()
    loss_fn = BCEDiceLoss()
    f1_scores = []
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img'].cuda()
            tl = pack['tl']
            label_tl = [int(x) for x in tl]
            label_tl = torch.tensor(label_tl, device=device)
            tr = pack['tr']
            label_tr = [int(x) for x in tr]
            label_tr = torch.tensor(label_tr, device=device)
            bl = pack['bl']
            label_bl = [int(x) for x in bl]
            label_bl = torch.tensor(label_bl, device=device)
            br = pack['br']
            label_br = [int(x) for x in br]
            label_br = torch.tensor(label_br, device=device)
            labels = [label_tl, label_tr, label_bl, label_br]

            outputs = model(img)
            outputs = list(outputs[1:])

            for i in range(4):
                x = outputs[i].squeeze()

                all_preds.append(x.cpu())  #
                all_labels.append(labels[i].cpu())  #
                loss1 = loss_fn(x, labels[i].float())
                val_loss_meter.add({'loss': loss1.item()})

                """===============平均f1分数==============="""
                # label = labels[i]
                # part_pred = (x > 0.5).long()
                # conf_matrix = compute_confusion_matrix_new(part_pred, label)
                # tn, fp = conf_matrix[0]
                # fn, tp = conf_matrix[1]
                # precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                # recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                # f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                # f1_scores.append(f1)
                """=============================="""
    all_preds = torch.cat(all_preds, dim=0)  #
    all_labels = torch.cat(all_labels, dim=0)  #

    final_preds = (all_preds > 0.5).long()  #
    conf_matrix_full = compute_confusion_matrix_new(final_preds, all_labels)  #
    model.train()
    val_loss = val_loss_meter.pop('loss')
    print(f'loss:{val_loss:.4f}')
    # val_F1 = sum(f1_scores) / len(f1_scores)  # 删掉
    val_F1_full = print_confusion_matrix(conf_matrix_full)
    print(f'avg_f1_score:{val_F1:.4f}\nfull_f1_score:{val_F1_full:.4f}')  # 删掉

    return val_loss, val_F1_full, val_F1


def run(args):
    model = Multi_GradCAM()

    # for param in model.classifier1.parameters():
    #    param.requires_grad=False

    pretrained_weights = torch.load(f'sess/raw_classifier_101.pth')
    model.load_state_dict(pretrained_weights)

    
    for stage in [model.stage1, model.stage2, model.stage3, model.stage4, model.classifier1]:
        for params in stage.parameters():
            params.requires_grad = False

    for params in model.classifier2.parameters():
        params.requires_grad = True


    train_dataset = voc12.datasetloader.MultiLabelClassificationDataset('voc12/train_multi_label.txt',
                                                                        root_path='voc12')
    train_data_loader = DataLoader(train_dataset, batch_size=args.lb_batch_size, shuffle=True, pin_memory=True,
                                   num_workers=8, persistent_workers=True, prefetch_factor=4, drop_last=True)
    max_step = (len(train_dataset) // args.lb_batch_size) * args.lb_num_epoches
    val_dataset = voc12.datasetloader.MultiLabelClassificationDataset('voc12/val_multi_label.txt', root_path='voc12')
    val_data_loader = DataLoader(val_dataset, batch_size=args.lb_batch_size, shuffle=False, pin_memory=True,
                                 num_workers=8, drop_last=True)
    param_groups = model.trainable_parameters()

    initial_lr = args.lb_learning_rate

    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': args.lb_learning_rate, 'weight_decay': args.cam_weight_decay},
        {'params': param_groups[1], 'lr': 10 * args.lb_learning_rate, 'weight_decay': args.cam_weight_decay},
    ], lr=args.lb_learning_rate, weight_decay=args.cam_weight_decay, max_step=max_step)

    avg_meter = pyutils.AverageMeter()  # 记录训练过程中的平均损失
    timer = pyutils.Timer()  # 记录和打印训练时间
    model = model.cuda()  # 将模型移动到GPU上
    # 使用Apex进行混合精度训练的初始化
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model = torch.nn.DataParallel(model).cuda()  # 使用DataParallel在多个GPU上并行训练
    model.train()  # 设定为训练模式

    train_losses = []  # 训练损失
    val_losses = []  # 验证损失
    val_f1_scores = []
    val_f1_scores_part = []

    # 记录最高验证准确率及其对应的epoch
    best_val_F1 = 0.0
    best_val_epoch = 0

    validate(model, val_data_loader)

    for ep in range(args.lb_num_epoches):
        print('Epoch %d/%d' % (ep + 1, args.lb_num_epoches))
        epoch_train_losses = []  # 当前epoch的训练损失

        # if ep== 2:
        #    for params in model.module.stage4.parameters():
        #        params.requires_grad=True

        if ep == 60:
            for params in model.module.stage4.parameters():
                params.requires_grad = True

        if ep == 100:
            for params in model.module.stage3.parameters():
                params.requires_grad = True

        if ep == 150:
            for params in model.module.stage2.parameters():
                params.requires_grad = True

        if ep == 180:
            for params in model.module.stage1.parameters():
                params.requires_grad = True


        for step, pack in enumerate(train_data_loader):  # 迭代每个批次
            img = pack['img'].cuda()
            lb_tl = pack['tl']
            label_tl = [int(x) for x in lb_tl]
            label_tl = torch.tensor(label_tl, device=device)
            lb_tr = pack['tr']
            label_tr = [int(x) for x in lb_tr]
            label_tr = torch.tensor(label_tr, device=device)
            lb_bl = pack['bl']
            label_bl = [int(x) for x in lb_bl]
            label_bl = torch.tensor(label_bl, device=device)
            lb_br = pack['br']
            label_br = [int(x) for x in lb_br]
            label_br = torch.tensor(label_br, device=device)

            model.zero_grad()
            _, x1, x2, x3, x4 = model(img)
            optimizer.zero_grad()
            pos_w = torch.tensor([4]).cuda()
            # loss_fn=nn.BCEWithLogitsLoss(pos_weight=pos_w,reduction='mean')
            # loss_fn=DiceLoss()
            loss_fn = BCEDiceLoss()

            loss1 = loss_fn(x1.squeeze(), label_tl.float())
            loss2 = loss_fn(x2.squeeze(), label_tr.float())
            loss3 = loss_fn(x3.squeeze(), label_bl.float())
            loss4 = loss_fn(x4.squeeze(), label_br.float())

            loss = (loss1 + loss2 + loss3 + loss4) / 4
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
            avg_meter.add({'loss': loss.item()})
            epoch_train_losses.append(loss.item())
            optimizer.step()
            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'imps:%.1f' % ((step + 1) * args.lb_batch_size / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        else:
            # 计算当前epoch的平均训练损失并保存
            avg_epoch_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)

            train_losses.append(avg_epoch_train_loss)
            # 进行验证并保存验证损失
            val_loss, val_F1, val_f1_part = validate(model, val_data_loader)
            val_losses.append(val_loss)
            val_f1_scores.append(val_F1)
            val_f1_scores_part.append(val_f1_part)

            # 更新最佳验证准确率和对应的epoch
            if val_F1 > best_val_F1:
                best_val_F1 = val_F1
                best_val_epoch = ep + 1  # +1是因为ep从0开始

            # 重置计时器阶段
            timer.reset_stage()

    torch.save(model.module.state_dict(), 'sess/multi_weitiao_101.pth')
    with open('train_log.txt', 'a') as f:
        f.write(f"多分类头训练\n")
        f.write(f"初始学习率: {initial_lr}\n")
        f.write(f"总Epoch数: {args.lb_num_epoches}\n")
        f.write(f"最高F1分数: {best_val_F1:.4%}\n")
        f.write(f"达到最高F1分数的Epoch: {best_val_epoch}\n")
        f.write("-" * 50 + "\n")  # 添加分隔线，方便查看多次训练记录

    torch.cuda.empty_cache()

    epochs = range(1, args.lb_num_epoches + 1)
    plt.figure()
    plt.plot(epochs, train_losses, 'bo-', label='Training loss')
    plt.plot(epochs, val_losses, 'ro-', label='Validation loss')
    plt.title('Training and Validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('multi_label_loss_微调_101.png')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_f1_scores, 'g*-', linewidth=2, markersize=8, label='val_f1_scores')
    plt.plot(epochs, val_f1_scores_part, 'b-', linewidth=2, label='val_f1_scores_avg')
    plt.title('Validation F1 Score', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1)
    plt.axhline(y=best_val_F1, color='r', linestyle='--', label=f'Best F1:{best_val_F1:.4f}')
    plt.axvline(x=best_val_epoch, color='r', linestyle=':', label=f'Epoch:{best_val_epoch}')
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('multi_label_f1_微调.png', dpi=300, bbox_inches='tight')
    plt.close()
