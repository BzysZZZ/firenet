import torch.nn as nn
import torch.nn.functional as F
from net import resnet50
import voc12.datasetloader
import torch
from torch.utils.data import DataLoader
from misc import pyutils, torchutils, imutils
from apex import amp
import numpy as np
import matplotlib.pyplot as plt
from loss_function import LossFunction, BCEDiceLoss
from voc12.datasetloader import read_multispectral_image, TorchvisionNormalize10Bands
import warnings
from cryptography.utils import CryptographyDeprecationWarning

# Suppress Blowfish deprecation warning
warnings.filterwarnings("ignore", category=CryptographyDeprecationWarning, message=".*Blowfish.*")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_losses = {'loss1': [], 'loss_cps': [], 'loss': []}
val_losses = {'loss1': [], 'loss_cps': [], 'loss': []}

target_size = (256, 256)


class Base_net(nn.Module):
    def __init__(self, stride=16):
        super(Base_net, self).__init__()
        self.stage_features = []
        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        else:
            self.resnet50 = resnet50.resnet50(
                pretrained=False, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        self.classifier_st1 = nn.Conv2d(256, 1, 1, bias=False)
        self.classifier_st2 = nn.Conv2d(512, 1, 1, bias=False)
        self.classifier_st3 = nn.Conv2d(1024, 1, 1, bias=False)
        self.classifier1 = nn.Conv2d(2048, 1, 1, bias=False)
        self.classifier2 = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.classifiers = nn.ModuleList([self.classifier1, self.classifier2])
        self.stage_classifiers = nn.ModuleList([self.classifier_st1, self.classifier_st2, self.classifier_st3])

    def forward(self, x, y):
        self.stage_features = []
        x = self.stage1(x)
        x1 = x.clone()
        self.stage_features.append(x1)
        x1 = torchutils.gap2d(x1, keepdims=True)
        x1 = self.classifier_st1(x1)

        x = self.stage2(x)
        x2 = x.clone()
        self.stage_features.append(x2)
        x2 = torchutils.gap2d(x2, keepdims=True)
        x2 = self.classifier_st2(x2)

        x = self.stage3(x)
        x3 = x.clone()
        self.stage_features.append(x3)
        x3 = torchutils.gap2d(x3, keepdims=True)
        x3 = self.classifier_st3(x3)

        x = self.stage4(x)
        self.stage_features.append(x)
        trad_cam = F.conv2d(x, self.classifier1.weight)
        trad_cam = F.relu(trad_cam)
        trad_cam = F.interpolate(trad_cam, (256, 256), mode='bilinear', align_corners=False)

        mid = x.shape[2] // 2
        x_tl = x[:, :, :mid, :mid]
        x_tr = x[:, :, :mid, mid:]
        x_bl = x[:, :, mid:, :mid]
        x_br = x[:, :, mid:, mid:]

        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier1(x)

        x_tl = torchutils.gap2d(x_tl, keepdims=True)
        x_tr = torchutils.gap2d(x_tr, keepdims=True)
        x_bl = torchutils.gap2d(x_bl, keepdims=True)
        x_br = torchutils.gap2d(x_br, keepdims=True)

        cls_tl = self.classifier2(x_tl)
        cls_tr = self.classifier2(x_tr)
        cls_bl = self.classifier2(x_bl)
        cls_br = self.classifier2(x_br)

        x_swir = y[:, -1, :, :]
        stats = np.load('E:/DWSLNet-main/multispectral_stats.npz')
        swir_min = torch.tensor(float(stats['min_swir']), dtype=torch.float32)
        swir_max = torch.tensor(float(stats['max_swir']), dtype=torch.float32)
        norm_swir = (x_swir - swir_min) / (swir_max - swir_min + 1e-8)
        trad_cam = trad_cam * norm_swir

        return x1, x2, x3, x, cls_tl, cls_tr, cls_bl, cls_br, trad_cam

    def generate_layerCAM(self, target_size=(256, 256)):
        """
        生成LayerCAM,基于多层特征图和分类器权重
        返回：
            layerCAM:融合的多层类激活图，形状为(N,1,H,W)
        """
        layer_cams = []
        for feat, classifier in zip(self.stage_features, self.stage_classifiers + [self.classifier1]):
            gap_weights = torchutils.gap2d(feat, keepdims=False)
            gap_weights = classifier(gap_weights.unsqueeze(-1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
            gap_weights = gap_weights.unsqueeze(-1).unsqueeze(-1)

            # 生成cam
            cam = feat * gap_weights
            cam = cam.sum(dim=1, keepdim=True)
            cam = F.relu(cam)

            min_val = cam.min(dim=2, keepdim=True)[0].min(dim=3, keepdim=True)[0]
            max_val = cam.max(dim=2, keepdim=True)[0].max(dim=3, keepdim=True)[0]
            norm_cam = (cam - min_val) / (max_val - min_val + 1e-8)

            if norm_cam.shape[-2:] != target_size:
                norm_cam = F.interpolate(norm_cam, size=target_size, mode='bilinear', align_corners=False)

            layer_cams.append(norm_cam)
        stacked_cams = torch.stack(layer_cams, dim=0)
        layer_cam = torch.mean(stacked_cams, dim=0)
        layer_cam = F.relu(layer_cam)
        layer_cam = (layer_cam - layer_cam.min()) / (layer_cam.max() - layer_cam.min() + 1e-8)
        return layer_cam

    def train(self, mode=True):
        super().train(mode)
        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return (list(self.backbone.parameters()), list(self.classifiers.parameters()),
                list(self.stage_classifiers.parameters()))


class final_net(Base_net):
    def __init__(self):
        super(final_net, self).__init__()
        self.fc = nn.Conv2d(3, 1, 1, bias=False)
        self.stage_features = []
        stats = np.load('E:/DWSLNet-main/multispectral_stats.npz')
        self.min_values = torch.tensor([
            float(stats['min_ndvi']), float(stats['min_nbr']), float(stats['min_afri'])
        ], dtype=torch.float32)
        # self.min_values = torch.tensor([
        #    float(stats['min_swir']), float(stats['min_ndvi']),float(stats['min_nbr']), float(stats['min_afri']),
        #    float(stats['min_bai'])
        # ], dtype=torch.float32)

        self.max_values = torch.tensor([
            float(stats['max_ndvi']), float(stats['max_nbr']), float(stats['max_afri'])
        ], dtype=torch.float32)
        # self.max_values = torch.tensor([
        #     float(stats['max_swir']), float(stats['max_ndvi']), float(stats['max_nbr']),float(stats['max_afri']),
        #     float(stats['max_bai'])
        # ], dtype=torch.float32)

    def forward(self, x, y):
        self.stage_features = []
        x = self.stage1(x)
        self.stage_features.append(x)

        x = self.stage2(x)
        self.stage_features.append(x)

        x = self.stage3(x)
        self.stage_features.append(x)

        x = self.stage4(x)
        self.stage_features.append(x)
        trad_cam = F.conv2d(x, self.classifier1.weight)
        trad_cam = F.relu(trad_cam)
        trad_cam = F.interpolate(trad_cam, target_size, mode='bilinear', align_corners=False)
        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier1(x)

        """
        index=self.generate_single_index('swir',y)
        mean_cam=self.generate_mean_cam()
        guided_cam=index*mean_cam
        stage_cams=self.generate_stage_cams()
        return guided_cam,stage_cams

        """

        phy_indices = self.generate_indices(y)
        normalized_weight = torch.sigmoid(self.fc.weight)
        phy_indices = F.conv2d(phy_indices, normalized_weight)
        mean_cam = self.generate_mean_cam()
        guided_cam = phy_indices * mean_cam
        stage_cams = self.generate_stage_cams()

        return mean_cam, guided_cam, stage_cams, trad_cam

    def generate_indices(self, x):
        eps = 1e-6
        x_4 = x[:, 3, :, :]  # RED
        x_8 = x[:, 7, :, :]  # NIR
        x_9 = x[:, 8, :, :]  # SWIR
        x_10 = x[:, -1, :, :]

        # 对x_4和x_8进行归一化处理：(x-1000)/10000
        x_4_norm = (x_4 - 1000.0) / 10000.0
        x_8_norm = (x_8 - 1000.0) / 10000.0

        # 创建有效像素掩码：x_4或x_8为0的像素，BAI应设为0
        valid_pixels = (x_4 > 0) & (x_8 > 0)

        # 初始化BAI为全0数组
        x_bai = torch.zeros_like(x_4, dtype=torch.float32)

        # 仅对有效像素计算BAI，并处理超过1100的值
        denominator = ((0.1 - x_4_norm) ** 2) + ((0.06 - x_8_norm) ** 2) + eps
        valid_bai = 1.0 / denominator
        valid_bai[valid_bai > 1100] = 0  # 将超过1100的值设为0
        x_bai[valid_pixels] = valid_bai[valid_pixels]

        x_nbr = (x_8 - x_9) / (x_8 + x_9 + eps)  # 使用1.6的SWIR
        x_swir = x[:, -1, :, :]
        x_afri = (x_8 - 0.66 * x_10) / (x_8 + 0.66 * x_10 + eps)
        x_ndvi = (x_8 - x_4) / (x_8 + x_4 + eps)

        # indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri, x_bai], dim=1)
        # indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri], dim=1)
        indices = torch.stack([x_ndvi, x_afri, x_nbr], dim=1)
        # indices = torch.stack([x_swir, x_ndvi, x_afri], dim=1)
        b, c, h, w = indices.shape

        # 归一化使用预处理的最大最小统计量
        min_values_expanded = self.min_values.view(1, c, 1, 1).to(indices.device)
        max_values_expanded = self.max_values.view(1, c, 1, 1).to(indices.device)
        normalized_indices = (indices - min_values_expanded) / (max_values_expanded - min_values_expanded + eps)

        normalized_indices[:, 0] = 1.0 - normalized_indices[:, 0]  # 对NDVI取反
        normalized_indices[:, 2] = 1.0 - normalized_indices[:, 2]  # 对AFRI取反
        # normalized_indices[:, 2] = 1.0 - normalized_indices[:, 2]
        return normalized_indices

    def generate_single_index(self, band: str, x):
        global index
        eps = 1e-6
        x_4 = x[:, 3, :, :]  # RED
        x_8 = x[:, 7, :, :]  # NIR
        x_9 = x[:, 8, :, :]  # SWIR
        x_10 = x[:, -1, :, :]

        # 对x_4和x_8进行归一化处理：(x-1000)/10000
        x_4_norm = (x_4 - 1000.0) / 10000.0
        x_8_norm = (x_8 - 1000.0) / 10000.0

        # 创建有效像素掩码：x_4或x_8为0的像素，BAI应设为0
        valid_pixels = (x_4 > 0) & (x_8 > 0)

        # 初始化BAI为全0数组
        x_bai = torch.zeros_like(x_4, dtype=torch.float32)

        # 仅对有效像素计算BAI，并处理超过1100的值
        denominator = ((0.1 - x_4_norm) ** 2) + ((0.06 - x_8_norm) ** 2) + eps
        valid_bai = 1.0 / denominator
        valid_bai[valid_bai > 1100] = 0  # 将超过1100的值设为0
        x_bai[valid_pixels] = valid_bai[valid_pixels]

        x_nbr = (x_8 - x_9) / (x_8 + x_9 + eps)  # 使用1.6的SWIR
        x_swir = x[:, -1, :, :]
        x_afri = (x_8 - 0.66 * x_10) / (x_8 + 0.66 * x_10 + eps)
        x_ndvi = (x_8 - x_4) / (x_8 + x_4 + eps)

        if band == 'nbr':
            index = x_nbr
        elif band == 'swir':
            index = x_swir
        elif band == 'afri':
            index = x_afri
        elif band == 'ndvi':
            index = x_ndvi
        elif band == 'bai':
            index = x_bai

        return index

    def generate_mean_cam(self):
        target_size = (256, 256)
        normalized_cam = []
        for i, (feat, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(feat, classifier.weight)
            min_val = cam.min()
            max_val = cam.max()
            norm_cam = (cam - min_val) / (max_val - min_val + 1e-8)

            if norm_cam.shape[-2:] != target_size:
                norm_cam = F.interpolate(norm_cam, size=target_size, mode='bilinear', align_corners=False)

            normalized_cam.append(norm_cam)
        stacked_norm_cam = torch.stack(normalized_cam, dim=0)
        mean_cam = torch.mean(stacked_norm_cam, dim=0)
        mean_cam = F.relu(mean_cam)
        return mean_cam

    def generate_stage_cams(self):
        target_size = (256, 256)
        stages = []
        if len(self.stage_classifiers) == 3:
            self.stage_classifiers.append(self.classifier1)
        for i, (feat, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(feat, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stages.append(cam)
        return stages

    def trainable_parameters(self):
        return list(self.fc.parameters())


def train_backbone(path):
    global loss
    epoch_train_losses = []
    model = Base_net()

    from loss_function import BCEDiceLoss

    for params in model.classifier2.parameters():
        params.requires_grad = False

    epochs = 150
    train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/train_mul_re.txt')
    train_dataset_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True,
                                      num_workers=8, persistent_workers=True, drop_last=True)

    max_step = (len(train_dataset) // 32) * epochs
    val_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/val_mul_re.txt')
    val_dataset_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, pin_memory=True, num_workers=8,
                                    drop_last=True)
    param_groups = model.trainable_parameters()
    lr = 0.0025
    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': lr, 'weight_decay': 1e-4},
        {'params': param_groups[1], 'lr': 0.02, 'weight_decay': 1e-4},
        {'params': param_groups[2], 'lr': 0.015, 'weight_decay': 1e-4}
    ], lr=0.002, weight_decay=1e-4, max_step=max_step)

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()
    train_losses = []
    val_losses = []
    val_f1_scores = []
    best_val_f1 = 0.0
    best_val_epoch = 0

    loss_fn = BCEDiceLoss()
    for ep in range(epochs):

        print('Epoch %d/%d' % (ep + 1, epochs))
        epoch_train_losses = []
        for step, pack in enumerate(train_dataset_loader):
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            outputs = model(img, torch.tensor([0]).cuda())

            optimizer.zero_grad()

            """综合loss"""
            loss_1 = loss_fn(outputs[0], label.float())
            loss_2 = loss_fn(outputs[1], label.float())
            loss_3 = loss_fn(outputs[2], label.float())
            loss_4 = loss_fn(outputs[3], label.float())
            loss = (loss_1 + loss_2 + loss_3 + loss_4) / 4.0
            """"""
            # loss = loss_fn(x, label.float())
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            avg_meter.add({'loss1': loss.item()})
            epoch_train_losses.append(loss.item())
            optimizer.step()

            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss1')),
                      'imps:%.1f' % ((step + 1) * 32 / timer.get_stage_elapsed()),
                      'lr:%.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        else:
            avg_epoch_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)
            train_losses.append(avg_epoch_train_loss)
            val_loss, val_f1 = validate_main(model, val_dataset_loader)
            val_losses.append(val_loss)
            val_f1_scores.append(val_f1)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_epoch = ep + 1
            timer.reset_stage()
    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/backbone_{path}.pth")
    with open('E:/DWSLNet-main/train_log.txt', 'a') as f:
        f.write(f"主干网络训练\n")
        f.write(f"初始学习率: {lr}\n")
        f.write(f"总Epoch数: {epochs}\n")
        f.write(f"最高f1分数: {best_val_f1:.4f}\n")
        f.write(f"达到最高f1分数的epoch: {best_val_epoch}\n")
        f.write("-" * 50 + "\n")
    torch.cuda.empty_cache()
    epochs = range(1, epochs + 1)
    plt.figure()
    plt.plot(epochs, train_losses, 'bo-', label='Training loss')
    plt.plot(epochs, val_losses, 'ro-', label='Validation loss')
    plt.title('Training and Validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('backbone.png')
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
    plt.savefig('main.png', dpi=300, bbox_inches='tight')
    plt.close()


def validate_mul(model, data_loader):
    from step.train_MWGM import print_confusion_matrix, compute_confusion_matrix
    print('validating ... ', flush=True, end='')
    val_loss_meter = pyutils.AverageMeter('loss')
    model.eval()
    all_preds = []
    all_labels = []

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

            outputs = model(img, torch.tensor([0]).cuda())
            outputs = list(outputs[4:])

            for i in range(4):
                x = outputs[i].squeeze()
                all_preds.append(x.cpu())  #
                all_labels.append(labels[i].cpu())  #
                loss1 = loss_fn(x, labels[i].float())
                val_loss_meter.add({'loss': loss1.item()})
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    final_preds = (all_preds > 0.5).long()
    conf_matrix = compute_confusion_matrix(final_preds, all_labels)
    model.train()
    val_loss = val_loss_meter.pop('loss')
    print(f'loss:{val_loss:.4f}')
    val_f1 = print_confusion_matrix(conf_matrix)
    print(f'f1_scores:{val_f1:.4f}')
    return val_loss, val_f1


def validate_main(model, data_loader):
    from step.train_MWGM import print_confusion_matrix, compute_confusion_matrix
    print('validating ... ', flush=True, end='')
    val_loss_meter = pyutils.AverageMeter('loss1', 'loss2')
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    loss_fn = BCEDiceLoss()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True).squeeze()
            outputs = model(img, torch.tensor([0]).cuda())
            x = outputs[3]
            x = x.squeeze()
            probs = torch.sigmoid(x)
            all_preds.append(probs.cpu())
            all_labels.append(label.cpu())
            pred_class = (probs > 0.5).long()
            correct += (pred_class == label).sum().item()
            # loss = loss_fn(x, label.float())
            loss_1 = loss_fn(outputs[0], label.float())
            loss_2 = loss_fn(outputs[1], label.float())
            loss_3 = loss_fn(outputs[2], label.float())
            loss_4 = loss_fn(outputs[3], label.float())
            loss_avg = (loss_1 + loss_2 + loss_3 + loss_4) / 4.0

            val_loss_meter.add({'loss1': loss_avg.item()})
            total += label.size(0)
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    final_preds = (all_preds > 0.5).long()
    conf_matrix = compute_confusion_matrix(final_preds, all_labels)

    model.train()
    val_loss = val_loss_meter.pop('loss1')
    val_acc = correct / total
    print(f'loss:{val_loss:.4f}, acc:{val_acc:.2%}')
    print("验证集混淆矩阵:")
    val_f1 = print_confusion_matrix(conf_matrix)
    return val_loss, val_f1


def validate_final(model, data_loader):
    criterion = LossFunction()
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter('loss')
    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img']
            raw_img = pack['raw_img'].cuda()
            img = img.cuda()
            outputs = model(img, raw_img)
            trad_cam, guid_cam = outputs[0], outputs[1]
            loss = criterion(trad_cam, guid_cam)
            val_loss_meter.add({'loss': loss.item()})
    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    print('loss:%.4f' % val_losses['loss'][-1])
    return


def train_mul(path):
    model = Base_net()
    model.load_state_dict(torch.load(f'E:/DWSLNet-main/dict/backbone_{path}.pth'))
    for stage in [model.stage_classifiers, model.backbone]:
        for p in stage.parameters():
            p.requires_grad = False

    epochs = 130
    train_dataset = voc12.datasetloader.MultiLabelClassificationDataset('E:/DWSLNet-main/voc12/train_multi_label.txt')
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True,
                                  num_workers=8, persistent_workers=True, drop_last=True)
    max_step = (len(train_dataset) // 32) * epochs
    val_dataset = voc12.datasetloader.MultiLabelClassificationDataset('E:/DWSLNet-main/voc12/val_multi_label.txt')
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, pin_memory=True, num_workers=8,
                                drop_last=True)
    param_groups = model.trainable_parameters()
    initial_lr = 0.005

    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': 0.0025, 'weight_decay': 1e-4},
        {'params': param_groups[1], 'lr': 0.005, 'weight_decay': 1e-4},
        {'params': param_groups[2], 'lr': 0.025, 'weight_decay': 1e-4}
    ], lr=0.005, weight_decay=1e-4, max_step=max_step)

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model = model.cuda()
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()

    train_losses = []
    val_losses = []
    val_f1_scores = []
    best_val_F1 = 0.0
    best_val_epoch = 0

    for ep in range(epochs):
        print('Epoch %d/%d' % (ep + 1, epochs))
        epoch_train_losses = []

        if ep == 40:
            for p in model.stage4.parameters():
                p.requires_grad = True

        if ep == 60:
            for p in model.stage3.parameters():
                p.requires_grad = True

        if ep == 90:
            for p in model.stage2.parameters():
                p.requires_grad = True

        for step, pack in enumerate(train_dataloader):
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

            outputs = model(img, torch.tensor([0]).cuda())
            x1, x2, x3, x4 = outputs[4], outputs[5], outputs[6], outputs[7]
            optimizer.zero_grad()
            loss_fn = BCEDiceLoss()
            loss1 = loss_fn(x1.squeeze(), label_tl.float())
            loss2 = loss_fn(x2.squeeze(), label_tr.float())
            loss3 = loss_fn(x3.squeeze(), label_bl.float())
            loss4 = loss_fn(x4.squeeze(), label_br.float())

            loss = (loss1 + loss2 + loss3 + loss4) / 4.0
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
            avg_meter.add({'loss': loss.item()})
            epoch_train_losses.append(loss.item())
            optimizer.step()
            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'imps:%.1f' % ((step + 1) * 32 / timer.get_stage_elapsed()),
                      'lr:%.7f' % (optimizer.param_groups[2]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        else:
            avg_epoch_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)
            train_losses.append(avg_epoch_train_loss)
            val_loss, val_F1 = validate_mul(model, val_dataloader)
            val_losses.append(val_loss)
            val_f1_scores.append(val_F1)
            # val_f1_scores_part.append(val_f1_part)

            if val_F1 > best_val_F1:
                best_val_F1 = val_F1
                best_val_epoch = ep + 1
            timer.reset_stage()

    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/backbone_mul_{path}.pth")
    with open('train_log.txt', 'a') as f:
        f.write(f"多分类头训练\n")
        f.write(f"初始学习率: {initial_lr}\n")
        f.write(f"总Epoch数: {epochs}\n")
        f.write(f"最高F1分数: {best_val_F1:.4%}\n")
        f.write(f"达到最高F1分数的Epoch: {best_val_epoch}\n")
        f.write("-" * 50 + "\n")

    torch.cuda.empty_cache()
    epochs = range(1, epochs + 1)
    plt.figure()
    plt.plot(epochs, train_losses, 'bo-', label='Training loss')
    plt.plot(epochs, val_losses, 'ro-', label='Validate loss')
    plt.title('Training and Validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('loss')
    plt.legend()
    plt.savefig('backbone_mul.png')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_f1_scores, 'g*-', linewidth=2, markersize=8, label='val_f1_scores')
    # plt.plot(epochs,val_f1_scores_part,'b-',linewidth=2,label='val_f1_scores_avg')
    plt.title('Validation F1 Score', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 1)
    plt.axhline(y=best_val_F1, color='r', linestyle='--', label=f'Best F1:{best_val_F1:.4f}')
    plt.axvline(x=best_val_epoch, color='r', linestyle=':', label=f'Epoch:{best_val_epoch}')
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('backbone_mul_f1.png', dpi=300, bbox_inches='tight')
    plt.close()


def train_final(path):
    global loss
    model = final_net()
    model.load_state_dict(torch.load(f'E:/DWSLNet-main/dict/backbone.pth'), strict=False)
    for stage in [model.stage_classifiers, model.backbone, model.classifiers]:
        for p in stage.parameters():
            p.requires_grad = False

    train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/train_mul_re.txt')
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=8, pin_memory=True,
                                  drop_last=True)
    val_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/val_mul_re.txt')
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=8, pin_memory=True,
                                drop_last=True)

    epoch = 80
    max_step = (len(train_dataset) // 32) * epoch
    param_group = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_group[0], 'lr': 0.0025, 'weight_decay': 1e-4}
    ], lr=0.0025, weight_decay=1e-4, max_step=max_step)

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()
    loss_fn = LossFunction()
    for ep in range(epoch):
        print('Epoch %d/%d ' % (ep + 1, epoch))
        epoch_train_losses = []
        for step, pack in enumerate(train_dataloader):
            img = pack['img'].cuda()
            raw_img = pack['raw_img'].cuda()
            outputs = model(img, raw_img)
            trad_cam, guid_cam = outputs[0], outputs[1]
            optimizer.zero_grad()
            loss = loss_fn(trad_cam, guid_cam)
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            avg_meter.add({'loss': loss.item()})
            epoch_train_losses.append(loss.item())
            optimizer.step()

            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'imps:%.1f' % ((step + 1) * 32 / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        train_losses['loss'].append(loss.item())
        validate_final(model, val_dataloader)
        timer.reset_stage()
    plt.ioff()
    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/final_net_{path}.pth")
    torch.cuda.empty_cache()

    plt.figure()
    plt.plot(train_losses['loss'], label='Train Loss')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('E:/DWSLNet-main/dict/final_net_without_mul.png')
    plt.close()


def draw_cam():
    model = final_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/dict/final_net.pth'))
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/label_1.txt')
    dataloader = DataLoader(dataset, shuffle=False, num_workers=8, pin_memory=True)
    with torch.no_grad():
        model.cuda()
        for iter, pack in enumerate(dataloader):
            img_name = pack['name']
            label = pack['label']
            size = pack['size']
            raw_img = pack['raw_img'].cuda()
            up_size = imutils.get_strided_up_size(size, 16)
            img = pack['img'].cuda()
            outputs = model(img, raw_img)
            trad_cam, guid_cam = outputs[3], outputs[1]
            if trad_cam.shape[-2:] != up_size:
                cam1 = F.interpolate(trad_cam, up_size, mode='bilinear', align_corners=False)
            else:
                cam1 = trad_cam
            if guid_cam.shape[-2:] != up_size:
                cam2 = F.interpolate(guid_cam, up_size, mode='bilinear', align_corners=False)
            else:
                cam2 = guid_cam
            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name[0])
            cam_dict = {
                'trad_cam': cam1.cpu().detach().numpy(),
                'guid_cam': cam2.cpu().detach().numpy()
            }
            save_path = f"E:/DWSLNet-main/result/cam/{img_name}_raw_and_final"
            np.savez(save_path, **cam_dict)

            if iter % (len(dataset) // 20) == 0:
                print('%d ' % ((5 * iter + 1) // (len(dataset) // 20)), end='')


import cv2


def visualize_cam_heatmap(cam_data):
    """
    直接显示CAM数据的热力图

    参数:
        cam_data (numpy.ndarray or torch.Tensor): CAM数据数组
    """
    # 1. 将输入转换为NumPy数组
    if isinstance(cam_data, torch.Tensor):
        cam_data = cam_data.cpu().detach().numpy()  # Convert PyTorch tensor to NumPy
    elif not isinstance(cam_data, np.ndarray):
        raise ValueError("cam_data must be a NumPy array or PyTorch tensor")

    # 2. 处理CAM数据维度
    if cam_data.ndim == 4:
        cam_data = cam_data[0, 0]  # 从[1, 1, H, W]转为[H, W]
    elif cam_data.ndim != 2:
        raise ValueError("CAM数据应为2D数组或4D数组（[1, 1, H, W]）")

    # 3. 归一化CAM数据
    cam_norm = cv2.normalize(cam_data, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 4. 创建热力图 (使用JET色彩映射)
    heatmap = cv2.applyColorMap(cam_norm, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # 5. 创建可视化
    plt.figure(figsize=(8, 6))
    plt.imshow(heatmap_rgb)
    plt.title('CAM Heatmap')
    plt.axis('off')  # 关闭坐标轴

    # 6. 添加颜色条
    plt.colorbar(label='Intensity')

    # 7. 保存和显示
    output_path = "cam_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved heatmap to: {output_path}")
    plt.show()


def visual_stage_cams():
    from net.CBAM_resnet import visualize_heatmaps
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF("E:/DWSLNet-main/voc12/label_1.txt")
    sample = dataset[227]
    img_name = sample['name']
    # model = final_net()
    model = Base_net()
    # model.load_state_dict(torch.load('E:/DWSLNet-main/dict/final_net.pth'), strict=False)
    model.load_state_dict(torch.load('E:/DWSLNet-main/dict/backbone.pth'), strict=False)
    res = model(sample['img'].unsqueeze(0), sample['raw_img'].unsqueeze(0))
    # trad_cam = res[2]
    # new_cam = res[3]
    cam = res[8]
    # visualize_heatmaps(trad_cam, new_cam)
    visualize_cam_heatmap(cam)
    cam_it = cam.cpu().detach().numpy()
    img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name)
    save_path = f"E:/DWSLNet-main/result/cam/{img_name}_opt.npy"
    np.save(save_path, cam_it)


def visualize_all_list(img_raw_list):
    num_images = len(img_raw_list)
    fig, axes = plt.subplots(num_images, )


"""
if __name__ == '__main__':
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF("E:/DWSLNet-main/voc12/label_1.txt")
    sample = dataset[227]
    img_name=sample['name']
    img_name=voc12.datasetloader.mapper_path_to_img_dict_based(img_name)
    cam_data1=np.load(f"E:/DWSLNet-main/result/cam/{img_name}_raw_and_final.npz")
    trad_cam=cam_data1['trad_cam']
    guid_cam=cam_data1['guid_cam']
    visualize_cam_heatmap(guid_cam)
    threshold=0.5
    guid_cam=guid_cam.squeeze()
    guid_cam[guid_cam<threshold]=0
    plt.figure(figsize=(8, 6))
    plt.imshow(guid_cam, cmap='jet', interpolation='nearest')
    plt.colorbar(label='Activation Intensity')
    plt.title(f'CAM with Threshold {threshold}')
    plt.axis('off')  # 关闭坐标轴
    plt.show()
"""

from skimage.filters import threshold_otsu
import voc12.datasetloader


def crop_to_patches(image_tensor, patch_size=256, save_dir=None, base_name="patch"):
    """
    将多光谱图像裁剪为 256x256 的小图
    参数：
        image_tensor: 输入张量，形状 (C, H, W)，例如 (10, H, W)
        patch_size: 小图大小，默认 256
        save_dir: 保存目录（可选），若提供则保存为 .npy 文件
        base_name: 保存文件名的前缀
    返回：
        patches: 包含所有裁剪小图的列表，每个小图形状为 (C, patch_size, patch_size)
    """
    # 确保输入是张量
    if not isinstance(image_tensor, torch.Tensor):
        image_tensor = torch.tensor(image_tensor, dtype=torch.float32)

    # 获取输入形状
    channels, height, width = image_tensor.shape
    assert channels == 10, f"Expected 10 channels, got {channels}"

    # 计算可以裁剪的小图数量
    num_patches_h = height // patch_size
    num_patches_w = width // patch_size
    patches = []

    # 裁剪小图
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            # 提取 256x256 小图
            patch = image_tensor[:, i * patch_size:(i + 1) * patch_size, j * patch_size:(j + 1) * patch_size]
            patches.append(patch)

            # 保存小图（如果提供保存目录）
            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                patch_np = patch.cpu().detach().numpy()  # 转换为 NumPy
                save_path = os.path.join(save_dir, f"{base_name}_{i:03d}_{j:03d}.npy")
                np.save(save_path, patch_np)
                print(f"保存小图: {save_path}")

    # 处理边缘（可选：填充或裁剪剩余部分）
    # 如果需要处理边缘不足 256 的部分，可以添加以下代码
    if height % patch_size != 0 or width % patch_size != 0:
        print(f"警告: 图像大小 {height}x{width} 不能被 {patch_size} 整除，边缘部分未处理")
    return patches


def visualize_auto_heatmap(cam, cam2, raw_img=None, threshold=None, threshold2=None, use_otsu=False, percentile=90):
    """
    可视化 CAM 热力图，原始图像（4,3,2 波段），SWIR（第 10 波段），以及 model2 的 CAM
    参数：
        cam: 第一个模型的 CAM（例如 guid_cam）
        cam2: 第二个模型的 CAM（例如 trad_cam2）
        raw_img: 原始图像（可选，用于叠加显示）
        threshold: 第一个 CAM 的固定阈值（若为 None，则使用自适应阈值）
        threshold2: 第二个 CAM 的固定阈值（若为 None，则使用自适应阈值）
        use_otsu: 是否使用 Otsu 阈值方法
        percentile: 百分位数阈值（默认 90）
    返回：
        两个阈值处理后的 CAM 数据和对应的阈值
    """
    # 处理第一个 CAM（guid_cam）
    cam_np = cam if isinstance(cam, np.ndarray) else cam.cpu().detach().numpy()
    cam_np = cam_np.squeeze()
    if cam_np.ndim != 2:
        raise ValueError(f"Expected 2D array for CAM visualization, got shape {cam_np.shape}")
    cam_min, cam_max = cam_np.min(), cam_np.max()
    if cam_max > cam_min:
        cam_normalized = (cam_np - cam_min) / (cam_max - cam_min + 1e-8)
    else:
        cam_normalized = cam_np
    if threshold is None:
        if use_otsu:
            threshold = threshold_otsu(cam_normalized)
        else:
            threshold = np.percentile(cam_normalized, percentile)
    print(f"归一化 CAM 值范围: {cam_normalized.min()} - {cam_normalized.max()}")
    print(f"自适应阈值 (guid_cam, {'Otsu' if use_otsu else f'{percentile}th 百分位'}): {threshold}")
    cam_thresholded = np.copy(cam_normalized)
    cam_thresholded[cam_thresholded < threshold] = 0

    # 处理第二个 CAM（trad_cam2）
    cam2_np = cam2 if isinstance(cam2, np.ndarray) else cam2.cpu().detach().numpy()
    cam2_np = cam2_np.squeeze()
    if cam2_np.ndim != 2:
        raise ValueError(f"Expected 2D array for CAM2 visualization, got shape {cam2_np.shape}")
    cam2_min, cam2_max = cam2_np.min(), cam2_np.max()
    if cam2_max > cam2_min:
        cam2_normalized = (cam2_np - cam2_min) / (cam2_max - cam2_min + 1e-8)
    else:
        cam2_normalized = cam2_np
    if threshold2 is None:
        if use_otsu:
            threshold2 = threshold_otsu(cam2_normalized)
        else:
            threshold2 = np.percentile(cam2_normalized, percentile)
    print(f"归一化 CAM2 值范围: {cam2_normalized.min()} - {cam2_normalized.max()}")
    print(f"自适应阈值 (trad_cam2, {'Otsu' if use_otsu else f'{percentile}th 百分位'}): {threshold2}")
    cam2_thresholded = np.copy(cam2_normalized)
    cam2_thresholded[cam2_thresholded < threshold2] = 0

    # 处理原始图像
    rgb_img_np = None
    swir_img_np = None
    if raw_img is not None:
        raw_img_np = raw_img.cpu().detach().numpy().squeeze()
        if raw_img_np.ndim == 3:
            raw_img_np = raw_img_np.transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
        # 选择第 4,3,2 波段（索引 3,2,1）作为 RGB
        rgb_img_np = raw_img_np[..., [3, 2, 1]]
        rgb_img_np = (rgb_img_np - rgb_img_np.min()) / (rgb_img_np.max() - rgb_img_np.min() + 1e-8)
        # 选择第 10 波段（索引 9）作为 SWIR
        swir_img_np = raw_img_np[..., 9]
        swir_img_np = (swir_img_np - swir_img_np.min()) / (swir_img_np.max() - swir_img_np.min() + 1e-8)

    # 可视化
    plt.figure(figsize=(20, 5))

    # 子图 1：伪 RGB 图像（4,3,2 波段）
    plt.subplot(1, 4, 1)
    if rgb_img_np is not None:
        plt.imshow(rgb_img_np)
        plt.title('RGB (Bands 4,3,2)')
    else:
        plt.text(0.5, 0.5, 'No RGB Image', ha='center', va='center')
    plt.axis('off')

    # 子图 2：SWIR（第 10 波段）
    plt.subplot(1, 4, 2)
    if swir_img_np is not None:
        plt.imshow(swir_img_np, cmap='gray')
        plt.title('SWIR (Band 10)')
    else:
        plt.text(0.5, 0.5, 'No SWIR Image', ha='center', va='center')
    plt.axis('off')

    # 子图 3：guid_cam（叠加在 RGB 上）
    plt.subplot(1, 4, 3)
    if rgb_img_np is not None:
        plt.imshow(rgb_img_np)
        plt.imshow(cam_thresholded, cmap='jet', alpha=0.5, interpolation='nearest')
        plt.title(f'guid_cam with Threshold {threshold:.3f}')
    else:
        plt.imshow(cam_thresholded, cmap='jet', interpolation='nearest')
        plt.title(f'guid_cam with Threshold {threshold:.3f}')
    plt.colorbar(label='Activation Intensity')
    plt.axis('off')

    # 子图 4：trad_cam2（叠加在 RGB 上）
    plt.subplot(1, 4, 4)
    if rgb_img_np is not None:
        plt.imshow(rgb_img_np)
        plt.imshow(cam2_thresholded, cmap='jet', alpha=0.5, interpolation='nearest')
        plt.title(f'trad_cam2 with Threshold {threshold2:.3f}')
    else:
        plt.imshow(cam2_thresholded, cmap='jet', interpolation='nearest')
        plt.title(f'trad_cam2 with Threshold {threshold2:.3f}')
    plt.colorbar(label='Activation Intensity')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    return cam_thresholded, threshold, cam2_thresholded, threshold2


if __name__ == '__main__':
    import os
    import torch
    import numpy as np
    import glob
    import re
    import matplotlib.pyplot as plt
    import matplotlib
    import warnings

    # 设置 matplotlib 后端为 Agg（非交互式，适合保存图像）
    matplotlib.use('Agg', force=True)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    # 文件夹路径
    patches_dir = "E:/DWSLNet-main/voc12/patches2"
    save_dir = "E:/DWSLNet-main/cam"
    os.makedirs(save_dir, exist_ok=True)
    base_name = "testpatch2"

    # 获取所有小图文件
    patch_files = glob.glob(os.path.join(patches_dir, "patch_*.npy"))
    raw_patch_files = glob.glob(os.path.join(patches_dir, "raw_patch_*.npy"))

    # 确保文件数量匹配
    if len(patch_files) != len(raw_patch_files):
        print(f"错误: patch 文件数 ({len(patch_files)}) 与 raw_patch 文件数 ({len(raw_patch_files)}) 不匹配")
        exit()


    # 按行列索引排序
    def get_indices(filename):
        match = re.match(r".*patch_(\d{3})_(\d{3})\.npy", filename)
        if match:
            row, col = int(match.group(1)), int(match.group(2))
            return row, col
        return None


    patch_files = sorted(patch_files, key=get_indices)
    raw_patch_files = sorted(raw_patch_files, key=get_indices)

    # 打印文件信息
    print(f"找到 {len(patch_files)} 个 patch 文件")
    print(f"找到 {len(raw_patch_files)} 个 raw_patch 文件")
    print(f"第一个 patch 文件: {patch_files[0] if patch_files else '无'}")
    print(f"第一个 raw_patch 文件: {raw_patch_files[0] if raw_patch_files else '无'}")

    # 加载模型
    model = final_net()
    model.load_state_dict(torch.load("E:/DWSLNet-main/dict/final_net_without_swir.pth"), strict=False)
    model2 = Base_net()
    model2.load_state_dict(torch.load("E:/DWSLNet-main/dict/backbone.pth"), strict=False)

    # 按顺序处理所有小图
    for patch_file, raw_patch_file in zip(patch_files, raw_patch_files):
        # 提取行列索引
        indices = get_indices(patch_file)
        if indices is None:
            print(f"跳过无效文件: {patch_file}")
            continue
        row, col = indices
        patch_idx = row * (len(patch_files) // (row + 1)) + col  # 按行优先排序

        print(f"\n处理小图索引: {patch_idx} (行: {row}, 列: {col})")
        print(f"patch 文件: {patch_file}")
        print(f"raw_patch 文件: {raw_patch_file}")

        # 加载小图
        patch = torch.tensor(np.load(patch_file), dtype=torch.float32)
        raw_patch = torch.tensor(np.load(raw_patch_file), dtype=torch.float32)
        print(
            f"加载 patch 形状: {patch.shape}, 类型: {patch.dtype}, 范围: {patch.min().item():.2f} - {patch.max().item():.2f}")
        print(
            f"加载 raw_patch 形状: {raw_patch.shape}, 类型: {raw_patch.dtype}, 范围: {raw_patch.min().item():.2f} - {raw_patch.max().item():.2f}")

        # 处理小图并生成 CAM
        patch_input = patch.unsqueeze(0)
        raw_patch_input = raw_patch.unsqueeze(0)
        res = model(patch_input, raw_patch_input)
        res2 = model2(patch_input, raw_patch_input)
        trad_cam, guid_cam = res[3], res[1]
        trad_cam2 = res2[8]
        print(
            f"guid_cam 形状: {guid_cam.shape}, 类型: {guid_cam.dtype}, 范围: {guid_cam.min().item():.2f} - {guid_cam.max().item():.2f}")
        print(
            f"trad_cam2 形状: {trad_cam2.shape}, 类型: {trad_cam2.dtype}, 范围: {trad_cam2.min().item():.2f} - {trad_cam2.max().item():.2f}")

        # 自适应阈值并可视化
        use_otsu = True
        cam_thresholded, threshold, cam2_thresholded, threshold2 = visualize_auto_heatmap(
            guid_cam, trad_cam2, raw_img=raw_patch_input, threshold=None, threshold2=None, use_otsu=use_otsu
        )
        print(f"cam_thresholded 范围: {cam_thresholded.min():.2f} - {cam_thresholded.max():.2f}")
        print(f"cam2_thresholded 范围: {cam2_thresholded.min():.2f} - {cam2_thresholded.max():.2f}")

        # 保存阈值处理后的 CAM
        save_path = os.path.join(save_dir, f"{base_name}_patch_{row:03d}_{col:03d}_guid_thresholded.npy")
        save_path2 = os.path.join(save_dir, f"{base_name}_patch_{row:03d}_{col:03d}_trad_thresholded.npy")
        print(f"保存 guid_cam 路径: {save_path}")
        print(f"保存 trad_cam2 路径: {save_path2}")
        np.save(save_path, cam_thresholded)
        np.save(save_path2, cam2_thresholded)

        # 保存可视化图像（先保存再显示）
        save_png_path = os.path.join(save_dir, f"{base_name}_patch_{row:03d}_{col:03d}_visualization.png")
        plt.savefig(save_png_path, bbox_inches="tight", dpi=300)
        print(f"保存可视化图像: {save_png_path}")

        # 保存伪 RGB 和 SWIR 单独图像以调试
        raw_img_np = raw_patch_input.cpu().detach().numpy().squeeze().transpose(1, 2, 0)
        rgb_img_np = raw_img_np[..., [3, 2, 1]]
        if rgb_img_np.max() > rgb_img_np.min():
            rgb_img_np = (rgb_img_np - rgb_img_np.min()) / (rgb_img_np.max() - rgb_img_np.min() + 1e-8)
        else:
            rgb_img_np = np.zeros_like(rgb_img_np)
            print("警告: 伪 RGB 图像值恒定，无法归一化")
        swir_img_np = raw_img_np[..., 9]
        if swir_img_np.max() > swir_img_np.min():
            swir_img_np = (swir_img_np - swir_img_np.min()) / (swir_img_np.max() - swir_img_np.min() + 1e-8)
        else:
            swir_img_np = np.zeros_like(swir_img_np)
            print("警告: SWIR 图像值恒定，无法归一化")
        plt.imsave(os.path.join(save_dir, f"{base_name}_patch_{row:03d}_{col:03d}_rgb.png"), rgb_img_np)
        plt.imsave(os.path.join(save_dir, f"{base_name}_patch_{row:03d}_{col:03d}_swir.png"), swir_img_np, cmap='gray')
        print(f"保存伪 RGB 图像: {base_name}_patch_{row:03d}_{col:03d}_rgb.png")
        print(f"保存 SWIR 图像: {base_name}_patch_{row:03d}_{col:03d}_swir.png")

        # 显示图像以验证
        plt.show()
        plt.close()

"""
if __name__ == '__main__':
    # 加载数据集
    from voc12.datasetloader import TorchvisionNormalize10Bands,read_multispectral_image

    img_path=f"E:/mapper/loc22patch/testpatch2.tif"
    img=np.asarray(read_multispectral_image(img_path))
    img=np.transpose(img,(2,0,1))
    raw_img=img.copy()
    img=TorchvisionNormalize10Bands()(img)
    patch_size=256
    save_dir="E:/DWSLNet-main/voc12/patches2"
    patches=crop_to_patches(img,save_dir=save_dir,patch_size=patch_size)

    raw_patches=crop_to_patches(raw_img,save_dir=save_dir,patch_size=patch_size,base_name="raw_patch")
"""
