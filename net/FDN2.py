import torch.nn as nn
import torch.nn.functional as F
from net.resnet import resnet50
import voc12.datasetloader
import torch
import copy
import os
from torch.utils.data import DataLoader
from misc import pyutils, torchutils, imutils
from apex import amp
import numpy as np
import matplotlib.pyplot as plt
from net.loss_function2 import LossFunction, BCEDiceLoss

train_losses = {'loss1': [], 'loss_cps': [], 'loss': []}
val_losses = {'loss': [], 'loss1': [], 'loss_cps': []}

ABLATION_CONFIG = {
    'use_mean_cam': True,
    'use_phy': True,
    'use_cls_loss': True,
    'use_cam_loss': True,
    'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
    'cls_loss_weight': 1.0,
    'cam_loss_weight': 1.0,
}


def compute_total_loss(loss1, loss_cps):
    total_loss = 0.0

    if ABLATION_CONFIG['use_cls_loss']:
        total_loss = total_loss + ABLATION_CONFIG['cls_loss_weight'] * loss1

    if ABLATION_CONFIG['use_cam_loss']:
        total_loss = total_loss + ABLATION_CONFIG['cam_loss_weight'] * loss_cps

    if isinstance(total_loss, float):
        raise ValueError("At least one of use_cls_loss or use_cam_loss must be True.")

    return total_loss


def set_ablation_config(config_updates):
    global ABLATION_CONFIG
    new_config = copy.deepcopy(ABLATION_CONFIG)
    new_config.update(config_updates)
    ABLATION_CONFIG = new_config


def reset_loss_history():
    global train_losses, val_losses
    train_losses = {'loss1': [], 'loss_cps': [], 'loss': []}
    val_losses = {'loss': [], 'loss1': [], 'loss_cps': []}


class FDN_net(nn.Module):
    def __init__(self, stride=16, ablation_config=None):
        super(FDN_net, self).__init__()
        if ablation_config is None:
            ablation_config = ABLATION_CONFIG
        self.ablation_config = ablation_config
        self.stage_features = []
        stats = np.load('E:/DWSLNet-main/multispectral_stats.npz')
        """
        self.min_values = torch.tensor([
            float(stats['min_swir']), float(stats['min_ndvi']), float(stats['min_nbr']), float(stats['min_afri']),
            float(stats['min_bai'])
        ], dtype=torch.float32)
        self.max_values = torch.tensor([
            float(stats['max_swir']), float(stats['max_ndvi']), float(stats['max_nbr']), float(stats['max_afri']),
            float(stats['max_bai'])
        ], dtype=torch.float32)
        """
        self.available_index_stats = {
            'swir': (float(stats['min_swir']), float(stats['max_swir'])),
            'ndvi': (float(stats['min_ndvi']), float(stats['max_ndvi'])),
            'nbr': (float(stats['min_nbr']), float(stats['max_nbr'])),
            'afri': (float(stats['min_afri']), float(stats['max_afri']))
        }
        self.index_names = list(self.ablation_config.get('use_indices', ['swir', 'ndvi', 'nbr', 'afri']))
        self.min_values = torch.tensor(
            [self.available_index_stats[name][0] for name in self.index_names],
            dtype=torch.float32
        )
        self.max_values = torch.tensor(
            [self.available_index_stats[name][1] for name in self.index_names],
            dtype=torch.float32
        )

        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        else:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )

        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        # TODO:测试网络增加复杂度
        self.fc = nn.Conv2d(len(self.index_names), 1, kernel_size=1, bias=False)
        """
        self.fc=nn.Sequential(
            nn.Conv2d(4,16,kernel_size=1,bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16,1,kernel_size=1,bias=False),
            nn.Sigmoid()
        )
        """

        self.classifier1 = nn.Conv2d(256, 1, 1, bias=False)
        self.classifier2 = nn.Conv2d(512, 1, 1, bias=False)
        self.classifier3 = nn.Conv2d(1024, 1, 1, bias=False)
        self.classifier4 = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.stage_classifiers = nn.ModuleList([self.classifier1, self.classifier2, self.classifier3, self.classifier4])

    def forward(self, x, y):
        self.stage_features = []
        x = self.stage1(x)
        self.stage_features.append(x)
        x1 = torchutils.gap2d(x, keepdims=True)
        x1 = self.classifier1(x1)

        x = self.stage2(x)
        self.stage_features.append(x)
        x2 = torchutils.gap2d(x, keepdims=True)
        x2 = self.classifier2(x2)

        x = self.stage3(x)
        self.stage_features.append(x)
        x3 = torchutils.gap2d(x, keepdims=True)
        x3 = self.classifier3(x3)

        x = self.stage4(x)
        self.stage_features.append(x)

        target_size = (256, 256)
        traditional_cam = F.conv2d(x, self.classifier4.weight)
        traditional_cam = F.relu(traditional_cam)
        traditional_cam = F.interpolate(traditional_cam, target_size, mode='bilinear', align_corners=False)

        x4 = torchutils.gap2d(x, keepdims=True)
        x4 = self.classifier4(x4)

        traditional_cam = (traditional_cam - traditional_cam.amin(dim=(2, 3), keepdim=True)) / (
            traditional_cam.amax(dim=(2, 3), keepdim=True) - traditional_cam.amin(dim=(2, 3), keepdim=True) + 1e-8
        )

        if self.ablation_config['use_mean_cam']:
            base_cam = self.generate_mean_cam()
        else:
            base_cam = traditional_cam

        if self.ablation_config['use_phy']:
            phy_indices = self.generate_indices(y)
            phy_indices = F.conv2d(phy_indices, self.fc.weight)
            guided_cam = phy_indices * base_cam
            guided_cam = (guided_cam - guided_cam.amin(dim=(2, 3), keepdim=True)) / (
                guided_cam.amax(dim=(2, 3), keepdim=True) - guided_cam.amin(dim=(2, 3), keepdim=True) + 1e-8
            )
            guided_cam = guided_cam * base_cam.amax(dim=(2, 3), keepdim=True)
        else:
            guided_cam = base_cam

        stage_cams = self.generate_stage_cams()
        return x1, x2, x3, x4, base_cam, guided_cam, stage_cams

        # 1.指数融合
        phy_indices = self.generate_indices(y)

        # TODO:测试guided_cam转正值
        # normalized_indice = torch.sigmoid(self.fc.weight)
        phy_indices = F.conv2d(phy_indices, self.fc.weight)


        # 2.生成归一化后的average cam
        mean_cam = self.generate_mean_cam()
        # stage_cams = self.generate_stage_cams()

        # 3.指数相乘
        guided_cam = phy_indices * mean_cam

        # TODO:测试guided_cam转正值
        guided_cam=(guided_cam-guided_cam.min())/(guided_cam.max()-guided_cam.min()+1e-8)
        guided_cam=guided_cam*mean_cam.max()
        stage_cams=self.generate_stage_cams()

        return x1, x2, x3, x4, mean_cam, guided_cam,stage_cams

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
        stacked_norm_cams = torch.stack(normalized_cam, dim=0)
        mean_cam = torch.mean(stacked_norm_cams, dim=0)
        mean_cam = F.relu(mean_cam)
        return mean_cam

    def generate_indices(self, x):
        eps = 1e-6
        x_3 = x[:, 2, :, :]  # BLUE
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

        all_indices = {
            'swir': x_swir,
            'ndvi': x_ndvi,
            'nbr': x_nbr,
            'afri': x_afri,
        }
        indices = torch.stack([all_indices[name] for name in self.index_names], dim=1)
        b, c, h, w = indices.shape

        min_values_expanded = self.min_values.view(1, c, 1, 1).to(indices.device)
        max_values_expanded = self.max_values.view(1, c, 1, 1).to(indices.device)
        normalized_indices = (indices - min_values_expanded) / (max_values_expanded - min_values_expanded + eps)

        for idx, name in enumerate(self.index_names):
            if name in ['ndvi', 'afri']:
                normalized_indices[:, idx] = 1.0 - normalized_indices[:, idx]
        return normalized_indices

        # indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri, x_bai], dim=1)
        indices=torch.stack([x_swir,x_ndvi,x_nbr,x_afri],dim=1)
        b, c, h, w = indices.shape

        # 归一化使用预处理的最大最小统计量
        min_values_expanded = self.min_values.view(1, c, 1, 1).to(indices.device)
        max_values_expanded = self.max_values.view(1, c, 1, 1).to(indices.device)
        normalized_indices = (indices - min_values_expanded) / (max_values_expanded - min_values_expanded + eps)

        normalized_indices[:, 1] = 1.0 - normalized_indices[:, 1]  # 对NDVI取反
        normalized_indices[:, 3] = 1.0 - normalized_indices[:, 3]  # 对AFRI取反
        return normalized_indices

    def generate_stage_cams(self):
        target_size = (256, 256)
        stages = []
        for i, (feat, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(feat, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stages.append(cam)
        return stages

    def train(self, mode=True):
        super().train(mode)
        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return list(self.backbone.parameters()), list(self.stage_classifiers.parameters()), list(
            self.fc.parameters())


def train_net(experiment_name='default'):
    global loss, loss_cps, loss1
    reset_loss_history()
    model = FDN_net()
    checkpoint_path = 'E:/DWSLNet-main/sess/FDN_strain_phy.pth'
    pretrained_dict = torch.load(checkpoint_path, map_location='cpu')
    model_dict = model.state_dict()
    skipped_keys = []

    for k, v in pretrained_dict.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            model_dict[k] = v
        else:
            skipped_keys.append(k)

    model.load_state_dict(model_dict)
    if skipped_keys:
        print('Skipped keys:', skipped_keys)
    best_f1 = -1.0
    best_model_path = f'E:/DWSLNet-main/sess/{experiment_name}_best_f1.pth'
    last_model_path = f'E:/DWSLNet-main/sess/{experiment_name}_last.pth'

    for p in model.fc.parameters():
        p.requires_grad = ABLATION_CONFIG['use_phy']

    for p in model.backbone.parameters():
        p.requires_grad = True

    for p in model.stage_classifiers.parameters():
        p.requires_grad = True

    train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/train_mul_re.txt')
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=8, pin_memory=True,
                                  drop_last=True)

    val_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/val_mul_re.txt')
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=8, pin_memory=True,
                                drop_last=True)
    max_step = (len(train_dataset) // 32) * 80
    param_group = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_group[0], 'lr': 0.0025, 'weight_decay': 1e-4},
        {'params': param_group[1], 'lr': 0.025, 'weight_decay': 1e-4},
        {'params': param_group[2], 'lr': 0.005, 'weight_decay': 1e-4}
    ], lr=0.0025, weight_decay=1e-4, max_step=max_step)
    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()

    loss_fn = LossFunction(low_threshold=0.2, high_threshold=0.7)
    epoch = 30
    print('Running experiment: %s' % experiment_name)
    print('Ablation config: %s' % ABLATION_CONFIG)
    for ep in range(epoch):
        print('Epoch %d/%d' % (ep + 1, epoch))
        epoch_train_losses = []

        for step, pack in enumerate(train_dataloader):
            img = pack['img'].cuda()
            raw_img = pack['raw_img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            outputs = model(img, raw_img)

            logits = outputs[3]
            trad_cam, guid_cam = outputs[4], outputs[5]

            optimizer.zero_grad()
            logits = logits.squeeze()
            label = label.float().squeeze()
            loss1 = BCEDiceLoss()(logits, label)
            loss_cps = loss_fn(trad_cam, guid_cam)
            loss = compute_total_loss(loss1, loss_cps)
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            avg_meter.add({'loss': loss.item()})
            avg_meter.add({'loss1': loss1.item()})
            avg_meter.add({'loss_cps': loss_cps.item()})
            epoch_train_losses.append(loss.item())
            optimizer.step()

            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'loss1:%.4f' % (avg_meter.pop('loss1')),
                      'loss_cps:%.4f' % (avg_meter.pop('loss_cps')),
                      'imps:%.1f' % ((step + 1) * 32 / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[-1]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        train_losses['loss'].append(loss.item())
        train_losses['loss1'].append(loss1.item())
        train_losses['loss_cps'].append(loss_cps.item())
        loss_fn.end_epoch(ep + 1)
        val_metrics = validate(model, val_dataloader)
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            torch.save(model.state_dict(), best_model_path)
            print('Saved best model: %s, best_f1: %.4f' % (best_model_path, best_f1))
        timer.reset_stage()
    torch.save(model.state_dict(), last_model_path)
    print('Saved last model: %s' % last_model_path)
    torch.cuda.empty_cache()

    loss_fn.plot_epoch_losses(save_path='FDN_loss.png')
    loss_fn.get_epoch_statistics()
    plt.figure()
    # plt.plot(train_losses['loss1'], label='Train Loss1')
    plt.plot(train_losses['loss_cps'], label='Train LossCPS')
    # plt.plot(val_losses['loss1'], label='Val Loss1')
    plt.plot(val_losses['loss_cps'], label='Val LossCPS')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('FDN_strain_phy.png')
    plt.close()


def validate(model, data_loader):
    criterion = LossFunction(low_threshold=0.2, high_threshold=0.7)
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter('loss', 'loss_cps', 'loss1')
    tp = 0
    fp = 0
    fn = 0
    tn = 0
    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img']
            raw_img = pack['raw_img'].cuda()
            img = img.cuda()
            label = pack['label'].cuda(non_blocking=True)
            outputs = model(img, raw_img)
            logits = outputs[3]
            logits = logits.squeeze()
            label = label.float().squeeze()
            trad_cam, guid_cam = outputs[4], outputs[5]
            loss1 = BCEDiceLoss()(logits, label)

            loss_cps = criterion(trad_cam, guid_cam)
            loss = compute_total_loss(loss1, loss_cps)

            val_loss_meter.add({'loss': loss.item()})
            val_loss_meter.add({'loss1': loss1.item()})
            val_loss_meter.add({'loss_cps': loss_cps.item()})

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            labels = label.float()

            tp += ((preds == 1) & (labels == 1)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()
            tn += ((preds == 0) & (labels == 0)).sum().item()

    model.train()
    avg_loss = val_loss_meter.pop('loss')
    avg_loss1 = val_loss_meter.pop('loss1')
    avg_loss_cps = val_loss_meter.pop('loss_cps')
    val_losses['loss'].append(avg_loss)
    val_losses['loss1'].append(avg_loss1)
    val_losses['loss_cps'].append(avg_loss_cps)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    print('loss: %.4f' % val_losses['loss'][-1])
    print('loss1: %.4f' % val_losses['loss1'][-1])
    print('loss_cps: %.4f' % val_losses['loss_cps'][-1])
    print('acc: %.4f' % acc)
    print('precision: %.4f' % precision)
    print('recall: %.4f' % recall)
    print('f1: %.4f' % f1)
    return {
        'loss': avg_loss,
        'loss1': avg_loss1,
        'loss_cps': avg_loss_cps,
        'acc': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def multispectral_to_rgb(raw_img_tensor):
    raw_img = raw_img_tensor.detach().cpu().numpy()
    if raw_img.ndim == 4:
        raw_img = raw_img[0]

    r = raw_img[4 - 1]
    g = raw_img[3 - 1]
    b = raw_img[2 - 1]

    def norm_to_uint8(x):
        x = x.astype(np.float32)
        x = (x - x.min()) / (x.max() - x.min() + 1e-6)
        x = (x * 255).clip(0, 255)
        return x.astype(np.uint8)

    rgb = np.stack([norm_to_uint8(r), norm_to_uint8(g), norm_to_uint8(b)], axis=-1)
    return rgb


def draw_cam(show_count=1):
    experiment_list = [
        (
            'fdn_full',
            {
                'use_mean_cam': True,
                'use_phy': True,
                'use_cls_loss': True,
                'use_cam_loss': True,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_no_phy',
            {
                'use_mean_cam': True,
                'use_phy': False,
                'use_cls_loss': True,
                'use_cam_loss': True,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_no_mean_cam',
            {
                'use_mean_cam': False,
                'use_phy': True,
                'use_cls_loss': True,
                'use_cam_loss': True,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_cls_only',
            {
                'use_mean_cam': True,
                'use_phy': True,
                'use_cls_loss': True,
                'use_cam_loss': False,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_cam_only',
            {
                'use_mean_cam': True,
                'use_phy': True,
                'use_cls_loss': False,
                'use_cam_loss': True,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_swir_nbr',
            {
                'use_mean_cam': True,
                'use_phy': True,
                'use_cls_loss': True,
                'use_cam_loss': True,
                'use_indices': ['swir', 'nbr'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
    ]

    loaded_models = []
    for experiment_name, config in experiment_list:
        checkpoint_path = f'E:/DWSLNet-main/sess/{experiment_name}_best_f1.pth'
        if not os.path.exists(checkpoint_path):
            print('Skip %s, checkpoint not found: %s' % (experiment_name, checkpoint_path))
            continue

        model = FDN_net(ablation_config=config)
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
        model.cuda()
        model.eval()
        loaded_models.append((experiment_name, model))

    if len(loaded_models) == 0:
        raise FileNotFoundError('No ablation checkpoint found in E:/DWSLNet-main/sess/')

    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/files2.txt')
    dataloader = DataLoader(dataset, shuffle=False, num_workers=8, pin_memory=True)

    with torch.no_grad():
        shown = 0
        for iter, pack in enumerate(dataloader):
            img_name = pack['name']
            size = pack['size']
            raw_img = pack['raw_img'].cuda()
            img = pack['img'].cuda()

            up_size = imutils.get_strided_up_size(size, 16)
            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name[0])
            rgb_img = multispectral_to_rgb(pack['raw_img'])

            all_cam_maps = []
            trad_cam_map = None
            for experiment_name, model in loaded_models:
                outputs = model(img, raw_img)
                trad_cam, guid_cam = outputs[4], outputs[5]
                trad_cam = F.interpolate(trad_cam, up_size, mode='bilinear', align_corners=False)
                guid_cam = F.interpolate(guid_cam, up_size, mode='bilinear', align_corners=False)

                if trad_cam_map is None:
                    trad_cam_map = trad_cam[0, 0].detach().cpu().numpy()
                all_cam_maps.append((experiment_name, guid_cam[0, 0].detach().cpu().numpy()))

            total_panels = 2 + len(all_cam_maps)
            fig, axes = plt.subplots(1, total_panels, figsize=(5 * total_panels, 5))
            fig.suptitle(img_name)

            axes[0].imshow(rgb_img)
            axes[0].set_title('RGB')
            axes[0].axis('off')

            axes[1].imshow(rgb_img)
            axes[1].imshow(trad_cam_map, cmap='jet', alpha=0.5)
            axes[1].set_title('Traditional CAM')
            axes[1].axis('off')

            for idx, (experiment_name, guid_cam_map) in enumerate(all_cam_maps, start=2):
                axes[idx].imshow(rgb_img)
                axes[idx].imshow(guid_cam_map, cmap='jet', alpha=0.5)
                axes[idx].set_title('%s\nGuided CAM' % experiment_name)
                axes[idx].axis('off')

            plt.tight_layout()
            plt.show()
            shown += 1

            if shown >= show_count:
                break

            if iter % (len(dataset) // 20) == 0:
                print('%d ' % ((5 * iter + 1) // (len(dataset) // 20)), end='')


def fun2():
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/label_1.txt')
    sample = dataset[1413]
    model = FDN_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/sess/FDN.pth'))
    res = model(sample['img'].unsqueeze(0), sample['raw_img'].unsqueeze(0))
    cam = res[5].squeeze()
    plot_distribution(cam)


def plot_distribution(tensor_2d, title="Tensor Distribution", figsize=(12, 5)):
    """绘制箱型图和直方图，全面展示数据分布"""
    # 展平数据
    data = tensor_2d.detach().cpu().numpy().flatten()

    # 创建子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # 1. 箱型图
    ax1.boxplot(data, patch_artist=True)
    ax1.set_title('Boxplot', fontsize=12)
    ax1.set_ylabel('Values', fontsize=10)

    # 2. 直方图
    ax2.hist(data, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.set_title('Histogram', fontsize=12)
    ax2.set_xlabel('Values', fontsize=10)
    ax2.set_ylabel('Frequency', fontsize=10)

    # 添加统计信息文本
    stats_text = f"avg: {np.mean(data):.4f}\n"
    stats_text += f"std: {np.std(data):.4f}\n"
    stats_text += f"min: {np.min(data):.4f}\n"
    stats_text += f"max: {np.max(data):.4f}\n"
    stats_text += f"mid: {np.median(data):.4f}"

    plt.figtext(0.01, 0.01, stats_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.8))

    plt.tight_layout()


def fun3():
    from CBAM_resnet import visualize_heatmaps
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/label_1.txt')
    sample = dataset[1409]
    model = FDN_net()
    # model.load_state_dict(torch.load('E:/DWSLNet-main/sess/FDN_strain_guided.pth'))
    model.load_state_dict(torch.load(f'E:/DWSLNet-main/sess/FDN.pth'))
    res = model(sample['img'].unsqueeze(0), sample['raw_img'].unsqueeze(0))
    trad_cams = res[6]
    new_cam = res[5]
    visualize_heatmaps(trad_cams, new_cam)


def run_ablation_experiments():
    experiment_list = [
        (
            'fdn_step1_base',
            {
                'use_mean_cam': False,
                'use_phy': False,
                'use_cls_loss': True,
                'use_cam_loss': False,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_step2_mean_cam',
            {
                'use_mean_cam': True,
                'use_phy': False,
                'use_cls_loss': True,
                'use_cam_loss': False,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_step3_phy',
            {
                'use_mean_cam': True,
                'use_phy': True,
                'use_cls_loss': True,
                'use_cam_loss': False,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_step4_full',
            {
                'use_mean_cam': True,
                'use_phy': True,
                'use_cls_loss': True,
                'use_cam_loss': True,
                'use_indices': ['swir', 'ndvi', 'nbr', 'afri'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
        (
            'fdn_step5_swir_nbr',
            {
                'use_mean_cam': True,
                'use_phy': True,
                'use_cls_loss': True,
                'use_cam_loss': True,
                'use_indices': ['swir', 'nbr'],
                'cls_loss_weight': 1.0,
                'cam_loss_weight': 1.0,
            }
        ),
    ]

    for experiment_name, config in experiment_list:
        print('\n' + '=' * 30)
        print('Start experiment: %s' % experiment_name)
        print('=' * 30)
        try:
            set_ablation_config(config)
            train_net(experiment_name=experiment_name)
            print('Finished experiment: %s' % experiment_name)
        except Exception as e:
            print('Experiment failed: %s' % experiment_name)
            print('Error: %s' % str(e))
            continue


if __name__ == '__main__':
    run_ablation_experiments()

