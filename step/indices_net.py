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
from net.loss_function import LossFunction, BCEDiceLoss, threshold_guided_loss

train_losses = {'loss1': [], 'loss_cps': [], 'loss': []}
val_losses = {'loss': [], 'loss1': [], 'loss_cps': []}

"""
mode:
    1:使用另一种约束正值方法
    2:fc复杂化
    3:学习stage4_cam
    4:使用gap2d而不是classifier
"""

class Base_net(nn.Module):
    def __init__(self, stride=16):
        super(Base_net, self).__init__()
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

        self.classifier1 = nn.Conv2d(256, 1, 1, bias=False)
        self.classifier2 = nn.Conv2d(512, 1, 1, bias=False)
        self.classifier3 = nn.Conv2d(1024, 1, 1, bias=False)
        self.classifier4 = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.stage_classifiers = nn.ModuleList([self.classifier1, self.classifier2, self.classifier3, self.classifier4])

    def forward(self, x, y):
        x = self.stage1(x)
        x1 = x.clone()
        x1 = torchutils.gap2d(x1, keepdims=True)
        x1 = self.classifier1(x1)

        x = self.stage2(x)
        x2 = x.clone()
        x2 = torchutils.gap2d(x2, keepdims=True)
        x2 = self.classifier2(x2)

        x = self.stage3(x)
        x3 = x.clone()
        x3 = torchutils.gap2d(x3, keepdims=True)
        x3 = self.classifier3(x3)

        x = self.stage4(x)
        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier4(x)

        return x1, x2, x3, x

    def train(self, mode=True):
        super().train(mode)
        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return list(self.backbone.parameters()), list(self.stage_classifiers.parameters())


class Five_Indices_net(Base_net):
    def __init__(self):
        super(Five_Indices_net, self).__init__()
        self.stage_features = []
        stats = np.load('E:/DWSLNet-main/multispectral_stats.npz')
        self.min_values = torch.tensor([
            float(stats['min_swir']), float(stats['min_ndvi']), float(stats['min_nbr']), float(stats['min_afri'])
        ], dtype=torch.float32)

        self.max_values = torch.tensor([
            float(stats['max_swir']), float(stats['max_ndvi']), float(stats['max_nbr']), float(stats['max_afri'])
        ], dtype=torch.float32)

        self.fc = nn.Conv2d(4, 1, 1, bias=False)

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
        x4 = torchutils.gap2d(x, keepdims=True)
        x4 = self.classifier4(x4)

        # 指数融合
        phy_indices = self.generate_indices(y)
        normalized_indices = torch.sigmoid(self.fc.weight)
        phy_indices = F.conv2d(phy_indices, normalized_indices)
        mean_cam = self.generate_mean_cam()
        guided_cam = phy_indices * mean_cam
        stage_cams = self.generate_stage_cams()
        traditional_cam=F.conv2d(x,self.classifier4.weight)
        traditional_cam=F.relu(traditional_cam)
        traditional_cam=F.interpolate(traditional_cam,target_size,mode='bilinear',align_corners=False)
        return x1, x2, x3, x4, mean_cam, guided_cam, stage_cams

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

        # indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri, x_bai], dim=1)
        indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri], dim=1)
        b, c, h, w = indices.shape

        # 归一化使用预处理的最大最小统计量
        min_values_expanded = self.min_values.view(1, c, 1, 1).to(indices.device)
        max_values_expanded = self.max_values.view(1, c, 1, 1).to(indices.device)
        normalized_indices = (indices - min_values_expanded) / (max_values_expanded - min_values_expanded + eps)

        normalized_indices[:, 1] = 1.0 - normalized_indices[:, 1]  # 对NDVI取反
        normalized_indices[:, 3] = 1.0 - normalized_indices[:, 3]  # 对AFRI取反
        return normalized_indices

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
        for i, (feat, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(feat, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stages.append(cam)
        return stages

    def trainable_parameters(self):
        return list(self.fc.parameters())


class positive_net(Base_net):
    def __init__(self, mode=1):
        self.mode = mode
        super(positive_net, self).__init__()
        self.stage_features = []
        stats = np.load('E:/DWSLNet-main/multispectral_stats.npz')
        self.min_values = torch.tensor([
            float(stats['min_swir']), float(stats['min_ndvi']), float(stats['min_nbr']), float(stats['min_afri']),
            float(stats['min_bai'])
        ], dtype=torch.float32)

        self.max_values = torch.tensor([
            float(stats['max_swir']), float(stats['max_ndvi']), float(stats['max_nbr']), float(stats['max_afri']),
            float(stats['max_bai'])
        ], dtype=torch.float32)

        if self.mode == 1:
            self.fc = nn.Conv2d(5, 1, kernel_size=1, bias=False)
        else:
            self.fc = nn.Sequential(
                nn.Conv2d(5, 16, kernel_size=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(),  # 使用 ReLU 确保非负输出
                nn.Conv2d(16, 8, kernel_size=1, bias=False),
                nn.BatchNorm2d(8),
                nn.ReLU(),
                nn.Conv2d(8, 1, kernel_size=1, bias=False),
                nn.Softplus()  # Softplus 进一步平滑确保正值
            )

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
        x4 = torchutils.gap2d(x, keepdims=True)
        x4 = self.classifier4(x4)

        # 指数融合
        phy_indices = self.generate_indices(y)
        normalized_indices = torch.sigmoid(self.fc.weight)
        phy_indices=F.conv2d(phy_indices,normalized_indices)
        # if self.mode == 1:
        #     phy_indices = F.conv2d(phy_indices, self.fc.weight)
        #else:
        #    phy_indices = self.fc(phy_indices)
        mean_cam = self.generate_mean_cam()
        guided_cam = phy_indices * mean_cam

        # if self.mode == 1:
        #     guided_cam = (guided_cam - guided_cam.min()) / (guided_cam.max() - guided_cam.min() + 1e-8)
        #     guided_cam = guided_cam * mean_cam.max()
        stage_cams = self.generate_stage_cams()
        return x1, x2, x3, x4, mean_cam, guided_cam, stage_cams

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

        # indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri, x_bai], dim=1)
        indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri, x_bai], dim=1)
        b, c, h, w = indices.shape

        # 归一化使用预处理的最大最小统计量
        min_values_expanded = self.min_values.view(1, c, 1, 1).to(indices.device)
        max_values_expanded = self.max_values.view(1, c, 1, 1).to(indices.device)
        normalized_indices = (indices - min_values_expanded) / (max_values_expanded - min_values_expanded + eps)

        normalized_indices[:, 1] = 1.0 - normalized_indices[:, 1]  # 对NDVI取反
        normalized_indices[:, 3] = 1.0 - normalized_indices[:, 3]  # 对AFRI取反
        return normalized_indices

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
        for i, (feat, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(feat, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stages.append(cam)
        return stages

    def trainable_parameters(self):
        return list(self.fc.parameters())


def train_net(mode=1, path="new"):
    global loss, loss_cps, loss1
    # model = positive_net(mode=mode)
    model=Five_Indices_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/sess/newly_Baseline.pth'), strict=False)

    # for p in model.fc.parameters():
    #     p.requires_grad = False

    for stage in [model.backbone, model.stage_classifiers]:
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
        {'params': param_group[0], 'lr': 0.0025 if mode == 1 else 0.005, 'weight_decay': 1e-4},
        # {'params': param_group[1], 'lr': 0.025, 'weight_decay': 1e-4},
        # {'params': param_group[2], 'lr': 0.005, 'weight_decay': 1e-4}
    ], lr=0.0025, weight_decay=1e-4, max_step=max_step)
    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()

    loss_fn = LossFunction()
    # loss_fn=BCEDiceLoss()
    for ep in range(epoch):
        print('Epoch %d/%d' % (ep + 1, epoch))
        epoch_train_losses = []

        for step, pack in enumerate(train_dataloader):
            img = pack['img'].cuda()
            raw_img = pack['raw_img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            label = label.float().squeeze()
            outputs = model(img, raw_img)
            """
            logits1,logits2,logits3,logits4 = outputs[0].squeeze(),outputs[1].squeeze(),outputs[2].squeeze(),outputs[3].squeeze()
            loss01=loss_fn(logits1,label)
            loss02=loss_fn(logits2,label)
            loss03=loss_fn(logits3,label)
            loss04=loss_fn(logits4,label)
            loss1=(loss02+loss04+loss03+loss01)/4.0
            """
            trad_cam, guid_cam = outputs[4], outputs[5]

            optimizer.zero_grad()
            loss_cps = loss_fn(trad_cam, guid_cam)
            loss = loss_cps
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
                      'lr: %.7f' % (optimizer.param_groups[-1]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        train_losses['loss'].append(loss.item())
        # train_losses['loss1'].append(loss1.item())
        train_losses['loss_cps'].append(loss_cps.item())
        # loss_fn.end_epoch(ep + 1)
        validate(model, val_dataloader)
        timer.reset_stage()
    plt.ioff()
    torch.save(model.state_dict(), f"E:/DWSLNet-main/sess/newly_positive_{path}.pth")
    torch.cuda.empty_cache()

    plt.figure()
    # plt.plot(train_losses['loss1'], label='Train Loss1')
    plt.plot(train_losses['loss_cps'], label='Train LossCPS')
    # plt.plot(val_losses['loss1'], label='Val Loss1')
    plt.plot(val_losses['loss_cps'], label='Val LossCPS')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('newly_baseline.png')
    plt.close()


def validate(model, data_loader):
    criterion = LossFunction()
    loss_fn = BCEDiceLoss()
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter('loss', 'loss_cps', 'loss1')
    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img']
            raw_img = pack['raw_img'].cuda()
            img = img.cuda()
            # label = pack['label'].cuda(non_blocking=True)
            outputs = model(img, raw_img)
            trad_cam, guid_cam = outputs[4], outputs[5]

            loss_cps = criterion(trad_cam, guid_cam)
            loss = loss_cps

            val_loss_meter.add({'loss': loss.item()})
            # val_loss_meter.add({'loss1': loss1.item()})
            val_loss_meter.add({'loss_cps': loss_cps.item()})

    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    # val_losses['loss1'].append(val_loss_meter.pop('loss1'))
    val_losses['loss_cps'].append(val_loss_meter.pop('loss_cps'))

    print('loss: %.4f' % val_losses['loss'][-1])
    # print('loss1: %.4f' % val_losses['loss1'][-1])
    print('loss_cps: %.4f' % val_losses['loss_cps'][-1])
    return


def visualize_stage_cams():
    from net.CBAM_resnet import visualize_heatmaps
    from net.fire_detecti_net import FDN_net
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/label_1.txt')
    sample = dataset[1410]
    model = Five_Indices_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/sess/FDN_without_BAI.pth'))
    res = model(sample['img'].unsqueeze(0), sample['raw_img'].unsqueeze(0))
    trad_cam = res[6]
    new_cam = res[5]
    visualize_heatmaps(trad_cam, new_cam)


if __name__ == '__main__':
    # 已验证四个分类器同时训练可以学到更好的效果,参见newly_five.pth
    # 调试另一种权重转正方法
    # train_net(path="learn_stage4")
    visualize_stage_cams()
    # train_net(mode=2,path="baseline")
    # 调试fc升级版
    # train_net(mode=2, path="plus")
