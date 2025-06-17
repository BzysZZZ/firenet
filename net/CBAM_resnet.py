import torch.nn as nn
import torch.nn.functional as F
from misc import torchutils
from net import resnet50
import voc12.datasetloader
import torch
from torch.utils.data import DataLoader
from misc import pyutils, torchutils, imutils
from apex import amp
import argparse
import numpy as np
import matplotlib.pyplot as plt
from .loss_function import LossFunction, BCEDiceLoss,FireNetLoss
from copy import deepcopy
from torchvision.transforms import Resize

train_losses = {'loss1': [], 'losscps': []}
val_losses = {'loss': [], 'loss1': [], 'losscps': []}


def validate(model, data_loader):
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter('loss1', 'loss_cps')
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
            # loss1 = nn.BCEWithLogitsLoss()(logits, label)

            weights=[model.w_1,model.w_2,model.w_3,model.w_4,model.w_5]
            # loss_cps = LossFunction()(trad_cam, guid_cam)
            loss_cps=FireNetLoss()(trad_cam,guid_cam,weights,model.trainable_weight)
            loss = loss_cps

            val_loss_meter.add({'loss': loss.item()})
            val_loss_meter.add({'loss1': loss1.item()})
            val_loss_meter.add({'loss_cps': loss_cps.item()})

    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    val_losses['loss1'].append(val_loss_meter.pop('loss1'))
    val_losses['losscps'].append(val_loss_meter.pop('loss_cps'))

    print('loss: %.4f' % val_losses['loss'][-1])
    print('loss1: %.4f' % val_losses['loss1'][-1])
    print('loss_cps: %.4f' % val_losses['losscps'][-1])
    return


class fire_Net(nn.Module):
    def __init__(self, stride=16):
        super(fire_Net, self).__init__()
        self.w_1 = None
        self.w_2=None
        self.w_3=None
        self.w_4=None
        self.w_5=None
        self.trainable_weight = nn.Parameter(torch.tensor([0.2, 0.2, 0.2, 0.2, 0.2]))
        stats = np.load('E:/DWSLNet-main/multispectral_stats.npz')
        self.min_values = torch.tensor([
            float(stats['min_swir']), float(stats['min_ndvi']), float(stats['min_nbr']), float(stats['min_afri']),
            float(stats['min_bai'])
        ], dtype=torch.float32)
        self.max_values = torch.tensor([
            float(stats['max_swir']), float(stats['max_ndvi']), float(stats['max_nbr']), float(stats['max_afri']),
            float(stats['max_bai'])
        ], dtype=torch.float32)

        self.stage_features = []
        self.weights = []
        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        else:
            self.resnet50 = resnet50.resnet50(pretrained=False, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        self.path1_1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.path1_2 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.path1_3 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.path1_4 = deepcopy(self.path1_3)
        self.path2_1 = deepcopy(self.path1_1)
        self.path2_2 = deepcopy(self.path1_2)
        self.path2_3 = deepcopy(self.path1_3)
        self.path2_4 = deepcopy(self.path1_4)
        self.path3_1 = deepcopy(self.path1_1)
        self.path3_2 = deepcopy(self.path1_2)
        self.path3_3 = deepcopy(self.path1_3)
        self.path3_4 = deepcopy(self.path1_4)
        self.path4_1 = deepcopy(self.path1_1)
        self.path4_2 = deepcopy(self.path1_2)
        self.path4_3 = deepcopy(self.path1_3)
        self.path4_4 = deepcopy(self.path1_4)
        self.path5_1 = deepcopy(self.path1_1)
        self.path5_2 = deepcopy(self.path1_2)
        self.path5_3 = deepcopy(self.path1_3)
        self.path5_4 = deepcopy(self.path1_4)

        self.classifier1 = nn.Conv2d(256, 1, 1, bias=False)
        self.classifier2 = nn.Conv2d(512, 1, 1, bias=False)
        self.classifier3 = nn.Conv2d(1024, 1, 1, bias=False)
        self.classifier4 = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.paths = nn.ModuleList(
            [self.path1_1, self.path1_2, self.path1_3, self.path1_4, self.path2_1, self.path2_2, self.path2_3,
             self.path2_4, self.path3_1, self.path3_2, self.path3_3, self.path3_4, self.path4_1, self.path4_2,
             self.path4_3, self.path4_4, self.path5_1, self.path5_2, self.path5_3, self.path5_4])
        self.stage_classifiers = nn.ModuleList([self.classifier1, self.classifier2, self.classifier3, self.classifier4])

    def forward(self, x, y):
        self.stage_features = []
        weights_indices = self.generate_indice(y)
        w1 = weights_indices[:, 0, :, :].unsqueeze(1)
        w2 = weights_indices[:, 1, :, :].unsqueeze(1)
        w3 = weights_indices[:, 2, :, :].unsqueeze(1)
        w4 = weights_indices[:, 3, :, :].unsqueeze(1)
        w5 = weights_indices[:, 4, :, :].unsqueeze(1)
        w_1 = [self.path1_1(w1), self.path1_2(w1), self.path1_3(w1), self.path1_4(w1)]
        w_2 = [self.path2_1(w2), self.path2_2(w2), self.path2_3(w2), self.path2_4(w2)]
        w_3 = [self.path3_1(w3), self.path3_2(w3), self.path3_3(w3), self.path3_4(w3)]
        w_4 = [self.path4_1(w4), self.path4_2(w4), self.path4_3(w4), self.path4_4(w4)]
        w_5 = [self.path5_1(w5), self.path5_2(w5), self.path5_3(w5), self.path5_4(w5)]
        self.w_1 = [self.path1_1(w1), self.path1_2(w1), self.path1_3(w1), self.path1_4(w1)]
        self.w_2 = [self.path2_1(w2), self.path2_2(w2), self.path2_3(w2), self.path2_4(w2)]
        self.w_3 = [self.path3_1(w3), self.path3_2(w3), self.path3_3(w3), self.path3_4(w3)]
        self.w_4 = [self.path4_1(w4), self.path4_2(w4), self.path4_3(w4), self.path4_4(w4)]
        self.w_5 = [self.path5_1(w5), self.path5_2(w5), self.path5_3(w5), self.path5_4(w5)]

        # self.weights=self.weight_generator(weights_indices)
        # self.weights = [self.branch1(weights_indices), self.branch2(weights_indices), self.branch3(weights_indices),
        #                self.branch4(weights_indices)]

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

        # 1.只使用第四个特征图做cam ############
        # traditional_cam = F.conv2d(x, self.classifier4.weight)
        # traditional_cam = F.relu(traditional_cam)
        # target_size = (256, 256)
        # traditional_cam = F.interpolate(traditional_cam, target_size, mode='bilinear', align_corners=False)
        ####################################

        # 2.可视化四个特征图
        # traditional_cam=self.generate_stage_cams()

        traditional_cam = self.generate_mean_cam()

        x = torchutils.gap2d(x, keepdims=True)
        x4 = self.classifier4(x)

        guided_cams = [
            self.generate_cam(w_i)
            for w_i in [w_1, w_2, w_3, w_4, w_5]
        ]
        normalized_weights = torch.softmax(self.trainable_weight, dim=0)
        fused_cam = sum(w * cam for w, cam in zip(normalized_weights, guided_cams))
        stage_cams=self.generate_stage_cams()

        # guided_cam=self.generate_guided_cam(weights_indices)
        # traditional_cam2=self.generate_stage_cams()

        return x1, x2, x3, x4, traditional_cam, fused_cam,stage_cams

    def train(self, mode=True):
        super().train(mode)
        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return list(self.backbone.parameters()), list(self.stage_classifiers.parameters()), list(
            [self.trainable_weight]), list(self.paths.parameters())

    def generate_stage_cams(self):
        target_size = (256, 256)
        stages = []
        for i, (feat, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(feat, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stages.append(cam)
        return stages

    def generate_mean_cam(self):
        target_size = (256, 256)
        # 1. 先归一化每个stage的CAM
        normalized_cams = []
        for i, (feat, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(feat, classifier.weight)

            # 归一化当前stage的CAM
            min_val = cam.min()
            max_val = cam.max()
            norm_cam = (cam - min_val) / (max_val - min_val + 1e-8)

            if norm_cam.shape[-2:] != target_size:
                norm_cam = F.interpolate(norm_cam, size=target_size, mode='bilinear')

            normalized_cams.append(norm_cam)

        # 2. 对归一化后的CAM取平均
        stacked_norm_cams = torch.stack(normalized_cams, dim=0)
        mean_cam = torch.mean(stacked_norm_cams, dim=0)
        mean_cam = F.relu(mean_cam)

        return mean_cam

    def generate_indice(self, x):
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

        indices = torch.stack([x_swir, x_ndvi, x_nbr, x_afri, x_bai], dim=1)
        b, c, h, w = indices.shape

        """
        normalized = []
        for i in range(c):
            channel = indices[:, i, :, :]
            min_val = channel.view(b, -1).min(dim=1)[0].view(b, 1, 1)
            max_val = channel.view(b, -1).max(dim=1)[0].view(b, 1, 1)
            norm_channel = (channel - min_val) / (max_val - min_val + eps)
            normalized.append(norm_channel.unsqueeze(1))
        return torch.cat(normalized, dim=1)
        """
        min_values_expanded = self.min_values.view(1, c, 1, 1).to(indices.device)
        max_values_expanded = self.max_values.view(1, c, 1, 1).to(indices.device)
        normalized_indices = (indices - min_values_expanded) / (max_values_expanded - min_values_expanded + eps)

        normalized_indices[:, 1] = 1.0 - normalized_indices[:, 1]  # 对NDVI取反
        normalized_indices[:, 3] = 1.0 - normalized_indices[:, 3]  # 对AFRI取反
        return normalized_indices

    def generate_traditional_cam(self):
        stage_camss = []
        target_size = (256, 256)
        for i, (features, classifier) in enumerate(zip(self.stage_features, self.stage_classifiers)):
            cam = F.conv2d(features, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stage_camss.append(cam)

        stacked_cams = torch.stack(stage_camss, dim=2)
        fused_cam = torch.max(stacked_cams, dim=2)[0]
        fused_cam = F.relu(fused_cam)
        return fused_cam

    def generate_cam(self, weights):
        target_size = (256, 256)
        guided_cams = []

        for i, (feat, classifier, weight) in enumerate(zip(self.stage_features, self.stage_classifiers, weights)):
            feat = feat * weight
            cam = F.conv2d(feat, classifier.weight)

            min_val = cam.min()
            max_val = cam.max()
            norm_cam = (cam - min_val) / (max_val - min_val + 1e-8)

            if norm_cam.shape[-2:] != target_size:
                norm_cam = F.interpolate(norm_cam, size=target_size, mode='bilinear', align_corners=False)
            guided_cams.append(norm_cam)

        stacked_cams = torch.stack(guided_cams, dim=2)
        fused_cam = torch.mean(stacked_cams, dim=2)
        fused_cam = F.relu(fused_cam)
        return fused_cam


def train():
    global loss, loss_cps

    model = fire_Net()
    model.load_state_dict(torch.load(f'E:/DWSLNet-main/sess/fire_net.pth'))

    for stage in [model.backbone, model.stage_classifiers]:
        for params in stage.parameters():
            params.requires_grad = False
    # model.trainable_weight.requires_grad=False

    # for stage in model.paths:
    #    for params in stage.parameters():
    #        params.requires_grad = False
    # model.trainable_weight.requires_grad=False

    train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/train_mul_re.txt',
                                                                              root_path='voc12')
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=8, pin_memory=True,
                                  drop_last=True)
    val_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/val_mul_re.txt',
                                                                            root_path='voc12')
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=8, pin_memory=True,
                                drop_last=True)

    epoch = 150
    max_step = (len(train_dataset) // 32) * epoch
    param_group = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_group[0], 'lr': 0.0025, 'weight_decay': 1e-4},
        {'params': param_group[1], 'lr': 0.025, 'weight_decay': 1e-4},
        {'params': param_group[2], 'lr': 0.01, 'weight_decay': 0},  # trainable_weight
        {'params': param_group[3], 'lr': 0.03, 'weight_decay': 1e-4}  # paths (关键!)
    ], lr=0.0025, weight_decay=1e-4, max_step=max_step)
    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()

    loss_fn = FireNetLoss(lambda_edge=0.5, lambda_weight=0.1, lambda_diversity=0.05)
    for ep in range(epoch):
        print('Epoch %d/%d' % (ep + 1, epoch))
        epoch_train_losses = 0.0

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
            # loss1 = BCEDiceLoss()(logits, label)
            # loss1 = nn.BCEWithLogitsLoss(reduction='mean')(logits, label)
            # loss_cps = torch.mean(torch.abs(trad_cam - guid_cam))
            # loss=loss1+0.1*loss_cps
            # loss_cps = LossFunction()(trad_cam, guid_cam)
            weights=[model.w_1,model.w_2,model.w_3,model.w_4,model.w_5]
            loss_cps=loss_fn(trad_cam,guid_cam,weights,model.trainable_weight)
            loss = loss_cps
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()

            avg_meter.add({'losscps': loss.item()})
            epoch_train_losses+=loss.item()
            optimizer.step()

            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('losscps')),
                      'imps:%.1f' % ((step + 1) * 32 / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[-1]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        print(f"Epoch {ep+ 1}/{epoch}, Average Total Loss: {epoch_train_losses / len(train_dataloader):.4f}")
        # train_losses['loss1'].append(loss.item())
        train_losses['losscps'].append(loss_cps.item())
        validate(model, val_dataloader)
        timer.reset_stage()
    torch.save(model.state_dict(), 'E:/DWSLNet-main/sess/fire_net_new_loss.pth')
    loss_fn.plot_loss_trends(epochs=epoch, save_name="loss_trends.png")
    # fire_net是原始文件
    # fire_net_guided_1是训练path之后的文件
    # fire_net_guided_2是修改loss之后训练的分支
    # fire_net_guided_3是归一化phy_cam之后的分支
    torch.cuda.empty_cache()

    plt.figure()
    # plt.plot(train_losses['loss1'], label='Train Loss1')
    plt.plot(train_losses['losscps'], label='Train LossCPS')
    # plt.plot(val_losses['loss'], label='Val Loss')
    # plt.plot(val_losses['loss1'], label='Val Loss1')
    plt.plot(val_losses['losscps'], label='Val Loss2')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('fire_net_new_loss.png')
    plt.close()


def draw_cam():
    model = fire_Net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/sess/fire_net_guided_3.pth'))
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/label_1.txt',
                                                                        root_path='voc12')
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
            trad_cam, guid_cam = outputs[4], outputs[5]

            cam1 = F.interpolate(trad_cam, up_size, mode='bilinear', align_corners=False)
            cam2 = F.interpolate(guid_cam, up_size, mode='bilinear', align_corners=False)
            # cam1/=F.adaptive_max_pool2d(cam1,(1,1))+1e-5
            # cam2/=F.adaptive_max_pool2d(cam2,(1,1))+1e-5
            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name[0])
            cam_dict = {
                'trad_cam': cam1.cpu().detach().numpy(),
                'guid_cam': cam2.cpu().detach().numpy()
            }
            save_path = f"E:/DWSLNet-main/result/cam/{img_name}_firenet_phy_guided3.npy"
            np.savez(save_path, **cam_dict)

            if iter % (len(dataset) // 20) == 0:
                print('%d ' % ((5 * iter + 1) // (len(dataset) // 20)), end='')


import seaborn as sns

# 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def visualize_heatmaps(tran_cams, tran_cam2=None, titles=None, save_path=None):
    """
    可视化热图：
    - 前四个分别归一化到[0,1]
    - 第五个为前四图的均值热图（归一化）
    - 第六个展示传入的tran_cam2（单独归一化）
    """
    # 确保至少有四个热图
    assert len(tran_cams) >= 4, "需传入至少4个热图张量"

    # 设置默认标题
    if titles is None:
        titles = [f"热图{i + 1}" for i in range(4)]
        titles.append("四图均值")
        titles.append("第六幅图")  # 添加第六幅图默认标题

    # 确保标题数量足够
    if len(titles) < 6:
        titles += ["第六幅图"]  # 补充缺失的标题

    # 创建2×3的画布
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    # 存储所有归一化后的热图数据（用于计算均值）
    normalized_data = []

    # 处理前四个热图（分别归一化）
    for i in range(4):
        cam = tran_cams[i]
        # 确保张量维度正确
        assert cam.dim() == 4 and cam.shape[:2] == (1, 1), \
            f"张量{i + 1}形状应为(1,1,256,256)，实际为{cam.shape}"

        # 分离梯度并转换为numpy
        data = cam[0, 0].detach().cpu().numpy()

        # 归一化到[0,1]
        min_val, max_val = np.min(data), np.max(data)
        normalized = (data - min_val) / (max_val - min_val + 1e-8)
        normalized_data.append(normalized)

        # 绘制热图（使用统一的颜色映射）
        sns.heatmap(normalized, ax=axes[i], cmap='jet',
                    cbar=False, square=True,
                    xticklabels=False, yticklabels=False)
        axes[i].set_title(titles[i], fontsize=14)

    # 计算均值热图（并归一化）
    mean_data = np.mean(np.array(normalized_data), axis=0)
    mean_min, mean_max = np.min(mean_data), np.max(mean_data)
    normalized_mean = (mean_data - mean_min) / (mean_max - mean_min + 1e-8)

    # 绘制均值热图
    sns.heatmap(normalized_mean, ax=axes[4], cmap='jet',
                cbar=True, square=True,
                xticklabels=False, yticklabels=False)
    axes[4].set_title(titles[4], fontsize=14)

    # 第六幅图：处理传入的tran_cam2
    if tran_cam2 is not None:
        # 确保张量维度正确
        assert tran_cam2.dim() == 4 and tran_cam2.shape[:2] == (1, 1), \
            f"第六幅图张量形状应为(1,1,256,256)，实际为{tran_cam2.shape}"

        # 分离梯度并转换为numpy
        data2 = tran_cam2[0, 0].detach().cpu().numpy()

        # 归一化到[0,1]
        min_val2, max_val2 = np.min(data2), np.max(data2)
        normalized2 = (data2 - min_val2) / (max_val2 - min_val2 + 1e-8)

        # 绘制第六幅热图
        sns.heatmap(normalized2, ax=axes[5], cmap='jet',
                    cbar=True, square=True,
                    xticklabels=False, yticklabels=False)
        axes[5].set_title(titles[5], fontsize=14)
    else:
        # 如果没有传入tran_cam2，则隐藏第六个子图
        axes[5].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"热图已保存至: {save_path}")
    else:
        plt.show()


def fun():
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('E:/DWSLNet-main/voc12/label_1.txt')
    sample = dataset[1409]
    model = fire_Net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/sess/fire_net_guided_1.pth'))
    res = model(sample['img'].unsqueeze(0), sample['raw_img'].unsqueeze(0))
    trad_cams = res[6]
    new_cam = res[4]

    visualize_heatmaps(trad_cams, new_cam)


if __name__ == '__main__':
    fun()