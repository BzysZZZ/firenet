import torch.nn as nn
import torch.nn.functional as F

from net.loss_function import BCEDiceLoss
from net.resnet import resnet50
import voc12.datasetloader
import torch
from torch.utils.data import DataLoader
from misc import pyutils, torchutils
from apex import amp
# from loss_function import LossFunction, BCEDiceLoss
from voc12 import resnet50_3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_losses = {'loss': [], 'loss_base': [], 'loss_diff': []}
train_losses = {'loss': [], 'loss_base': [], 'loss_diff': []}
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

        self.classifier = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])

    def forward(self, x):
        self.stage_features = []

        x = self.stage1(x)
        self.stage_features.append(x)

        x = self.stage2(x)
        self.stage_features.append(x)

        x = self.stage3(x)
        self.stage_features.append(x)

        x = self.stage4(x)
        self.stage_features.append(x)
        x=torchutils.gap2d(x,keepdims=True)
        x=self.classifier(x)

        cams=self.get_stage_cams()

        return x,cams

    def get_stage_cams(self):
        cams=[]
        for feat in self.stage_features:
            channel_weights = torchutils.gap2d(feat, keepdims=True)
            cam = torch.sum(feat * channel_weights, dim=1, keepdim=True)
            cam = F.relu(cam)

            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            cams.append(cam)

        return cams;

    def trainable_parameters(self):
        return list(self.backbone.parameters()) ,list(self.classifier.parameters())

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        channel_weight = self.sigmoid(out)
        return x * channel_weight


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        spatial_weight = self.conv(out)
        spatial_weight = self.sigmoid(spatial_weight)
        return x * spatial_weight


class fuse_block(nn.Module):
    def __init__(self, in_channels):
        super(fuse_block, self).__init__()
        self.ca1 = ChannelAttention(in_channels)
        self.sa1 = SpatialAttention()
        self.ca2 = ChannelAttention(in_channels)
        self.sa2 = SpatialAttention()
        self.in_channels = in_channels
        self.cat_conv1 = nn.Sequential(
            nn.Conv2d(2 * in_channels, in_channels, 1),
            nn.ReLU(inplace=True)
        )
        self.cat_conv1_2 = nn.Sequential(
            nn.Conv2d(in_channels, 2 * in_channels, 1),
            nn.ReLU(inplace=True)
        )
        self.cat_conv2 = nn.Sequential(
            nn.Conv2d(2 * in_channels, in_channels, 1),
            nn.ReLU(inplace=True)
        )
        self.cat_conv2_2 = nn.Sequential(
            nn.Conv2d(in_channels, 2 * in_channels, 1),
            nn.ReLU(inplace=True)
        )
        self.cat_conv3 = nn.Sequential(
            nn.Conv2d(2 * in_channels, in_channels, 1),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat1, feat2, cam1, cam2):
        ca_out1 = self.ca1(feat1)
        sa_out1 = self.sa1(feat1)
        ca_out2 = self.ca2(feat2)
        sa_out2 = self.sa2(feat2)

        cat_ca = torch.cat([ca_out1, ca_out2], dim=1)  # 256->512
        cat_conv_out1 = self.cat_conv1(cat_ca)  # 512->256
        cat_conv_out1 = self.cat_conv1_2(cat_conv_out1)  # 256->512
        feat1ch = cat_conv_out1[:, :self.in_channels, :, :]
        feat2ch = cat_conv_out1[:, self.in_channels:, :, :]

        cat_sa = torch.cat([sa_out1, sa_out2], dim=1)
        cat_conv_out2 = self.cat_conv2(cat_sa)
        cat_conv_out2 = self.cat_conv2_2(cat_conv_out2)
        feat1sp = cat_conv_out2[:, :self.in_channels, :, :]
        feat2sp = cat_conv_out2[:, self.in_channels:, :, :]

        feat1_w = feat1ch + feat1sp
        feat2_w = feat2ch + feat2sp

        cam1 = cam1 * feat2_w
        cam2 = cam2 * feat1_w
        cat_cam = torch.cat([cam1, cam2], dim=1)
        fused_features = self.cat_conv3(cat_cam)
        return fused_features


class fuse_net(nn.Module):
    def __init__(self, stride=16):
        super(fuse_net, self).__init__()
        self.stage_features1 = []
        self.stage_features2 = []
        self.fused_feats = []
        if stride == 16:
            self.resnet50_base = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1_base = nn.Sequential(
                self.resnet50_base.conv1, self.resnet50_base.bn1, self.resnet50_base.relu,
                self.resnet50_base.maxpool, self.resnet50_base.layer1
            )

            self.resnet50_diff = resnet50_3.resnet50_3(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1_diff = nn.Sequential(
                self.resnet50_diff.conv1, self.resnet50_diff.bn1, self.resnet50_diff.relu,
                self.resnet50_diff.maxpool, self.resnet50_diff.layer1
            )

        else:
            self.resnet50_base = resnet50.resnet50(
                pretrained=False, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2)
            )
            self.stage1_base = nn.Sequential(
                self.resnet50_base.conv1, self.resnet50_base.bn1, self.resnet50_base.relu,
                self.resnet50_base.maxpool, self.resnet50_base.layer1
            )

            self.resnet50_diff = resnet50_3.resnet50_3(
                pretrained=False, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2)
            )
            self.stage1_diff = nn.Sequential(
                self.resnet50_diff.conv1, self.resnet50_diff.bn1, self.resnet50_diff.relu,
                self.resnet50_diff.maxpool, self.resnet50_diff.layer1
            )
        self.stage2_base = nn.Sequential(self.resnet50_base.layer2)
        self.stage3_base = nn.Sequential(self.resnet50_base.layer3)
        # self.stage4_base = nn.Sequential(self.resnet50_base.layer4)
        self.classifier_st1_base = nn.Conv2d(256, 1, 1, bias=False)
        self.classifier_st2_base = nn.Conv2d(512, 1, 1, bias=False)
        self.classifier_st3_base = nn.Conv2d(1024, 1, 1, bias=False)
        # self.classifier_base = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone_base = nn.ModuleList([self.stage1_base, self.stage2_base, self.stage3_base])
        self.stage_classifiers = nn.ModuleList(
            [self.classifier_st1_base, self.classifier_st2_base, self.classifier_st3_base])

        self.stage2_diff = nn.Sequential(self.resnet50_diff.layer2)
        self.stage3_diff = nn.Sequential(self.resnet50_diff.layer3)
        # self.stage4_diff = nn.Sequential(self.resnet50_diff.layer4)
        self.classifier_diff = nn.Conv2d(1024, 1, 1, bias=False)
        self.backbone_diff = nn.ModuleList([self.stage1_diff, self.stage2_diff, self.stage3_diff])
        self.fuse_block1 = fuse_block(256)
        self.fuse_block2 = fuse_block(512)
        self.fuse_block3 = fuse_block(1024)
        self.fuse_blocks = nn.ModuleList([self.fuse_block1, self.fuse_block2, self.fuse_block3])

    def forward(self, x, y):
        self.stage_features1 = []
        self.stage_features2 = []
        self.fused_feats = []

        x = self.stage1_base(x)
        y = self.stage1_diff(y)

        self.stage_features1.append(x)
        self.stage_features2.append(y)

        cam1 = self.generate_stage_cam_base()
        cam2 = self.generate_stage_cam_diff()
        feat1 = self.stage_features1[-1]
        feat2 = self.stage_features2[-1]
        fused_feat = self.fuse_block1(feat1, feat2, cam1, cam2)
        self.fused_feats.append(fused_feat)
        x = fused_feat + x
        x1 = x.clone()
        x1 = torchutils.gap2d(x1, keepdims=True)
        x1 = self.classifier_st1_base(x1)

        x = self.stage2_base(x)
        y = self.stage2_diff(fused_feat + y)

        self.stage_features1.append(x)
        self.stage_features2.append(y)

        cam1 = self.generate_stage_cam_base()
        cam2 = self.generate_stage_cam_diff()
        feat1 = self.stage_features1[-1]
        feat2 = self.stage_features2[-1]
        fused_feat = self.fuse_block2(feat1, feat2, cam1, cam2)
        self.fused_feats.append(fused_feat)
        x = fused_feat + x
        x2 = x.clone()
        x2 = torchutils.gap2d(x2, keepdims=True)
        x2 = self.classifier_st2_base(x2)

        x = self.stage3_base(x)
        y = self.stage3_diff(y + fused_feat)

        self.stage_features1.append(x)
        self.stage_features2.append(y)

        cam1 = self.generate_stage_cam_base()
        cam2 = self.generate_stage_cam_diff()
        feat1 = self.stage_features1[-1]
        feat2 = self.stage_features2[-1]
        fused_feat = self.fuse_block3(feat1, feat2, cam1, cam2)
        self.fused_feats.append(fused_feat)
        x = fused_feat + x
        x3 = x.clone()
        x3 = torchutils.gap2d(x3, keepdims=True)
        x3 = self.classifier_st3_base(x3)
        y = fused_feat + y
        y = torchutils.gap2d(y, keepdims=True)
        y = self.classifier_diff(y)


        stage_cams1, stage_cams2 = self.get_stage_cams()

        return x1, x2, x3, y, stage_cams1, stage_cams2

    def trainable_parameters(self):
        return (list(self.backbone_base.parameters()),
                list(self.stage_classifiers.parameters()),
                list(self.backbone_diff.parameters()),
                self.classifier_diff.parameters(),
                list(self.fuse_blocks.parameters()))

    def generate_stage_cam_base(self):
        feature = self.stage_features1[-1]
        if len(self.stage_features1) == 1:
            classifier = self.classifier_st1_base
        elif len(self.stage_features1) == 2:
            classifier = self.classifier_st2_base
        elif len(self.stage_features1) == 3:
            classifier = self.classifier_st3_base
        else:
            raise ValueError(
                f"stage_features长度{len(self.stage_features1)}不符合预期"
            )
        cam = F.conv2d(feature, classifier.weight)
        return cam

    def generate_stage_cam_diff(self):
        feature = self.stage_features2[-1]
        channel_weights = torchutils.gap2d(feature, keepdims=True)
        cam = torch.sum(feature * channel_weights, dim=1, keepdim=True)
        cam = F.relu(cam)
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

    def get_stage_cams(self):
        stages1 = []
        stages2 = []

        all_classifiers = list(self.stage_classifiers)

        """
        for feat, fused_feat, classifier in zip(self.stage_features1, self.fused_feats, all_classifiers):
            feat = feat + fused_feat
            cam = F.conv2d(feat, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stages1.append(cam)
        """
        for feat,fused_feat in zip(self.stage_features1,self.fused_feats):
            feat=feat+fused_feat
            channel_weights=torchutils.gap2d(feat,keepdims=True)
            cam=torch.sum(feat*channel_weights,dim=1,keepdim=True)
            cam=F.relu(cam)
            if cam.shape[-2:]!=target_size:
                cam=F.interpolate(cam,size=target_size,mode='bilinear',align_corners=False)
            stages1.append(cam)

        for feat, fused_feat in zip(self.stage_features2, self.fused_feats):
            feat = feat + fused_feat
            channel_weights = torchutils.gap2d(feat, keepdims=True)
            cam = torch.sum(feat * channel_weights, dim=1, keepdim=True)
            cam = F.relu(cam)

            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stages2.append(cam)

        return stages1, stages2


def visualize_results(raw_img, raw_pre, stages1, stages2):
    """
    显示第10波段的 pre、post、diff 以及 Stage1/2 的中间 CAM 特征图
    参数:
        raw_img: 后时相原图，形状为 [C,H,W] 或 [1,C,H,W]
        raw_pre: 前时相原图，形状为 [C,H,W] 或 [1,C,H,W]
        stages1: list of 4 CAM 特征图
        stages2: list of 4 CAM 特征图
    """


    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return x

    def normalize_band(band):
        band = to_numpy(band)
        band = np.squeeze(band)
        band_min, band_max = np.min(band), np.max(band)
        return (band - band_min) / (band_max - band_min + 1e-5)

    # 处理图像格式 [C,H,W] or [1,C,H,W] -> [H,W,C]
    raw_img = to_numpy(raw_img)
    raw_pre = to_numpy(raw_pre)
    if raw_img.ndim == 4:
        raw_img = raw_img[0]
    if raw_pre.ndim == 4:
        raw_pre = raw_pre[0]

    raw_img = np.transpose(raw_img, (1, 2, 0))  # [H,W,C]
    raw_pre = np.transpose(raw_pre, (1, 2, 0))

    post_swir = normalize_band(raw_img[:, :, 9])  # 第10波段
    pre_swir = normalize_band(raw_pre[:, :, 9])
    diff_swir = np.abs(post_swir - pre_swir)

    fig, axs = plt.subplots(3, 4, figsize=(18, 12))

    # 第一行：SWIR图
    axs[0, 0].imshow(pre_swir, cmap='gray')
    axs[0, 0].set_title("Pre SWIR (band 10)")
    axs[0, 1].imshow(post_swir, cmap='gray')
    axs[0, 1].set_title("Post SWIR (band 10)")
    axs[0, 2].imshow(diff_swir, cmap='gray')
    axs[0, 2].set_title("Abs Diff SWIR")
    axs[0, 3].axis('off')

    # 第二行：Stage1
    for i in range(3):
        cam = normalize_band(stages1[i])
        axs[1, i].imshow(cam, cmap='jet')
        axs[1, i].set_title(f"Stage1 CAM {i + 1}")
        axs[1, i].axis('off')

    # avg_stage1 = np.mean([normalize_band(stages1[i]) for i in range(3)], axis=0)
    avg_stage1=normalize_band(stages1[0])*0.5+normalize_band(stages1[1])*0.3+normalize_band(stages1[2])*0.2
    axs[1, 3].imshow(avg_stage1, cmap='jet')
    axs[1, 3].set_title("Stage1 Avg CAM")
    axs[1, 3].axis('off')

    # 第三行：Stage2
    for i in range(3):
        cam = normalize_band(stages2[i])
        axs[2, i].imshow(cam, cmap='jet')
        axs[2, i].set_title(f"Stage2 CAM {i + 1}")
        axs[2, i].axis('off')

    # 平均 Stage2 CAM 放到第三行第4列
    # avg_stage2 = np.mean([normalize_band(stages2[i]) for i in range(3)], axis=0)
    avg_stage2=normalize_band(stages2[0])*0.5+normalize_band(stages2[1])*0.3+normalize_band(stages2[2])*0.2
    axs[2, 3].imshow(avg_stage2, cmap='jet')
    axs[2, 3].set_title("Stage2 Avg CAM")
    axs[2, 3].axis('off')

    for ax in axs.flat:
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def train(path):
    learning_rate = 0.0002
    epochs = 130
    weight_decay = 1e-4
    batch_size = 32

    loss = None
    loss_diff = None
    loss_base = None
    model = fuse_net()

    # model.load_state_dict(torch.load('E:/DWSLNet-main/dict/multi_temp_backbone.pth'))
    #for stage in [model.stage_classifiers[0],model.stage_classifiers[1]]:
    #    for param in stage.parameters():
    #        param.requires_grad=False
    from loss_function import BCEDiceLoss
    train_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/train_mul_re.txt",mode=9)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                                  drop_last=True)
    val_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/val_mul_re.txt",mode=9)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=False,
                                drop_last=True)

    max_step = (len(train_dataset) // batch_size) * epochs
    param_group = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_group[0], 'lr': learning_rate, 'weight_decay': weight_decay},
        {'params': param_group[1], 'lr': learning_rate, 'weight_decay': weight_decay},
        {'params': param_group[2], 'lr': learning_rate, 'weight_decay': weight_decay},
        {'params': param_group[3], 'lr': learning_rate, 'weight_decay': weight_decay},
        {'params': param_group[4], 'lr': learning_rate, 'weight_decay': weight_decay},
    ], lr=learning_rate, weight_decay=weight_decay, max_step=max_step)

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O0")
    model.train()

    loss_fn = BCEDiceLoss()
    consistency_weight = 0.1  # 可调参数

    for ep in range(epochs):
        print('Epoch %d/%d ' % (ep + 1, epochs))
        epochs_train_losses = []

        if ep == 70:
            for stage in model.stage_classifiers:
                for param in stage.parameters():
                    param.requires_grad = True

        for step, pack in enumerate(train_dataloader):
            img = pack['img'].cuda()
            swir = pack['swir'].cuda()
            pre_swir = pack['pre_swir'].cuda()
            diff_swir = swir - pre_swir

            # 模型前向传播
            output = model(img, torch.cat([swir.unsqueeze(1), pre_swir.unsqueeze(1), diff_swir.unsqueeze(1)], dim=1))
            # l1, l2, l3 = output[0], output[1], output[2]
            label = pack['label'].cuda(non_blocking=True)

            # 基础平均预测
            #l = (l1 + l2 + l3) / 3.0
            l=output[2]
            # 主损失
            loss_base = loss_fn(l, label.float())

            # diff损失
            loss_diff = loss_fn(output[3], label.float())
            """
            # 一致性损失：让多个阶段输出彼此靠近
            consistency_loss = (
                                       F.mse_loss(l1, l2) +
                                       F.mse_loss(l1, l3) +
                                       F.mse_loss(l2, l3)
                               ) / 3.0

            # 总损失
            loss = (
                    0.3 * loss_base +
                    0.7 * loss_diff +
                    consistency_weight * consistency_loss
            )
            """
            loss=0.3*loss_base+0.7*loss_diff

            # 反向传播
            optimizer.zero_grad()

            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
            avg_meter.add({'loss': loss.item()})
            epochs_train_losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'imp:%.1f' % ((step + 1) * batch_size / timer.get_stage_elapsed()),
                      'lr:%.7f' % (optimizer.param_groups[-1]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        train_losses['loss'].append(loss.item())
        train_losses['loss_base'].append(loss_base.item())
        train_losses['loss_diff'].append(loss_diff.item())
        validate(model, val_dataloader)
        timer.reset_stage()
    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/multi_temp_{path}.pth")
    torch.cuda.empty_cache()
    plt.figure()
    plt.plot(train_losses['loss'], label='Train Loss')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.savefig('multi.png')


def validate(model, data_loader):
    criterion = BCEDiceLoss()
    consistency_criterion = nn.MSELoss()
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter('loss_base', 'loss_diff', 'loss')
    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img'].cuda()
            swir = pack['swir'].cuda()
            pre_swir = pack['pre_swir'].cuda()
            diff_swir = swir - pre_swir
            output = model(img, torch.cat([swir.unsqueeze(1), pre_swir.unsqueeze(1), diff_swir.unsqueeze(1)], dim=1))
            label = pack['label'].cuda(non_blocking=True)
            # l1, l2, l3 = output[0], output[1], output[2]
            # l = (l1 + l2 + l3) / 3.0
            l=output[2]
            loss_base = criterion(l, label.float())
            loss_diff = criterion(output[3], label.float())
            """
            consistency_loss = (
                consistency_criterion(l1, l2) +
                consistency_criterion(l1, l3) +
                consistency_criterion(l2, l3)
            )
            """
            loss = 0.3 * loss_base + 0.7 * loss_diff

            val_loss_meter.add({'loss': loss.item()})
            val_loss_meter.add({'loss_base': loss_base.item()})
            val_loss_meter.add({'loss_diff': loss_diff.item()})


    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    val_losses['loss_base'].append(val_loss_meter.pop('loss_base'))
    val_losses['loss_diff'].append(val_loss_meter.pop('loss_diff'))
    print('loss:%.4f' % val_losses['loss'][-1])
    print('loss_base:%.4f' % val_losses['loss_base'][-1])
    print('loss_diff:%.4f' % val_losses['loss_diff'][-1])
    return



def fun():
    dataset = voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/label_1.txt",mode=9)
    sample = dataset[1369]
    model = fuse_net()
    model.load_state_dict(torch.load("E:/DWSLNet-main/dict/multi_temp_backbone3.pth"), strict=False)
    raw_img = sample['raw_img']
    img = sample['img']
    swir = sample['swir']
    pre_swir = sample['pre_swir']
    raw_pre = sample['raw_pre']
    diff_swir = swir - pre_swir
    y = torch.stack([swir, pre_swir, diff_swir], dim=0).unsqueeze(0)  # [1, 3, H, W]
    output = model(img.unsqueeze(0), y)
    stages1, stages2 = output[4], output[5]
    # visualize_results_and_save_single(raw_img, raw_pre, stages1, stages2)
    visualize_results(raw_img,raw_pre,stages1,stages2)

def train_basenet(path):
    learning_rate = 0.0002
    epochs = 140
    weight_decay = 1e-4
    batch_size = 64

    loss = None
    model = Base_net()

    from loss_function import BCEDiceLoss
    train_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/train_mul_re.txt", mode=10)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                                  drop_last=True)
    val_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/val_mul_re.txt", mode=10)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=False,
                                drop_last=True)

    max_step = (len(train_dataset) // batch_size) * epochs
    param_group = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_group[0], 'lr': learning_rate, 'weight_decay': weight_decay},
        {'params': param_group[1], 'lr': learning_rate*5, 'weight_decay': weight_decay},
    ], lr=learning_rate, weight_decay=weight_decay, max_step=max_step)

    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O2")
    model.train()

    loss_fn = BCEDiceLoss()
    for ep in range(epochs):
        print('Epoch %d/%d ' % (ep + 1, epochs))
        epochs_train_losses = []

        for step, pack in enumerate(train_dataloader):
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            # 模型前向传播
            output = model(img)

            # 主损失
            loss = loss_fn(output, label.float())

            # 反向传播
            optimizer.zero_grad()

            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
            avg_meter.add({'loss': loss.item()})
            epochs_train_losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss')),
                      'imp:%.1f' % ((step + 1) * batch_size / timer.get_stage_elapsed()),
                      'lr:%.7f' % (optimizer.param_groups[-1]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)
        train_losses['loss'].append(loss.item())
        validate_basenet(model, val_dataloader)
        timer.reset_stage()
    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/resnet50_{path}.pth")
    torch.cuda.empty_cache()
    plt.figure()
    plt.plot(train_losses['loss'], label='Train Loss')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.savefig('resnet.png')


def validate_basenet(model, data_loader):
    criterion = BCEDiceLoss()
    print('validating ... ', flush=True)
    val_loss_meter = pyutils.AverageMeter( 'loss')
    model.eval()
    with torch.no_grad():
        for pack in data_loader:
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True)
            output=model(img)
            loss= criterion(output, label.float())
            val_loss_meter.add({'loss': loss.item()})

    model.train()
    val_losses['loss'].append(val_loss_meter.pop('loss'))
    print('loss:%.4f' % val_losses['loss'][-1])
    return



import numpy as np
import matplotlib.pyplot as plt
import torch
import os
import cv2


def save_resnet_cams(cmap='jet'):
    """
    可视化原图（单波段）、四个CAM和平均CAM。
    模型和数据在函数内调用。

    参数:
        raw_img: numpy.ndarray
            原图 (H, W)，单波段灰度图
        cmap: str
            CAM 可视化的颜色映射 (默认 'jet')
    """

    cmap = cv2.COLORMAP_JET

    # ---------------------------
    # 1. 加载数据集
    # ---------------------------
    dataset = voc12.datasetloader.MultiTemporalDataset(
        'C:/Users/dell/Desktop/files2.txt', mode=10
    )

    # ---------------------------
    # 2. 逐文件处理
    # ---------------------------
    for pack in dataset:
        raw_img = pack['raw_img']
        swir = pack["raw_swir"].squeeze().cpu().numpy()  # (H, W)
        swir = (swir - swir.min()) / (swir.max() - swir.min() + 1e-6)
        swir = (swir * 255).astype(np.uint8)

        img = pack['img']
        img_name = pack['name']
        img_name=voc12.datasetloader.mapper_path_to_img_dict_based(img_name)

        # ---------------------------
        # 3. 加载模型并推理
        # ---------------------------
        model = Base_net()
        model.load_state_dict(torch.load(
            'E:/DWSLNet-main/dict/resnet50_1.pth',
            map_location="cpu"
        ))
        model.eval()

        with torch.no_grad():
            cams = model(img.unsqueeze(0))[1]  # 返回 list/tuple, 4个CAM

        assert len(cams) == 4, "模型必须输出4个CAM特征图"

        # ---------------------------
        # 4. 取第3张CAM并归一化
        # ---------------------------
        cam3 = cams[2].detach().cpu().numpy().squeeze()
        cam3 = (cam3 - cam3.min()) / (cam3.max() - cam3.min() + 1e-8)
        cam3_uint8 = (cam3 * 255).astype(np.uint8)

        # ---------------------------
        # 5. 将 CAM 转为热力图
        # ---------------------------
        cam_color = cv2.applyColorMap(cam3_uint8, cmap)

        # ---------------------------
        # 6. 叠加 SWIR 和 CAM
        # ---------------------------
        swir_rgb = cv2.cvtColor(swir, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(swir_rgb, 0.55, cam_color, 0.45, 0)

        # ---------------------------
        # 7. 保存结果
        # ---------------------------
        save_path = f'F:/val/visual/CAM/{img_name}.png'
        cv2.imwrite(save_path, overlay)

        print(f"Saved overlay: {save_path}")


def save_result():
    from PIL import Image
    dataset = voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/label_1.txt",mode=9)
    sample = dataset[1392]
    model = fuse_net()
    model.load_state_dict(torch.load("E:/DWSLNet-main/dict/multi_temp_backbone3.pth"), strict=False)
    raw_img = sample['raw_img']
    img = sample['img']
    swir = sample['swir']
    pre_swir = sample['pre_swir']
    raw_pre = sample['raw_pre']
    diff_swir = swir - pre_swir
    y = torch.stack([swir, pre_swir, diff_swir], dim=0).unsqueeze(0)  # [1, 3, H, W]
    output = model(img.unsqueeze(0), y)
    stages1, stages2 = output[4], output[5]
    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return x
    def normalize_band(band):
        band = to_numpy(band)
        band = np.squeeze(band)
        band_min, band_max = np.min(band), np.max(band)
        return (band - band_min) / (band_max - band_min + 1e-5)

    stages1=[normalize_band(s) for s in stages1]
    stages2=[normalize_band(s) for s in stages2]
    for i in range(len(stages1)):
        Image.fromarray(stages1[i]).save(f"branch_cls_stage{i+1}_cam.tiff")
        Image.fromarray(stages2[i]).save(f"branch_cd_stage{i+1}_cam.tiff")
    Image.fromarray(swir.numpy()).save(f"swir.tiff")
    Image.fromarray(pre_swir.numpy()).save(f"pre_swir.tiff")

def visualize_results_and_save_single(
    raw_img,
    raw_pre,
    stages1,
    stages2,
    save_dir="vis_results",
    show=False
):
    """
    将每个子图分别保存，按 (row, col) 命名

    参数:
        raw_img: 后时相原图 [C,H,W] or [1,C,H,W]
        raw_pre: 前时相原图 [C,H,W] or [1,C,H,W]
        stages1: list of 3 CAM
        stages2: list of 3 CAM
        save_dir: 保存目录
        show: 是否显示整体大图
    """

    os.makedirs(save_dir, exist_ok=True)

    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return x

    def normalize_band(band):
        band = to_numpy(band)
        band = np.squeeze(band)
        band_min, band_max = np.min(band), np.max(band)
        return (band - band_min) / (band_max - band_min + 1e-5)

    def save_single(img, row, col, name, cmap="gray"):
        plt.figure(figsize=(4, 4))
        plt.imshow(img, cmap=cmap)
        plt.axis("off")
        fname = f"row{row}_col{col}_{name}.png"
        plt.savefig(os.path.join(save_dir, fname), dpi=300, bbox_inches="tight")
        plt.close()

    # ---------- 处理图像 ----------
    raw_img = to_numpy(raw_img)
    raw_pre = to_numpy(raw_pre)

    if raw_img.ndim == 4:
        raw_img = raw_img[0]
    if raw_pre.ndim == 4:
        raw_pre = raw_pre[0]

    raw_img = np.transpose(raw_img, (1, 2, 0))
    raw_pre = np.transpose(raw_pre, (1, 2, 0))

    post_swir = normalize_band(raw_img[:, :, 9])
    pre_swir = normalize_band(raw_pre[:, :, 9])
    diff_swir = np.abs(post_swir - pre_swir)

    # ---------- 第一行 ----------
    save_single(pre_swir, 0, 0, "pre_swir")
    save_single(post_swir, 0, 1, "post_swir")
    save_single(diff_swir, 0, 2, "diff_swir")

    # ---------- 第二行：Stage1 ----------
    for i in range(3):
        cam = normalize_band(stages1[i])
        save_single(cam, 1, i, f"stage1_cam{i+1}", cmap="jet")

    avg_stage1 = (
        normalize_band(stages1[0]) * 0.5
        + normalize_band(stages1[1]) * 0.3
        + normalize_band(stages1[2]) * 0.2
    )
    save_single(avg_stage1, 1, 3, "stage1_avg_cam", cmap="jet")

    # ---------- 第三行：Stage2 ----------
    for i in range(3):
        cam = normalize_band(stages2[i])
        save_single(cam, 2, i, f"stage2_cam{i+1}", cmap="jet")

    avg_stage2 = (
        normalize_band(stages2[0]) * 0.5
        + normalize_band(stages2[1]) * 0.3
        + normalize_band(stages2[2]) * 0.2
    )
    save_single(avg_stage2, 2, 3, "stage2_avg_cam", cmap="jet")

    # ---------- 可选整体显示 ----------
    if show:
        fig, axs = plt.subplots(3, 4, figsize=(18, 12))

        axs[0, 0].imshow(pre_swir, cmap="gray")
        axs[0, 1].imshow(post_swir, cmap="gray")
        axs[0, 2].imshow(diff_swir, cmap="gray")

        for i in range(3):
            axs[1, i].imshow(normalize_band(stages1[i]), cmap="jet")
            axs[2, i].imshow(normalize_band(stages2[i]), cmap="jet")

        axs[1, 3].imshow(avg_stage1, cmap="jet")
        axs[2, 3].imshow(avg_stage2, cmap="jet")

        for ax in axs.flat:
            ax.axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    fun()