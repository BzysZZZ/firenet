import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from misc import torchutils
from net.waveCAM import resnet50


class Net(nn.Module):
    def __init__(self, stride=16, n_classes=2):
        super(Net, self).__init__()
        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=True, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                                        self.resnet50.maxpool, self.resnet50.layer1)
        else:
            self.resnet50 = resnet50.resnet50(pretrained=True, strides=(2, 2, 1, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                                        self.resnet50.maxpool, self.resnet50.layer1)
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)
        self.n_classes = n_classes
        self.classifier = nn.Conv2d(2048, n_classes, 1, bias=False)
        self.bg = nn.Conv2d(2048, n_classes, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.newly_added = nn.ModuleList([self.classifier])

        # self.wave = PATM(2048, qkv_bias=False, qk_scale=None, attn_drop=0., mode='fc')

    def forward(self, x):

        x = self.stage1(x)
        x = self.stage2(x)

        x = self.stage3(x)
        x = self.stage4(x)

        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier(x)
        x = x.view(-1, self.n_classes)

        return x

    def train(self, mode=True):
        super(Net, self).train(mode)
        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):

        return (list(self.backbone.parameters()), list(self.newly_added.parameters()))


class Net_CAM(Net):
    def __init__(self, stride=16, n_classes=20):
        super(Net_CAM, self).__init__(stride=stride, n_classes=n_classes)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)

        x = self.stage3(x)
        feature = self.stage4(x)

        x = torchutils.gap2d(feature, keepdims=True)
        x = self.classifier(x)
        x = x.view(-1, self.n_classes)

        cams = F.conv2d(feature, self.classifier.weight)
        cams = F.relu(cams)

        return x, cams, feature




class Net_CAM_Feature(Net):
    def __init__(self, stride=16, n_classes=2):
        super(Net_CAM_Feature, self).__init__(stride=stride, n_classes=n_classes)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)

        x = self.stage3(x)
        feature = self.stage4(x)  # bs*2048*32*32

        x = torchutils.gap2d(feature, keepdims=True)
        x = self.classifier(x)
        x = x.view(-1, self.n_classes)

        cams = F.conv2d(feature, self.classifier.weight)
        cams = F.relu(cams)
        cams = cams / (F.adaptive_max_pool2d(cams, (1, 1)) + 1e-5)
        cams_feature = cams.unsqueeze(2) * feature.unsqueeze(1)  # bs*20*2048*32*32
        cams_feature = cams_feature.view(cams_feature.size(0), cams_feature.size(1), cams_feature.size(2), -1)
        cams_feature = torch.mean(cams_feature, -1)

        return x, cams_feature, cams, cams


class CAM(Net):
    def __init__(self, stride=16, n_classes=20):
        super(CAM, self).__init__(stride=stride, n_classes=n_classes)

    def forward(self, x, separate=False):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = F.conv2d(x, self.classifier.weight)
        if separate:
            return x
        x = F.relu(x)
        x = x[0] + x[1].flip(-1)

        return x

    def forward1(self, x, weight, separate=False):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = F.conv2d(x, weight)

        if separate:
            return x
        x = F.relu(x)
        x = x[0] + x[1].flip(-1)

        return x

    def forward2(self, x, weight, separate=False):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = F.conv2d(x, weight * self.classifier.weight)

        if separate:
            return x
        x = F.relu(x)
        x = x[0] + x[1].flip(-1)
        return x



from net.waveCAM.wavecam import WaveModeling



# class Class_Predictor_wavecam(nn.Module):
#     def __init__(self, num_classes, representation_size):
#         super(Class_Predictor_wavecam, self).__init__()
#         self.num_classes = num_classes
#         self.classifier = nn.Conv2d(representation_size, num_classes, 1, bias=False)
#         self.wave = WaveModeling(2, qkv_bias=False, qk_scale=None, attn_drop=0., mode='fc')
#
#     def forward(self, x, label, cams):
#
#         batch_size = x.shape[0]
#
#
#         mask = label > 0  # bs*20
#         feature = self.wave(cams)
#         target_dim = feature.view(batch_size, self.num_classes, -1).shape[-1]
#         x = x.reshape(batch_size, self.num_classes, target_dim)
#
#         feature = feature.view(batch_size, 2, -1)
#
#         x = x + feature
#         feature_list = [x[i][mask[i]] for i in range(batch_size)]
#
#         prediction = [self.classifier(y.unsqueeze(-1).unsqueeze(-1)).squeeze(-1).squeeze(-1) for y in feature_list]
#         labels = [torch.nonzero(label[i]).squeeze(1) for i in range(label.shape[0])]
#
#         loss = 0
#         acc = 0
#         num = 0
#         for logit, label in zip(prediction, labels):
#             if label.shape[0] == 0:
#                 continue
#             loss_ce = F.cross_entropy(logit, label)
#             loss += loss_ce
#             acc += (logit.argmax(dim=1) == label.view(-1)).sum().float()
#             num += label.size(0)
#
#         return loss / batch_size, acc / num

class Class_Predictor_wavecam(nn.Module):
    def __init__(self, num_classes, feature_dim=2048):
        super(Class_Predictor_wavecam, self).__init__()

        self.num_classes = num_classes

        # wave 输入通道=2
        self.wave = WaveModeling(num_classes, qkv_bias=False, qk_scale=None, attn_drop=0., mode='fc')

        # WaveModeling 输出 4 通道 → 压缩到2通道
        self.reduce = nn.Conv2d(num_classes * 2, num_classes, 1, bias=False)

        # 将 wave_feat (HW=256) → 2048
        self.expand = nn.Linear(256, feature_dim, bias=False)

        # 将每个类的 2048 维特征降维成一个标量
        self.compress = nn.Linear(feature_dim, 1, bias=False)

        # 最终分类：输入是 num_classes
        self.classifier = nn.Linear(num_classes, num_classes, bias=False)

    def forward(self, x, label, cams):
        """
        x: cams_feature = [B, 2, 2048]
        cams: CAM maps = [B, 2, H, W]
        """

        B, C, D = x.shape  # 2,2048
        _, _, H, W = cams.shape

        # 1) wave modeling
        wave_feat = self.wave(cams)             # [B,4,H,W]
        wave_feat = self.reduce(wave_feat)      # [B,2,H,W]
        wave_feat = wave_feat.view(B, C, -1)    # [B,2,256]
        wave_feat = self.expand(wave_feat)      # [B,2,2048]

        # 2) 融合
        x = x + wave_feat                       # [B,2,2048]

        # 3) 将每类 2048 特征压缩成 1 个标量
        x = self.compress(x)                    # [B,2,1]
        x = x.squeeze(-1)                       # [B,2]

        # mask = one-hot label
        mask = label > 0

        # 分类输入 === 每类一个标量
        feature = x                             # [B,2]

        # 分类
        prediction = self.classifier(feature)   # [B,2]

        # loss
        loss = F.cross_entropy(prediction, label.argmax(dim=1))

        # accuracy
        acc = (prediction.argmax(dim=1) == label.argmax(dim=1)).float().mean()

        return loss, acc





