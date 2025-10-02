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
from voc12 import resnet50_3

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
        self.cat_conv3=nn.Sequential(
            nn.Conv2d(2*in_channels,in_channels,1),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat1, feat2,cam1,cam2):
        ca_out1 = self.ca1(feat1)
        sa_out1 = self.sa1(feat1)
        ca_out2 = self.ca2(feat2)
        sa_out2 = self.sa2(feat2)

        cat_ca = torch.cat([ca_out1, ca_out2], dim=1)  # 256->512
        cat_conv_out1 = self.cat_conv1(cat_ca)  # 512->256
        cat_conv_out1 = self.cat_conv1_2(cat_conv_out1)  # 256->512
        feat1ch = cat_conv_out1[:self.in_channels, :, :]
        feat2ch = cat_conv_out1[self.in_channels:, :, :]

        cat_sa = torch.cat([sa_out1, sa_out2], dim=1)
        cat_conv_out2 = self.cat_conv2(cat_sa)
        feat1sp = cat_conv_out2[:self.in_channels, :, :]
        feat2sp = cat_conv_out2[self.in_channels:, :, :]

        feat1_w = feat1ch + feat1sp
        feat2_w = feat2ch + feat2sp

        cam1=cam1*feat2_w
        cam2=cam2*feat1_w
        cat_cam=torch.cat([cam1,cam2],dim=1)
        fused_features=self.cat_conv3(cat_cam)
        return fused_features

class fuse_net(nn.Module):
    def __init__(self,stride=16):
        super(fuse_net,self).__init__()
        self.stage_features1=[]
        self.stage_features2=[]
        if stride==16:
            self.resnet50_base=resnet50.resnet50(pretrained=False,strides=(2,2,2,1))
            self.stage1_base=nn.Sequential(
                self.resnet50_base.conv1,self.resnet50_base.bn1,self.resnet50_base.relu,
                self.resnet50_base.maxpool,self.resnet50_base.layer1
            )

            self.resnet50_diff=resnet50_3.resnet50_3(pretrained=False,strides=(2,2,2,1))
            self.stage1_diff=nn.Sequential(
                self.resnet50_diff.conv1,self.resnet50_diff.bn1,self.resnet50_diff.relu,
                self.resnet50_diff.maxpool,self.resnet50_diff.layer1
            )

        else:
            self.resnet50_base=resnet50.resnet50(
                pretrained=False,stride=(2,2,2,1),dilations=(1,1,2,2)
            )
            self.stage1_base=nn.Sequential(
                self.resnet50_base.conv1,self.resnet50_base.bn1,self.resnet50_base.relu,
                self.resnet50_base.maxpool,self.resnet50_base.layer1
            )

            self.resnet50_diff=resnet50_3.resnet50_3(
                pretrained=False,stride=(2,2,2,1),dilations=(1,1,2,2)
            )
            self.stage1_diff=nn.Sequential(
                self.resnet50_diff.conv1,self.resnet50_diff.bn1,self.resnet50_diff.relu,
                self.resnet50_diff.maxpool,self.resnet50_diff.layer1
            )
        self.stage2_base=nn.Sequential(self.resnet50_base.layer2)
        self.stage3_base=nn.Sequential(self.resnet50_base.layer3)
        self.stage4_base=nn.Sequential(self.resnet50_base.layer4)
        self.classifier_st1_base=nn.Conv2d(256,1,1,bias=False)
        self.classifier_st2_base=nn.Conv2d(512,1,1,bias=False)
        self.classifier_st3_base=nn.Conv2d(1024,1,1,bias=False)
        self.classifier_base=nn.Conv2d(2048,1,1,bias=False)
        self.backbone_base=nn.ModuleList([self.stage1_base,self.stage2_base,self.stage3_base,self.stage4_base])
        self.stage_classifiers=nn.ModuleList([self.classifier_st1_base,self.classifier_st2_base,self.classifier_st3_base])

        self.stage2_diff=nn.Sequential(self.resnet50_diff.layer2)
        self.stage3_diff=nn.Sequential(self.resnet50_diff.layer3)
        self.stage4_diff=nn.Sequential(self.resnet50_diff.layer4)
        self.classifier_diff=nn.Conv2d(2048,1,1,bias=False)
        self.backbone_diff=nn.ModuleList([self.stage1_diff,self.stage2_diff,self.stage3_diff,self.stage4_diff])
        self.fuse_block1=fuse_block(256)
        self.fuse_block2=fuse_block(512)
        self.fuse_block3=fuse_block(1024)
        self.fuse_block4=fuse_block(2048)
        self.fuse_blocks=nn.ModuleList([self.fuse_block1,self.fuse_block2,self.fuse_block3,self.fuse_block4])

    def forward(self,x,y):
        self.stage_features1=[]
        self.stage_features2=[]
        x=self.stage1_base(x)
        y=self.stage1_diff(y)

        self.stage_features1.append(x)
        self.stage_features2.append(y)

        cam1=self.generate_stage_cam_base()
        cam2=self.generate_stage_cam_diff()
        feat1=self.stage_features1[-1]
        feat2=self.stage_features2[-1]
        fused_feat=self.fuse_block1(feat1,feat2,cam1,cam2)
        x=fused_feat+x
        x1=x.clone()
        x1=torchutils.gap2d(x1,keepdims=True)
        x1=self.classifier_st1_base(x1)

        x=self.stage2_base(x)
        y=self.stage2_diff(fused_feat+y)

        self.stage_features1.append(x)
        self.stage_features2.append(y)

        cam1=self.generate_stage_cam_base()
        cam2=self.generate_stage_cam_diff()
        feat1=self.stage_features1[-1]
        feat2=self.stage_features2[-1]
        fused_feat=self.fuse_block2(feat1,feat2,cam1,cam2)
        x=fused_feat+x
        x2=x.clone()
        x2=torchutils.gap2d(x2,keepdims=True)
        x2=self.classifier_st2_base(x2)

        x=self.stage3_base(x)
        y=self.stage3_diff(y+fused_feat)

        self.stage_features1.append(x)
        self.stage_features2.append(y)

        cam1=self.generate_stage_cam_base()
        cam2=self.generate_stage_cam_diff()
        feat1=self.stage_features1[-1]
        feat2=self.stage_features2[-1]
        fused_feat=self.fuse_block3(feat1,feat2,cam1,cam2)
        x=fused_feat+x
        x3=x.clone()
        x3=torchutils.gap2d(x3,keepdims=True)
        x3=self.classifier_st3_base(x3)

        x=self.stage4_base(x)
        y=self.stage4_diff(y+fused_feat)

        self.stage_features1.append(x)
        self.stage_features2.append(y)

        cam1=self.generate_stage_cam_base()
        cam2=self.generate_stage_cam_diff()
        feat1=self.stage_features1[-1]
        feat2=self.stage_features2[-1]
        fused_feat=self.fuse_block4(feat1,feat2,cam1,cam2)
        x=fused_feat+x
        y=fused_feat+y

        x=torchutils.gap2d(x,keepdims=True)
        x=self.classifier_base(x)
        y=torchutils.gap2d(y,keepdims=True)
        y=self.classifier_diff(y)

        return x1,x2,x3,x,y

    def trainable_parameters(self):
        return (list(self.backbone_base.parameters()),
                list(self.stage_classifiers.parameters()),
                self.classifier_base.parameters(),
                list(self.backbone_diff.parameters()),
                self.classifier_diff.parameters(),
                list(self.fuse_blocks.parameters()))



    def generate_stage_cam_base(self):
        feature=self.stage_features1[-1]
        if len(self.stage_features1)==1:
            classifier=self.classifier_st1_base
        elif len(self.stage_features1)==2:
            classifier=self.classifier_st2_base
        elif len(self.stage_features1)==3:
            classifier=self.classifier_st3_base
        elif len(self.stage_features1)==4:
            classifier=self.classifier_base
        else:
            raise ValueError(
                f"stage_features长度{len(self.stage_features1)}不符合预期"
            )
        cam=F.conv2d(feature,classifier.weight)
        return cam

    def generate_stage_cam_diff(self):
        feature=self.stage_features2[-1]
        channel_weights=torchutils.gap2d(feature,keepdims=True)
        cam=torch.sum(feature*channel_weights,dim=1,keepdim=True)
        cam=F.relu(cam)
        if cam.max()>0:
            cam=cam/cam.max()
        return cam
