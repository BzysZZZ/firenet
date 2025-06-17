import torch.nn as nn
import torch.nn.functional as F
from misc import torchutils
from net import resnet50
import voc12.datasetloader
import torch
from torch.utils.data import DataLoader
from misc import pyutils, torchutils,imutils
from apex import amp
import argparse
import numpy as np


class Net(nn.Module):
    def __init__(self, stride=16):
        super(Net, self).__init__()
        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                                        self.resnet50.maxpool,
                                        self.resnet50.layer1)
        else:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 1, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                                        self.resnet50.maxpool, self.resnet50.layer1)
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)
        self.classifier = nn.Conv2d(2048, 1, 1, bias=False)
        self.classifier1=nn.Conv2d(256,1,1,bias=False)
        self.classifier2=nn.Conv2d(512,1,1,bias=False)
        self.classifier3=nn.Conv2d(1024,1,1,bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.stage_classifiers=nn.ModuleList([self.classifier1,self.classifier2,self.classifier3,self.classifier])


    def forward(self, x):
        x = self.stage1(x)
        x1=torchutils.gap2d(x,keepdims=True)
        x1=self.classifier1(x1)

        x = self.stage2(x)
        x2=torchutils.gap2d(x,keepdims=True)
        x2=self.classifier2(x2)

        x = self.stage3(x)
        x3=torchutils.gap2d(x,keepdims=True)
        x3=self.classifier3(x)
        x = self.stage4(x)


        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier(x)
        return x1,x2,x3,x

    def train(self, mode=True):
        super().train(mode)  # 调用父类的train方法
        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return list(self.backbone.parameters()), list(self.stage_classifiers.parameters())


class MultiStageCAM(Net):
    def __init__(self, stride=16):  # 修复：__int__ -> __init__
        super(MultiStageCAM, self).__init__(stride=stride)

    def forward(self, x, separate=False):
        stage_features = []
        x1 = self.stage1(x)
        stage_features.append(x1)

        x2 = self.stage2(x1)
        stage_features.append(x2)

        x3 = self.stage3(x2)
        stage_features.append(x3)

        x4 = self.stage4(x3)
        stage_features.append(x4)

        stage_cams = []
        target_size = stage_features[-1].shape[-2:]
        for i, (features, classifier) in enumerate(zip(stage_features, self.stage_classifiers)):
            cam = F.conv2d(features, classifier.weight)
            if cam.shape[-2:] != target_size:
                cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
            stage_cams.append(cam)

        if separate:
            return stage_cams

        stacked_cams = torch.stack(stage_cams, dim=2)
        fused_cam = torch.max(stacked_cams, dim=2)[0]
        fused_cam = F.relu(fused_cam)
        return fused_cam


def train():
    class Args:
        def __init__(self):
            self.lb_batch_size = 32


    args = Args()

    model = Net(stride=16)
    train_dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF('voc12/train_mul_re.txt',
                                                                              root_path='voc12')
    train_data_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True, num_workers=8,
                                   drop_last=True)
    max_step = (len(train_dataset) // 32) * 150
    param_group = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_group[0], 'lr': 0.0025, 'weight_decay': 1e-4},
        {'params': param_group[1], 'lr': 0.025, 'weight_decay': 1e-4}
    ], lr=0.0025, weight_decay=1e-4, max_step=max_step)
    avg_meter = pyutils.AverageMeter()
    timer = pyutils.Timer()
    model.to('cuda')
    model, optimizer = amp.initialize(model, optimizer, opt_level="O2")
    model.train()

    train_losses = []
    for ep in range(150):
        print('Epoch %d/%d' % (ep + 1, 150))
        epoch_train_losses = []

        for step, pack in enumerate(train_data_loader):
            img = pack['img'].cuda()
            label = pack['label'].cuda(non_blocking=True)

            # 前向传播
            x = model(img)[3]

            # 计算损失
            loss_fn = nn.BCEWithLogitsLoss(reduction='mean')
            loss = loss_fn(x.squeeze(), label.float().squeeze())

            # 反向传播
            optimizer.zero_grad()
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
            optimizer.step()

            avg_meter.add({'loss1': loss.item()})
            epoch_train_losses.append(loss.item())

            if (optimizer.global_step - 1) % 50 == 0:
                timer.update_progress(optimizer.global_step / max_step)
                print('step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss1')),
                      'imps:%.1f' % ((step + 1) * args.lb_batch_size / timer.get_stage_elapsed()),
                      'lr: %.7f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)

        # 计算当前epoch的平均训练损失并保存
        avg_epoch_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)
        train_losses.append(avg_epoch_train_loss)
        print(f'Epoch {ep + 1} average loss: {avg_epoch_train_loss:.4f}')

        # 重置计时器阶段
        timer.reset_stage()

    # 保存模型
    torch.save(model.state_dict(), 'sess/fuse_cam_resnet.pth')
    print('Model saved to sess/fuse_cam_resnet.pth')

    # 清空GPU缓存
    torch.cuda.empty_cache()

if __name__ == '__main__':

    model=MultiStageCAM()
    model.load_state_dict(torch.load('sess/fuse_cam_resnet.pth'))
    dataset=voc12.datasetloader.MultispectralClassificationDatasetMSF('voc12/label_1.txt',root_path='voc12')

    data_loader = DataLoader(dataset, shuffle=False, num_workers=8, pin_memory=True)
    with torch.no_grad():
        model.cuda()
        for iter, pack in enumerate(data_loader):
            img_name = pack['name']
            label = pack['label']
            size = pack['size']

            strided_size = imutils.get_strided_size(size, 4)
            strided_up_size = imutils.get_strided_up_size(size, 16)
            img = pack['img'].cuda()
            # outputs=[model(img[0].cuda(non_blocking=True)) for img in pack['img']]
            outputs = model(img)
            #output1 = outputs[0]
            #output2 = outputs[1]
            stried_cam1 = F.interpolate(outputs, strided_size, mode='bilinear', align_corners=False)
            #stried_cam2 = F.interpolate(output2, strided_size, mode='bilinear', align_corners=False)
            highres_cam1 = F.interpolate(outputs, strided_up_size, mode='bilinear', align_corners=False)
            #highres_cam2 = F.interpolate(output2, strided_up_size, mode='bilinear', align_corners=False)
            stried_cam1 /= F.adaptive_max_pool2d(stried_cam1, (1, 1)) + 1e-5
            #stried_cam2 /= F.adaptive_max_pool2d(stried_cam2, (1, 1)) + 1e-5
            highres_cam1 /= F.adaptive_max_pool2d(highres_cam1, (1, 1)) + 1e-5
            #highres_cam2 /= F.adaptive_max_pool2d(highres_cam2, (1, 1)) + 1e-5
            strided_cam_weight = stried_cam1
            highres_cam_weight = highres_cam1
            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name[0])
            cam_dict = {
                'strided_cam': strided_cam_weight.cpu().detach().numpy(),
                'highres_cam': highres_cam_weight.cpu().detach().numpy()
            }
            save_path = f"E:/DWSLNet-main/result/cam/{img_name}_fusion_cam.npy"
            np.savez(save_path, **cam_dict)

            if iter % (len(dataset) // 20) == 0:
                print("%d " % ((5 * iter + 1) // (len(dataset) // 20)), end='')


