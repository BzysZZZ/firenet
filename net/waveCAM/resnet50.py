import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo




class FixedBatchNorm(nn.BatchNorm2d):
    def forward(self, input):
        return F.batch_norm(input, self.running_mean, self.running_var, self.weight, self.bias,
                            training=False, eps=self.eps)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = FixedBatchNorm(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=dilation, bias=False, dilation=dilation)
        self.bn2 = FixedBatchNorm(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = FixedBatchNorm(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, strides=(2, 2, 2, 2), dilations=(1, 1, 1, 1)):
        self.inplanes = 64
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(10, 64, kernel_size=7, stride=strides[0], padding=3,
                               bias=False)
        self.bn1 = FixedBatchNorm(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1, dilation=dilations[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=strides[1], dilation=dilations[1])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=strides[2], dilation=dilations[2])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=strides[3], dilation=dilations[3])
        # after self.layer4
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, 1)

        self.inplanes = 1024

        #self.avgpool = nn.AvgPool2d(7, stride=1)
        #self.fc = nn.Linear(512 * block.expansion, 1000)


    def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                FixedBatchNorm(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample, dilation=1)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x

    def trainable_parameters(self):
        backbone = []
        others = []
        for name, param in self.named_parameters():
            if "layer" in name or "conv1" in name or "bn1" in name:
                backbone.append(param)
            else:
                others.append(param)
        return backbone, others


def resnet50(pretrained=False, **kwargs):

    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)

    return model

import torch.nn as nn
import torch.nn.functional as F

from net.loss_function import BCEDiceLoss
import voc12.datasetloader
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from misc import pyutils, torchutils
from apex import amp

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_losses = {'loss': [], 'loss_base': [], 'loss_diff': []}
train_losses = {'loss': [], 'loss_base': [], 'loss_diff': []}
target_size = (256, 256)

def train_basenet():
    learning_rate = 0.001
    epochs = 120
    weight_decay = 1e-4
    batch_size = 32

    loss = None
    model = resnet50()

    from net.loss_function import BCEDiceLoss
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

    loss_fn = nn.BCEWithLogitsLoss()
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
    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/waveCAM/resnet50.pth")
    torch.cuda.empty_cache()
    plt.figure()
    plt.plot(train_losses['loss'], label='Train Loss')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.savefig('E:/DWSLNet-main/dict/waveCAM_resnet50.png')

def validate_basenet(model, data_loader):
    criterion = nn.BCEWithLogitsLoss()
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
