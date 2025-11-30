import torch.nn as nn
import torch.nn.functional as F

from net.loss_function import BCEDiceLoss
from net.resnet import resnet50
import voc12.datasetloader
import matplotlib.pyplot as plt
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

        self.classifier = nn.Conv2d(1024, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3])

    def forward(self, x):
        self.stage_features = []

        x = self.stage1(x)
        self.stage_features.append(x)

        x = self.stage2(x)
        self.stage_features.append(x)

        x = self.stage3(x)
        self.stage_features.append(x)

        x=torchutils.gap2d(x,keepdims=True)
        x=self.classifier(x)

        # cams=self.get_stage_cams()

        return x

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


def train_basenet():
    learning_rate = 0.001
    epochs = 120
    weight_decay = 1e-4
    batch_size = 32

    loss = None
    model = Base_net()

    from net.loss_function import BCEDiceLoss
    train_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/train_mul_re.txt", mode=9)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                                  drop_last=True)
    val_dataset = voc12.datasetloader.MultiTemporalDataset(f"E:/DWSLNet-main/voc12/val_mul_re.txt", mode=9)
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
    torch.save(model.state_dict(), f"E:/DWSLNet-main/dict/ablation/branch1_{learning_rate}_{epochs}.pth")
    torch.cuda.empty_cache()
    plt.figure()
    plt.plot(train_losses['loss'], label='Train Loss')
    plt.plot(val_losses['loss'], label='Val Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.savefig('E:/DWSLNet-main/dict/branch1_3stage.png')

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

if __name__ == '__main__':
    train_basenet()