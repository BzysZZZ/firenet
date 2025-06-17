import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import voc12.datasetloader
from misc import torchutils
from net import resnet50
from torchvision import transforms


class Multi_label_Net(nn.Module):

    def __init__(self, stride=16):
        super(Multi_label_Net, self).__init__()

        self.swir_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU()
        )

        if stride == 16:
            self.resnet50 = resnet50.resnet50(pretrained=False, strides=(2, 2, 2, 1))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        else:
            self.resnet50 = resnet50.resnet50(
                pretrained=True, stride=(2, 2, 2, 1), dilations=(1, 1, 2, 2))
            self.stage1 = nn.Sequential(
                self.resnet50.conv1, self.resnet50.bn1, self.resnet50.relu,
                self.resnet50.maxpool, self.resnet50.layer1
            )
        self.stage2 = nn.Sequential(self.resnet50.layer2)
        self.stage3 = nn.Sequential(self.resnet50.layer3)
        self.stage4 = nn.Sequential(self.resnet50.layer4)

        # 分类器
        self.classifier1 = nn.Conv2d(2048, 1, 1, bias=False)
        self.classifier2 = nn.Conv2d(2048, 1, 1, bias=False)
        self.backbone = nn.ModuleList([self.stage1, self.stage2, self.stage3, self.stage4])
        self.newly_added = nn.ModuleList([self.classifier1, self.classifier2])

    def generate_swir_weights(self, x_swir):
        x_min = x_swir.min()
        x_max = x_swir.max()
        x_norm = (x_swir - x_min) / (x_max - x_min + 1e-8)
        return x_norm

    def generate_nbr_weights(self,x):
        x_7=x[:,7,:,:]
        x_9=x[:,-1,:,:]
        nbr=(x_7-x_9)/(x_7+x_9)
        nbr_min=nbr.min()
        nbr_max=nbr.max()
        nbr_norm=(nbr-nbr_min)/(nbr_max-nbr_min+1e-8)
        return nbr_norm

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = torchutils.gap2d(x, keepdims=True)
        x = self.classifier1(x)
        return x

    def train(self, mode=True):
        super().train(mode)

        for p in self.resnet50.conv1.parameters():
            p.requires_grad = False
        for p in self.resnet50.bn1.parameters():
            p.requires_grad = False

    def trainable_parameters(self):
        return list(self.backbone.parameters()), list(self.newly_added.parameters())


class Multi_GradCAM(Multi_label_Net):
    def __init__(self, stride=16):
        super(Multi_GradCAM, self).__init__(stride=stride)

        self.feature_maps = []
        self.gradients = []
        self.hooks = []

    def _register_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.feature_maps = []
        self.gradients = []

        def _store_features_hook(module, input, output):
            self.feature_maps.append(output)

        def _store_grads_hook(module, grad_in, grad_out):
            self.gradients.append(grad_out[0])

        stages = [self.stage1, self.stage2, self.stage3, self.stage4]
        for stage in stages:
            self.hooks.append(stage.register_forward_hook(_store_features_hook))
            self.hooks.append(stage.register_backward_hook(_store_grads_hook))

    def forward_features(self, x):
        self.feature_maps = []
        x_swir = x[:, -1, :, :]
        #swir_weight = self.generate_swir_weights(x_swir.squeeze(1).unsqueeze(1))
        #swir_weight=self.generate_nbr_weights(x)
        swir_weight=self.generate_swir_weights(x_swir)
        guided_features = []

        x = self.stage1(x)
        h, w = x.shape[2], x.shape[3]
        #weight = F.interpolate(swir_weight, size=(h, w), mode='bilinear', align_corners=False)
        weight=transforms.Resize((w,h))(swir_weight)
        weight=weight.unsqueeze(1)
        #guided_feat=x*weight
        guided_feat = x *  weight
        guided_features.append(guided_feat)

        x = self.stage2(x)
        h, w = x.shape[2], x.shape[3]
        #weight = F.interpolate(swir_weight, size=(h, w), mode='bilinear', align_corners=False)
        weight=transforms.Resize((w,h))(swir_weight)
        weight=weight.unsqueeze(1)
        #guided_feat=x*weight
        guided_feat = x * weight
        guided_features.append(guided_feat)

        x = self.stage3(x)
        h, w = x.shape[2], x.shape[3]
        #weight = F.interpolate(swir_weight, size=(h, w), mode='bilinear', align_corners=False)
        weight=transforms.Resize((w,h))(swir_weight)
        weight=weight.unsqueeze(1)
        #guided_feat=x*weight
        guided_feat = x * weight
        guided_features.append(guided_feat)

        x = self.stage4(x)
        h, w = x.shape[2], x.shape[3]
        #weight = F.interpolate(swir_weight, size=(h, w), mode='bilinear', align_corners=False)
        weight=transforms.Resize((w,h))(swir_weight)
        weight=weight.unsqueeze(1)
        #guided_feat=x*weight
        guided_feat = x * weight
        guided_features.append(guided_feat)

        return guided_features, x

    def forward(self, x):
        self._register_hooks()
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        mid = x.shape[2] // 2
        x_tl = x[:, :, :mid, :mid]
        x_tr = x[:, :, :mid, mid:]
        x_bl = x[:, :, mid:, :mid]
        x_br = x[:, :, mid:, mid:]

        x = torchutils.gap2d(x, keepdims=True)
        x1 = self.classifier1(x)

        x_tl = torchutils.gap2d(x_tl, keepdims=True)
        x_tr = torchutils.gap2d(x_tr, keepdims=True)
        x_bl = torchutils.gap2d(x_bl, keepdims=True)
        x_br = torchutils.gap2d(x_br, keepdims=True)

        cls_tl = self.classifier2(x_tl)
        cls_tr = self.classifier2(x_tr)
        cls_bl = self.classifier2(x_bl)
        cls_br = self.classifier2(x_br)

        return x1, cls_tl, cls_tr, cls_bl, cls_br

    def generate_gradcam(self, x):
        self.eval()

        try:
            final_cams = torch.zeros((x.size(0), 2, x.size(2), x.size(3)), device=x.device)
            for class_idx in range(2):
                self._register_hooks()

                x.required_grad = True
                logits = self.forward(x)[0]
                if class_idx == 0:
                    target = torch.ones_like(logits) - logits
                else:
                    target = logits

                self.zero_grad()
                logits.backward(gradient=target, retain_graph=(class_idx == 0))

                stage_cams = []
                self.gradients.reverse()

                # feats=self.forward_features(x)[0]

                for i, (feat, grad) in enumerate(zip(self.feature_maps, self.gradients)):
                #for i,(feat,grad) in enumerate(zip(feats,self.gradients)):
                    feat_copy = feat.detach().clone()
                    grad_copy = grad.detach().clone()
                    weights = grad_copy.mean(dim=(2, 3), keepdim=True)
                    cam = (weights * feat_copy).sum(dim=1, keepdim=True)
                    cam = F.relu(cam)
                    if cam.max() > 0:
                        cam = cam / cam.max()

                    cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
                    stage_cams.append(cam)

                    del feat_copy, grad_copy, weights, cam
                batch_size = x.size(0)
                combined_cam = torch.zeros((batch_size, 1, x.size(2), x.size(3)), device=x.device)

                for b in range(batch_size):
                    for cam in stage_cams:
                        combined_cam[b] = torch.max(combined_cam[b], cam[b])

                final_cams[:, class_idx:class_idx + 1] = combined_cam
                del stage_cams, combined_cam

                if x.grad is not None:
                    x.grad.zero_()
                self.feature_maps = []
                self.gradients = []

            for hook in self.hooks:
                hook.remove()
            self.hooks = []

            return final_cams.detach()
        finally:
            for hook in self.hooks:
                hook.remove()
            self.hooks = []
            self.feature_maps = []
            self.gradients = []

            import gc
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
