import os.path

import torch
import torch.nn as nn
import torch.sparse as sparse
import torch.nn.functional as F
import cv2
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import voc12.datasetloader

np.set_printoptions(threshold=np.inf)

import net.resnet38d
from tool import pyutils

class Net(net.resnet38d.Net):
    def __init__(self):
        super(Net, self).__init__()
        self.dropout7 = torch.nn.Dropout2d(0.5)

        self.fc8 = nn.Conv2d(4096, 2, 1, bias=False)

        self.f8_3 = torch.nn.Conv2d(512, 64, 1, bias=False)
        self.f8_4 = torch.nn.Conv2d(1024, 128, 1, bias=False)
        self.f9 = torch.nn.Conv2d(192+10, 192, 1, bias=False)
        
        torch.nn.init.xavier_uniform_(self.fc8.weight)
        torch.nn.init.kaiming_normal_(self.f8_3.weight)
        torch.nn.init.kaiming_normal_(self.f8_4.weight)
        torch.nn.init.xavier_uniform_(self.f9.weight, gain=4)
        self.from_scratch_layers = [self.f8_3, self.f8_4, self.f9, self.fc8]
        self.not_training = [self.conv1a, self.b2, self.b2_1, self.b2_2]

    def forward(self, x):
        N, C, H, W = x.size()
        d = super().forward_as_dict(x)
        cam = self.fc8(self.dropout7(d['conv6']))
        n,c,h,w = cam.size()
        with torch.no_grad():
            cam_d = F.relu(cam.detach())
            cam_d_max = torch.max(cam_d.view(n,c,-1), dim=-1)[0].view(n,c,1,1)+1e-5
            cam_d_norm = F.relu(cam_d-1e-5)/cam_d_max
            cam_d_norm[:,0,:,:] = 1-torch.max(cam_d_norm[:,1:,:,:], dim=1)[0]
            cam_max = torch.max(cam_d_norm[:,1:,:,:], dim=1, keepdim=True)[0]
            cam_d_norm[:,1:,:,:][cam_d_norm[:,1:,:,:] < cam_max] = 0

        f8_3 = F.relu(self.f8_3(d['conv4'].detach()), inplace=True)
        f8_4 = F.relu(self.f8_4(d['conv5'].detach()), inplace=True)
        x_s = F.interpolate(x,(h,w),mode='bilinear',align_corners=True)
        f = torch.cat([x_s, f8_3, f8_4], dim=1)
        n,c,h,w = f.size()

        cam_rv = F.interpolate(self.PCM(cam_d_norm, f), (H,W), mode='bilinear', align_corners=True)
        cam = F.interpolate(cam, (H,W), mode='bilinear', align_corners=True)
        return cam, cam_rv

    def PCM(self, cam, f):
        n,c,h,w = f.size()
        cam = F.interpolate(cam, (h,w), mode='bilinear', align_corners=True).view(n,-1,h*w)
        f = self.f9(f)
        f = f.view(n,-1,h*w)
        f = f/(torch.norm(f,dim=1,keepdim=True)+1e-5)

        aff = F.relu(torch.matmul(f.transpose(1,2), f),inplace=True)
        aff = aff/(torch.sum(aff,dim=1,keepdim=True)+1e-5)
        cam_rv = torch.matmul(cam, aff).view(n,-1,h,w)
        
        return cam_rv

    def get_parameter_groups(self):
        groups = ([], [], [], [])
        print('======================================================')
        for m in self.modules():

            if (isinstance(m, nn.Conv2d) or isinstance(m, nn.modules.normalization.GroupNorm)):

                if m.weight.requires_grad:
                    if m in self.from_scratch_layers:
                        groups[2].append(m.weight)
                    else:
                        groups[0].append(m.weight)

                if m.bias is not None and m.bias.requires_grad:
                    if m in self.from_scratch_layers:
                        groups[3].append(m.bias)
                    else:
                        groups[1].append(m.bias)

        return groups

class FilteredDataset(Dataset):
    def __init__(self,base_dataset,keep_list):
        self.base=base_dataset
        self.keep_list=keep_list

        self.indices=[]
        for i in range(len(self.base)):
            name=self.base[i]['name']
            name=voc12.datasetloader.mapper_path_to_img_dict_based(name)
            if name in keep_list:
                self.indices.append(i)


    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.base[self.indices[idx]]

if __name__ == '__main__':
    txt_path=r"C:/Users/dell/Desktop/files.txt"
    with open(txt_path,"r")as f:
        keep_files=set([os.path.splitext(os.path.basename(line.strip().replace("*","")))[0] for line in f if line.strip()])
    print(f"筛选后共{len(keep_files)}个文件将被处理")

    base_dataset=voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/label_1.txt")
    dataset=FilteredDataset(base_dataset,keep_files)
    loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=4)
    model=Net()
    model.load_state_dict(torch.load("E:/DWSLNet-main/step/resnet38_SEAM_final.pth"))
    model.cuda().eval()

    save_root=r"F:/val/SEAM"
    os.makedirs(save_root,exist_ok=True)

    with torch.no_grad():
        for pack in loader:
            img=pack['img'].cuda()
            name=pack['name'][0]
            img_name=os.path.splitext(os.path.basename(name))[0]

            cam,cam_rv=model(img)
            cam_rv=cam_rv.squeeze().cpu().numpy()

            if cam_rv.ndim==3:
                refine=cam_rv[1]
            else:
                refine=cam_rv
            refine_norm=(refine-refine.min())/(refine.max()+1e-6)
            binary=(refine_norm>=0.5).astype(np.uint8)*255
            save_path=os.path.join(save_root,f"{img_name}.png")
            cv2.imwrite(save_path,binary)
            print(f"Saved:{save_path}")