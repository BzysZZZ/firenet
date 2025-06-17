import importlib
import os
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import voc12.datasetloader
from net.multi_label_net import Multi_GradCAM
from step.MWGM_Net import MWGM_GradCAM

def run(args):
    #model=getattr(importlib.import_module(args.mwgm_network),'MWGM_GradCAM')
    model=Multi_GradCAM()
    state_dict=torch.load('E:/DWSLNet-main/sess/multi_weitiao.pth')
    #model.load_state_dict(torch.load(args.lb_weights_name+'.pth'),strict=False)
    #model.eval()
    model.load_state_dict(state_dict)
    model.eval()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=model.to(device)

    dataloader=DataLoader(
        dataset=voc12.datasetloader.MultispectralClassificationDataset('voc12/label_1.txt',args.voc12_root),
        batch_size=args.lb_batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=8,
    )
    for batch in tqdm(dataloader,desc="Generating GradCAM"):
        imgs=batch['img'].to(device)
        names=batch['name']

        final_cams=model.generate_gradcam(imgs)
        for name,cam in zip(names,final_cams):
            name=voc12.datasetloader.mapper_path_to_img_dict_based(name)
            path=os.path.join(args.cam_out_dir,f"{name}_weitiao_wuyindao.npy")
            np.save(path,cam.cpu().numpy())

