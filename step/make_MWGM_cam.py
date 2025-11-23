import importlib
import os
import torch
import numpy as np
from matplotlib import pyplot as plt, cm
from tqdm import tqdm
from torch.utils.data import DataLoader
import voc12.datasetloader
from net.multi_label_net import Multi_GradCAM
from step.MWGM_Net import MWGM_GradCAM

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def run(args):
    #model=getattr(importlib.import_module(args.mwgm_network),'MWGM_GradCAM')
    model=MWGM_GradCAM()
    state_dict=torch.load('E:/DWSLNet-main/dict/water_cam.pth')
    model.load_state_dict(state_dict)
    model.eval()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=model.to(device)

    dataloader=DataLoader(
        dataset=voc12.datasetloader.MultiTemporalDataset('E:/DWSLNet-main/voc12/label_1.txt'),
        batch_size=32,
        shuffle=False,
        pin_memory=True,
        num_workers=8,
    )
    """
    for batch in tqdm(dataloader,desc="Generating GradCAM"):
        imgs=batch['img'].to(device)
        names=batch['name']
        swirs=batch['swir'].to(device)

        final_cams=model.generate_gradcam(imgs)
        for name,cam,swir in zip(names,final_cams,swirs):
            guided_cam=cam*swir
            name = voc12.datasetloader.mapper_path_to_img_dict_based(name)

            guided_cam_np = guided_cam.squeeze().cpu().detach().numpy()
            if len(guided_cam_np.shape) > 2:
                guided_cam_np = guided_cam_np[0]  # 取第一个通道
                # 或者使用 cam2_np = np.sum(cam2_np, axis=0) 对所有通道求和

            # 保存cam1热图
            plt.figure(figsize=(10, 10))
            plt.imshow(guided_cam_np, cmap=cm.jet)
            plt.colorbar(fraction=0.046, pad=0.04)
            plt.title(f'CAM1 - {name}')
            plt.axis('off')
            plt.tight_layout()
            #plt.savefig(os.path.join("F:/DWSLNet-main/result/crf2/test_diff_nbr_cam/water_cam",f"{name}.png"),
            #            bbox_inches='tight', dpi=300)
            plt.show()
            plt.close()
        """

if __name__ == '__main__':
    model = MWGM_GradCAM()
    state_dict = torch.load('E:/DWSLNet-main/dict/water_cam.pth')
    model.load_state_dict(state_dict)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    dataset=voc12.datasetloader.MultiTemporalDataset("E:/DWSLNet-main/voc12/label_1.txt",mode=10)
    pack=dataset[2063]
    name=pack['name']
    img=pack['img'].to(device)
    swir=pack['swir'].to(device)
    cam=model.generate_gradcam(img.unsqueeze(0))


    guided_cam = cam * swir
    name = voc12.datasetloader.mapper_path_to_img_dict_based(name)

    guided_cam_np = guided_cam.squeeze().cpu().detach().numpy()
    if len(guided_cam_np.shape) > 2:
        guided_cam_np = guided_cam_np[0]  # 取第一个通道
        # 或者使用 cam2_np = np.sum(cam2_np, axis=0) 对所有通道求和

    # 保存cam1热图
    plt.figure(figsize=(10, 10))
    plt.imshow(guided_cam_np, cmap=cm.jet)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(f'CAM1 - {name}')
    plt.axis('off')
    plt.tight_layout()
    # plt.savefig(os.path.join("F:/DWSLNet-main/result/crf2/test_diff_nbr_cam/water_cam",f"{name}.png"),
    #            bbox_inches='tight', dpi=300)
    plt.show()
    plt.close()

