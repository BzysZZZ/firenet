from voc12.datasetloader import MultiTemporalDataset
from net.resnet50 import resnet50
import torch
from torch.utils.data import DataLoader
from net.mutitemp_net import Base_net

if __name__ == '__main__':
    dataset=MultiTemporalDataset("E:/DWSLNet-main/voc12/label_1.txt",mode=10)
    model=Base_net()
    model.load_state_dict(torch.load('E:/DWSLNet-main/dict/resnet50_1.pth'))

    model.eval()
    dataset_loader=DataLoader(dataset)
    for _,pack in enumerate(dataset_loader):
        img=pack['img']
        result=model(img)
        print(1)