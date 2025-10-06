import rasterio
import torch
from torchvision import transforms
import numpy as np

def compute_mean_std(image_data):
    mean=image_data.mean(axis=(1,2))
    std=image_data.std(axis=(1,2))
    return mean,std

def normalize_img(image_data,mean,std):
    image_data=image_data/255.0
    for i in range(image_data.shape[0]):
        image_data[i]=(image_data[i]-mean[i])/std[i]
    return image_data

def read_image(image_path):
    with rasterio.open(image_path) as src:
        img_data=src.read()
    return img_data

def process_img(img_data):
    mean,std=compute_mean_std(img_data)
    normalize_img_data=normalize_img(img_data,mean,std)
    normalize_img_data=torch.tensor(normalize_img_data,dtype=torch.float32)
    return normalize_img_data

if __name__ == '__main__':
    img_path='E:/mapper/loc4patch/patch/patch_0822_1_tile_0000.tif'
    img=read_image(img_path)