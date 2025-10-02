import argparse
import voc12.datasetloader
import numpy as np

if __name__ == '__main__':

    parser=argparse.ArgumentParser()
    parser.add_argument('--train_list',default='E:/mapper/train_mul.txt',type=str)
    parser.add_argument('--val_list',default='E:/mapper/val_mul.txt',type=str)
    parser.add_argument('--out',default='cls_labels_mul.npy',type=str)
    args=parser.parse_args()

    d=voc12.datasetloader.load_image_label_list_from_txt()
    np.save(args.out,d)
