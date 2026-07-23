import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from data_proc.augmentation import Augmentations
from data_proc.augmentation import RemoveEyeBackground
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import convolve1d
from scipy.signal.windows import triang


class Retinal_Dataset(Dataset):
    def __init__(self, df, data_root=None, size=320, is_train=True, test_mode=False, train_val_split='patient',
                 age_norm=False, debug=False, reweight='none', lds=False, lds_kernel='gaussian', lds_ks=5, lds_sigma=2):
        """
        train_val_split: "simple" or "patient"

        """
        # self.paths = list(df.filename)

        # self.label = list(df.label)
        if debug:
            df = df[:1000]
        self.df = df
        self.data_root = data_root
        self.size = size
        self.is_train = is_train
        self.age_norm = age_norm
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # imagenet stats
        self.weights_dict = np.ones(100)
        # The original repository references _prepare_weights, but that helper is not included.
        # Keep uniform sample weights for UKB retraining.
        self.weights = np.ones(len(df), dtype=np.float32)
        self.test_mode = test_mode
        print('total samples number is: ', len(df.filename))

        if self.is_train:
            self.transform = Augmentations(size=size)

        else:
            self.transform = transforms.Compose([# RemoveEyeBackground(),
                                                 transforms.Resize((size, size)),
                                                 transforms.ToTensor(),
                                                 transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
                                                 ])

        # Splits are prepared in the CSV. Do not split again inside the Dataset.
        self.img_dirs = np.array(df.filename)
        self.labels = np.array(df.label)
        self.data_source = np.array(df.data_source)
        mode = 'test' if test_mode else ('train' if is_train else 'validation')
        print(f'{mode} samples number is: ', len(self.img_dirs))

    def __len__(self):
        return len(self.img_dirs)

    def __getitem__(self, idx):
        # print(len(self.weights), len(self.labels))
        # dealing with the image
        if self.data_root is not None:
            img_dir = os.path.join(self.data_root, self.img_dirs[idx])
        else:
            img_dir = self.img_dirs[idx]

        image = Image.open(img_dir).convert('RGB')
        image = self.transform(image)

        if self.age_norm:
            target = (torch.tensor(self.labels[idx], dtype=torch.float) - 30.) / 5.
        else:
            target = torch.tensor(self.labels[idx], dtype=torch.float) - 15 

        weight = torch.tensor(1.0, dtype=torch.float32)
        if self.test_mode:
            return image, target, weight, self.img_dirs[idx], self.data_source[idx]
        return image, target, weight, self.img_dirs[idx], self.data_source[idx]


    def show(self, idx):
        image, target, _, __ = self.__getitem__(idx)
        print(_)
        stds = np.array([0.229, 0.224, 0.225])
        means = np.array([0.485, 0.456, 0.406])
        img = ((image.numpy().transpose((1, 2, 0)) * stds + means) * 255).astype(np.uint8)
        plt.imshow(img)
        plt.title("The retinal age is {}!".format(target.item()))


if __name__ == '__main__':
    csv = pd.read_csv('/media/zyi/080c2d74-aa6d-4851-acdc-c9588854e17c/retinal_age_projects/mixed_data_final.csv')
    csv = csv[csv.is_train==0]
    data = Retinal_Dataset(df=csv, data_root='/media/zyi/litao/retinal_age_projects/',
                           is_train=True, test_mode=False, reweight='sqrt_inv', lds=True, debug=False)
