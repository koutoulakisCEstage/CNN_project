from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms

import medmnist

#In this file, we define the data loading and preprocessing functions for the MedMNIST dataset.
#The MedMNIST dataset is a collection of medical images that can be used for various machine learning tasks, such as classification and segmentation. 
#The code below includes functions to load the dataset, apply transformations, and create data loaders for training and evaluation.
class ImageDataset(data.Dataset):
    #The ImageDataset class is a custom dataset class that inherits from the PyTorch Dataset class.
    #The constructor (__init__) takes in the data, labels, and an optional transform parameter.
    #Transforms are used to apply data augmentation or preprocessing techniques to the images before they are fed into the model.
    def __init__(self, data, labels,transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform 
    # This is useful for iterating over the dataset during training or evaluation.
    def __len__(self):
        return len(self.data)
    #It retrieves a single sample from the dataset based on the provided index (idx).
    def __getitem__(self, idx):
        image = self.data[idx]
        label = self.labels[idx]
        #If a transform is provided, it applies the transform to the image before returning it along with its corresponding label.
        if self.transform:
            image = self.transform(image)
        #it returns the image and label as a tuple. This allows the DataLoader to access individual samples during training or evaluation.
        return image, label
# 
data_flag = 'pathmnist'
# data_flag = 'breastmnist'
download = True

info = medmnist.INFO[data_flag]
task = info['task']
n_channels = info['n_channels']
n_classes = len(info['label'])

DataClass = getattr(medmnist, info['python_class'])
