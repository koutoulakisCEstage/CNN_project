from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from collections import Counter
import medmnist

# In this file, we define the data loading and preprocessing functions for the MedMNIST dataset.
class ImageDataset(data.Dataset):

    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx]
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# data_flag = 'pathmnist'
data_flag = 'breastmnist'
download = True

info = medmnist.INFO[data_flag]
task = info['task']
n_channels = info['n_channels']
n_classes = len(info['label'])

DataClass = getattr(medmnist, info['python_class'])

print("Task:", task)
print("Channels:", n_channels)
print("Number of classes:", n_classes)
print("Labels:", info['label'])

train_data = DataClass(split='train', download=download)
val_data = DataClass(split='val', download=download)
test_data = DataClass(split='test', download=download)

train_dataset = ImageDataset(train_data.imgs, train_data.labels)
val_dataset = ImageDataset(val_data.imgs, val_data.labels)
test_dataset = ImageDataset(test_data.imgs, test_data.labels)


print("\n--- DATASET SHAPES ---")
print("Train images:", train_dataset.data.shape)
print("Train labels:", train_dataset.labels.shape)

print("Validation images:", val_dataset.data.shape)
print("Validation labels:", val_dataset.labels.shape)

print("Test images:", test_dataset.data.shape)
print("Test labels:", test_dataset.labels.shape)


print("\n--- NUMBER OF IMAGES ---")
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Test:", len(test_dataset))


datasets = {"Train": train_dataset,
    "Validation": val_dataset,
    "Test": test_dataset}

for name, dataset in datasets.items():
    counts = Counter(dataset.labels.flatten())
    print(f"\n{name}")
    for label, count in sorted(counts.items()):
        print(f"Class {label}: {count} images")


fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    image, label = train_dataset[i]
    ax.imshow(image, cmap='gray')
    ax.set_title(f"Label: {label.item()}")
    ax.axis('off')

plt.tight_layout()
plt.show()