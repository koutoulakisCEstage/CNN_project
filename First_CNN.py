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

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5] * n_channels, std=[.5] * n_channels)
])

train_dataset = ImageDataset(train_data.imgs, train_data.labels, transform=transform)
val_dataset = ImageDataset(val_data.imgs, val_data.labels, transform=transform)
test_dataset = ImageDataset(test_data.imgs, test_data.labels, transform=transform)

train_loader = data.DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = data.DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = data.DataLoader(test_dataset, batch_size=32, shuffle=False)

images_test, labels_test = next(iter(train_loader))


class convolutional_NN(nn.Module):
    def __init__(self, n_channels, n_classes, image_height, image_width):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.conv1 = nn.Conv2d(in_channels=n_channels, out_channels=16, kernel_size=3)
        self.ReLU = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3)
        self.flatten = nn.Flatten()

        with torch.no_grad():
            dummy_input = torch.zeros(1, n_channels, image_height, image_width)
            output = self.conv1(dummy_input)
            output = self.ReLU(output)
            output = self.pool(output)
            output = self.conv2(output)
            output = self.ReLU(output)
            output = self.pool(output)
            flatten_size = self.flatten(output).shape[1]

        self.fc = nn.Linear(flatten_size, n_classes)

    def forward(self, x):
        x=self.conv1(x)
        x=self.ReLU(x)
        x=self.pool(x)
        x=self.conv2(x)
        x=self.ReLU(x)
        x=self.pool(x)
        x=self.flatten(x)
        x=self.fc(x)
        return x


class Simple_NN(nn.Module):
    def __init__(self,input_size,n_classes):
        super().__init__()
        self.input_size = input_size
        self.n_classes = n_classes
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(input_size, n_classes)

    def forward(self,x):
        x = self.flatten(x)
        x = self.fc(x)
        return x


image_height = train_dataset.data.shape[1]
image_width = train_dataset.data.shape[2]
n_channels = train_dataset[0][0].shape[0]

input_size = n_channels * image_height * image_width

model = convolutional_NN(n_channels, n_classes, image_height, image_width)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10

for epoch in range(num_epochs):
    val_loss = 0.0
    train_loss = 0.0
    model.train()

    for images, labels in train_loader:
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels.squeeze(1).long())
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * images.size(0)

    train_loss /= len(train_loader.dataset)

    model.eval()

    with torch.no_grad():
        for images, labels in val_loader:
            output = model(images)
            loss = criterion(output, labels.squeeze(1).long())
            val_loss += loss.item() * images.size(0)

    val_loss /= len(val_loader.dataset)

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

print("\n--- Data ready to use ---")
print(images_test.shape)
print(labels_test.shape)
print(type(images_test))
print(images_test.dtype)

datasets = {"Train": train_dataset,
    "Validation": val_dataset,
    "Test": test_dataset}

print("\n--- Convolutional Neural Network ---")

model.eval()
with torch.no_grad():
    output = model(images_test)

print("Input:", images_test.shape)
print("Output:", output.shape)

print(f"Epoch {epoch+1}/{num_epochs} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")
