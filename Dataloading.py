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

transform = transforms.Compose([
    transforms.ToTensor(),  
    transforms.Normalize(mean=[.5], std=[.5])
])

train_dataset = ImageDataset(train_data.imgs, train_data.labels, transform=transform)
val_dataset = ImageDataset(val_data.imgs, val_data.labels, transform=transform)
test_dataset = ImageDataset(test_data.imgs, test_data.labels, transform=transform)

train_loader = data.DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = data.DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = data.DataLoader(test_dataset, batch_size=32, shuffle=False)

images_test, labels_test = next(iter(train_loader))

#Simple Neural Network model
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

model = Simple_NN(input_size, n_classes)

#Entropy loss 
criterion = nn.CrossEntropyLoss()
output = model(images_test)
loss=criterion(output,labels_test.squeeze(1).long())
optimizer = optim.Adam(model.parameters(), lr=0.001)


#Τraining the model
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
            labels=labels.squeeze(1).long()
            val_loss += loss.item() * images.size(0)
val_loss /= len(val_loader.dataset)


for images, labels in val_loader:
    output = model(images)
    loss = criterion(output, labels.squeeze(1).long())


#Verify the model with a forward pass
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


print("\n--- Simple Neural Network ---")

output = model(images_test)

print("Input:", images_test.shape)
print("Output:", output.shape)

print(f"Epoch {epoch+1}/{num_epochs} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")