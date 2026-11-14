import torch
import torchvision
from torch.utils.data import Dataset
from tqdm import tqdm
import torch.nn as nn
import random
import numpy as np
import torch.optim as optim
import torchvision.transforms as transforms
import pandas as pd
from io import BytesIO
from PIL import Image
import ast


class CIFAR10CSVDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform
        self.labels = self.data['label'].values

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_str = self.data.iloc[idx]['img']
        img_dict = ast.literal_eval(img_str)

        image = Image.open(BytesIO(img_dict['bytes']))
        image = transforms.ToTensor()(image)

        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label


def set_random(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(batch_size=4):
    normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    trainset = CIFAR10CSVDataset(
        './data/train.csv', transform=normalize)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = CIFAR10CSVDataset(
        './data/test.csv', transform=normalize)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader, testloader


def train(net, trainloader, lr, num_epochs=2):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    for epoch in range(num_epochs):
        net.train()
        running_loss, n_batchs, total,  correct = 0.0, 0, 0, 0
        for images, labels in tqdm(
                trainloader, desc='Epoch '+str(epoch), unit='b'):
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            running_loss += loss.item()
            n_batchs += 1

        loss = running_loss / n_batchs
        accuracy = 100 * correct / total
        print('Epoch %d training loss: %.3f training accuracy: %.3f%%' % (
            epoch, loss, accuracy))


def test(net, testloader):
    correct = 0
    total = 0
    with torch.no_grad():
        net.eval()
        for images, labels in tqdm(testloader, desc='Test', unit='b'):
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print('Accuracy of the network on the 10000 test set: %.2f%%' % (
        100 * correct / total))
