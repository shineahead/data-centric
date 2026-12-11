from torch.utils.data import Dataset
import torch
import torchvision
from torchvision import transforms

DATASET_NUM = {
    'mnist': 60000,
    'cifar10': 50000,
    'cifar100': 50000,
    'tiny-imagenet': 100000,
    'imagenet': 1281167,
}

        

    

        
    

class CIFAR10(Dataset):
    def __init__(self, root, train=True, fine_label=True, transform=None, download=False, cls_transform=None, aug=None):
        cifar_dataset = torchvision.datasets.CIFAR10(root=root, train=train, download=download)
        self.data = cifar_dataset.data
        self.labels = cifar_dataset.targets
        
        self.train = train
        self.is_magnitude = False
        self.MAGNITUDE = torch.zeros(len(self.data))
        stats = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        self.cls_transform = cls_transform  # Store the provided cls_transform
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32,padding=4,padding_mode="reflect"),
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ]) if cls_transform is None else cls_transform
        self.test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ])
        print(self.train_transform)

    def set_MAGNITUDE(self, idx, magnitude):
        self.MAGNITUDE[idx] = magnitude
    def __getitem__(self, index):
        if self.train:
            img, target = self.data[index], int(self.labels[index]) 
            normalized_img = self.train_transform(img)
            return index, normalized_img, target
        else:
            img, target = self.data[index], int(self.labels[index])
            normalized_img = self.test_transform(img)
            return normalized_img, target
    def __len__(self):
        return len(self.data)

class CIFAR100(Dataset):
    def __init__(self, root, train=True, fine_label=True, transform=None, download=False, cls_transform=None, aug=None):
        cifar_dataset = torchvision.datasets.CIFAR100(root=root, train=train, download=download)
        self.data = cifar_dataset.data
        self.labels = cifar_dataset.targets
        
        self.train = train
        self.is_magnitude = False
        self.MAGNITUDE = torch.zeros(len(self.data))
        stats = ((0.5074,0.4867,0.4411),(0.2011,0.1987,0.2025))
        self.cls_transform = cls_transform  # Store the provided cls_transform
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32,padding=4,padding_mode="reflect"),
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ]) if cls_transform is None else cls_transform
        self.test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ])
        print(self.train_transform)

    def set_MAGNITUDE(self, idx, magnitude):
        self.MAGNITUDE[idx] = magnitude
    def __getitem__(self, index):
        if self.train:
            img, target = self.data[index], int(self.labels[index]) 
            normalized_img = self.train_transform(img)
            return index, normalized_img, target
        else:
            img, target = self.data[index], int(self.labels[index])
            normalized_img = self.test_transform(img)
            return normalized_img, target
    def __len__(self):
        return len(self.data)
