from datasets.dataset import CIFAR10, CIFAR100, CIFAR100Attack,\
     CIFAR100Corrupt, CIFAR100NoisyCore, CIFAR100AttackCore,\
        CIFAR100Noisy, CIFAR100Core, CIFAR100CorruptCore
# from datasets.dataset import TinyNoisy, TinyAttack, TinyAttackCore, TinyNoisyCore
from datasets.folder import ImageFolder, ImageFolderCore

import sys
# sys.path.append('/home/bingxing2/ailab/yangsuorong/Code/Experiment/DDP/Experiment/Experiment-Tiny')
from lars import Lars

import torchvision.transforms as transforms
from torchvision.models import resnet50
from torch.optim.lr_scheduler import StepLR, MultiStepLR
import torch
import torch.nn as nn
import torchvision
import numpy as np
import random
import os

class Cutout(object):
    def __init__(self, n_holes, length):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)

        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask

        return img
    
def get_dataset(args, transform, train=True):
    data = args.dataset
    
    if data == "CIFAR100":
        dataset = CIFAR100(root=args.data, train=train, transform=transform)
    elif data == 'CIFAR10':
        dataset = CIFAR10(root=args.data, train=train, transform=transform)
    elif data == "CIFAR100A":
        dataset = CIFAR100Attack(root=args.data, train=train, transform=transform)
    elif data == "CIFAR100N":
        dataset = CIFAR100Noisy(root=args.data, train=True, transform=transform)
    elif data == "CIFAR100C":
        dataset = CIFAR100Corrupt(root=args.data, transform=transform)
    elif data == "tiny" or data == "tinyC":
        data_root = "train" if train else "val"
        data_root = os.path.join(args.data, data_root)        
        dataset = ImageFolder(root=data_root, transform=transform)
    elif data == "tinyA":
        dataset = TinyAttack(root="data/tiny-imagenet-200/train", transform=transform) 
    elif data == "tinyN":
        dataset = TinyNoisy(root="data/tiny-imagenet-200/train", transform=transform) 
    else:
        raise NotImplementedError("{} is not a valid dataset name.".format(data))
    
    return dataset


def get_coreset(args, transform, drop_id):
    data = args.dataset
    
    if data == "CIFAR100":
        dataset = CIFAR100Core(root=args.data, train=True, transform=transform, drop_id=drop_id)
    elif data == "CIFAR100A":
        dataset = CIFAR100AttackCore(root=args.data, train=True, transform=transform, drop_id=drop_id)
    elif data == "CIFAR100N":
        dataset = CIFAR100NoisyCore(root=args.data, train=True, transform=transform, drop_id=drop_id)
    elif data == "CIFAR100C":
        dataset = CIFAR100CorruptCore(root=args.data, transform=transform, drop_id=drop_id)
    elif data == "tiny" or data == "tinyC":
        data_root = os.path.join(args.data, "train")        
        dataset = ImageFolderCore(root=data_root, transform=transform, drop_id=drop_id)
    elif data == "tinyA":
        dataset = TinyAttackCore(root="data/tiny-imagenet-200/train", transform=transform, drop_id=drop_id) 
    elif data == "tinyN":
        dataset = TinyNoisyCore(root="data/tiny-imagenet-200/train", transform=transform, drop_id=drop_id) 
    else:
        raise NotImplementedError("{} is not a valid dataset name.".format(data))
    
    return dataset

def get_model(args):
    model_name = args.arch
    if "CIFAR100" in args.dataset:
        num_classes = 100
    elif 'CIFAR10' in args.dataset:
        num_classes = 10
    elif "tiny" in args.dataset:
        num_classes = 200
    
    if model_name == "resnet18":
        model = ResNet18(num_classes=num_classes)
    elif model_name == "resnet34":
        model = ResNet34(num_classes=num_classes)
    elif model_name == "resnet50":
        model = resnet50(num_classes=num_classes)
    elif model_name == "googlenet":
        model = GoogLeNet(num_classes=num_classes)
    elif model_name == "efficientnet":
        model = EfficientNetB0(num_classes=num_classes)
    elif model_name == "senet":
        model = SENet18(num_classes=num_classes)
    elif model_name == "vgg16":
        model = VGG("VGG16", num_classes=num_classes)
    elif model_name == "shufflenet":
        model = ShuffleNetV2(net_size=1, num_classes=num_classes)
    else:
        raise NotImplementedError("Model name {} not valid!".format(model_name))

    return model


def get_optimizer_and_scheduler(args, model,train_loader):
    # optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    optimizer = Lars(model.parameters(), args.lr,
                    momentum=args.momentum,
                    weight_decay=args.weight_decay)
    # lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr,
    #                                                 steps_per_epoch=len(train_loader),
    #                                                 epochs=args.epoch)
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr,
                                                    steps_per_epoch=len(train_loader),
                                                    epochs=args.epoch, div_factor=args.div_factor,
                                                    final_div_factor=args.final_div, pct_start=args.pct_start)

    return optimizer, lr_scheduler


def get_transforms(args, train=True):
    data = args.dataset
    
    if "CIFAR100" in data or "CIFAR10" in data:
        TRAIN_MEAN = [0.50707, 0.48654, 0.44091]
        TRAIN_STD = [0.26733, 0.25643, 0.27615]
        
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(TRAIN_MEAN, TRAIN_STD),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(TRAIN_MEAN, TRAIN_STD),
        ])
        
        if train:
            transform = train_transform
        else:
            transform = test_transform
            
    elif "tiny" in data:
        TRAIN_MEAN=[0.4802, 0.4481, 0.3975]
        TRAIN_STD=[0.2770, 0.2691, 0.2821]
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(55),
            transforms.Resize(64),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(TRAIN_MEAN, TRAIN_STD),
            # Cutout(n_holes=1, length=16),
        ])
    
        test_transform = transforms.Compose([
            transforms.Resize(int(64 / 0.875)),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(TRAIN_MEAN, TRAIN_STD),
        ])
        if train:
            transform = train_transform
        else:
            transform = test_transform
    else:
        raise NotImplementedError("{} is not a valid dataset name!".format(data))
    
    return transform

def set_seed(seed):
    print(f"Using seed {seed}")
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True


def get_extractor(args):
    model_name = args.arch
    if "CIFAR100" in args.dataset:
        num_classes = 100
    elif "CIFAR10" in args.dataset:
        num_classes = 10
    else:
        num_classes = 200
    # num_classes = 100 if "CIFAR100" in args.dataset else 200
    
    if model_name == "resnet50":
        model = ResNet50Extractor(num_classes)
        if num_classes == 200:
            model = ResNetExtractorT()
    elif model_name == "vgg":
        model = VGGExtractor("VGG16", num_classes)
    elif model_name == "shufflenet":
        model = ShuffleNetExtractor(net_size=1, num_classes=num_classes)
    else:
        raise NotImplementedError("Only three types of extractors(resnet50, vgg, shufflenet) are implemented and tested.")
    
    return model


@torch.no_grad()
def eval(model, loader, criterion, device):
    model.eval()
    losses, correct = 0, 0
    
    for img, target in loader:
        img, target = img.to(device), target.to(device)
        output = model(img)
        loss = criterion(output, target)
        loss = torch.mean(loss)
        losses += loss.item()
        preds = output.argmax(1)
        correct += torch.eq(preds, target).float().sum().cpu().numpy()

    acc = correct / len(loader.dataset)
    losses /= len(loader)
    return losses, acc