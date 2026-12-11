import os
import torch.nn as nn
import torchvision
from torch import optim
from torchvision import transforms

from .infobatch import InfoBatch
from .lars import Lars
from .model import ResNet18
from .folder import ImageFolder
from .robustness import PerturbedTinyImageNet, load_tiny_validation
from .clip_prefilter import apply_clip_prefilter
from .resnet import get_resnet

class ResNet(nn.Module):
    def __init__(self, model_name, num_classes=1000, return_features=False, pretrained=False):
        super().__init__()
        # 加载预训练模型
        if model_name.lower() == 'r18':
            self.backbone = torchvision.models.resnet18(pretrained=pretrained, num_classes=num_classes)
        elif model_name.lower() == 'r50':
            self.backbone = torchvision.models.resnet50(pretrained=pretrained, num_classes=num_classes)
        elif model_name.lower() == 'r101':
            self.backbone = torchvision.models.resnet101(pretrained=pretrained, num_classes=num_classes)
        else:
            raise ValueError("Model not supported")

        self.return_features = return_features

        # 保存原始分类层
        self.fc = self.backbone.fc

        # 移除原始分类层，保留特征提取器
        self.backbone.fc = nn.Identity()

    def forward(self, x):
        features = self.backbone(x)  # [batch_size, 2048]
        logits = self.fc(features)  # [batch_size, num_classes]

        if self.return_features:
            return logits, features
        else:
            return logits

def get_model(model_name, num_classes):
    if model_name.lower() == 'r18':
        return ResNet18(num_classes)
    return ResNet(model_name, num_classes=num_classes)
    # return get_resnet(model_name)

def get_transform(dataset):
    if "cifar" in dataset:
        stats = ((0.5074, 0.4867, 0.4411), (0.2011, 0.1987, 0.2025))
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ])

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ])
    # elif "tiny" in dataset:
    #     TRAIN_MEAN = [0.485, 0.456, 0.406]
    #     TRAIN_STD = [0.229, 0.224, 0.225]
    #     train_transform = transforms.Compose([
    #         transforms.TrivialAugmentWide(),
    #         transforms.RandomResizedCrop(55),
    #         transforms.Resize(64),
    #         transforms.RandomHorizontalFlip(),
    #         transforms.ToTensor(),
    #         transforms.Normalize(TRAIN_MEAN, TRAIN_STD),
    #     ])
    #
    #     test_transform = transforms.Compose([
    #         transforms.Resize(int(64 / 0.875)),
    #         transforms.CenterCrop(64),
    #         transforms.ToTensor(),
    #         transforms.Normalize(TRAIN_MEAN, TRAIN_STD),
    #     ])
    elif "tiny" in dataset:
        stats = ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821))
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(55),
            transforms.Resize(64),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ])

        test_transform = transforms.Compose([
            transforms.Resize(int(64 / 0.875)),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(*stats)
        ])
    else:
        raise NotImplementedError("dataset {} is not supported".format(dataset))

    return train_transform, test_transform

def get_dataset(args, train_transform=None, test_transform=None):
    noise_mode = getattr(args, 'noise_mode', 'clean')
    if noise_mode != 'clean' and args.dataset != 'tinyimagenet':
        raise ValueError('noisy/corrupted modes currently support tinyimagenet only')
    if args.dataset == 'cifar10':
        trainset = torchvision.datasets.CIFAR10(
            root=args.dataset_path, train=True, download=True, transform=train_transform
        )
        testset = torchvision.datasets.CIFAR10(
            root=args.dataset_path, train=False, download=True, transform=test_transform
        )
        num_classes = 10
    elif args.dataset == 'cifar100':
        trainset = torchvision.datasets.CIFAR100(
            root=args.dataset_path, train=True, download=True, transform=train_transform
        )
        testset = torchvision.datasets.CIFAR100(
            root=args.dataset_path, train=False, download=True, transform=test_transform
        )
        num_classes = 100
    elif args.dataset == 'tinyimagenet':
        base_folder = os.path.join(args.dataset_path, 'tiny-imagenet-200')
        if os.path.isdir(os.path.join(args.dataset_path, 'train')):
            base_folder = args.dataset_path
        train_folder = os.path.join(base_folder, 'train')
        test_folder = os.path.join(base_folder, 'val')

        trainset = ImageFolder(root=train_folder, train=True,
                               transform=train_transform if noise_mode == 'clean' else None)
        if noise_mode != 'clean':
            trainset = PerturbedTinyImageNet(
                trainset, noise_mode, ratio=getattr(args, 'noise_ratio', 0.2),
                seed=getattr(args, 'seed_dataset', 42), transform=train_transform,
            )
        testset = load_tiny_validation(test_folder, trainset.class_to_idx, test_transform)
        num_classes = len(trainset.classes)
    else:
        raise ValueError(f"未知的数据集: {args.dataset_name}.")

    if getattr(args, 'clip_prefilter', False):
        trainset = apply_clip_prefilter(trainset, args)

    trainset = InfoBatch(
        trainset,
        ratio=args.ratio,
        num_epoch=args.num_epoch,
        delta=args.delta,
        prune_method=args.prune_method,
        bandit_enabled=getattr(args, 'bandit_enabled', True),
        use_staleness=getattr(args, 'use_staleness', True),
        bandit_lr=getattr(args, 'bandit_lr', 1e-3),
        bandit_hidden_dim=getattr(args, 'bandit_hidden_dim', 32),
        bandit_baseline_momentum=getattr(args, 'bandit_baseline_momentum', 0.9),
        bandit_entropy_coef=getattr(args, 'bandit_entropy_coef', 1e-3),
        bandit_seed=getattr(args, 'seed', None),
        use_hardness=getattr(args, 'use_hardness', True),
        use_progress=getattr(args, 'use_progress', True),
        use_forgetting=getattr(args, 'use_forgetting', True),
    )

    return trainset, testset, num_classes


def get_optimizer(args, model):
    if args.optimizer.lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                              weight_decay=args.weight_decay, nesterov=True)
    elif args.optimizer.lower() == 'lars':
        optimizer = Lars(model.parameters(), lr=args.lr, momentum=args.momentum,
                         weight_decay=args.weight_decay)
    elif args.optimizer.lower() == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Optimizer {args.optimizer} not supported")

    return optimizer
