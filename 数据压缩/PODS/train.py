import argparse
import pickle
import os
from tqdm import tqdm
from datasets.folder import ImageFolder
from infobatch import InfoBatch

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=256, help="training batch size")
    parser.add_argument("--data", type=str, default="/nas/ganhai/projects/RLAugment/data/tiny-imagenet-200/",
                        help="path to save/load data")
    parser.add_argument("--dataset", type=str, default="tiny", help="dataset to train on")
    parser.add_argument("--epoch", type=int, default=90, help="train epochs")
    parser.add_argument("--eval_freq", default=2000, help="evaluate frequency during training")
    parser.add_argument("--model_dir", default="./ckpt", help="dir to save model")
    parser.add_argument("--lr", default=6.4, help="learning rate", type=float)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", default=False, type=bool, help="whether to save model checkpoint or not")
    parser.add_argument("--arch", default="resnet50", help="backbone architecture")
    parser.add_argument("--cuda_device", default='0', type=str, help="cuda device id")
    parser.add_argument('--ratio', default=0.5, type=float)
    parser.add_argument('--delta', default=0.875, type=float)
    parser.add_argument('--alpha', default=0.05, type=float)
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                        help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=5e-4, type=float,
                        metavar='W', help='weight decay (default: 1e-4)',
                        dest='weight_decay')

    parser.add_argument('--div_factor', default=25, type=float, help='initial_lr = max_lr/div_factor')
    parser.add_argument('--final_div', default=10000, type=float, help='final_lr = initial_lr/final_div_factor')
    parser.add_argument('--pct_start', default=0.3, type=float, help='percentage of cycle spent increasing lr')

    args = parser.parse_args()
    return args

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet50
import numpy as np
import pandas as pd
from torchvision import transforms, utils
from utils import get_dataset, get_model, get_transforms, set_seed, \
    get_optimizer_and_scheduler


def main(args):
    device = args.device

    train_transform = get_transforms(args, train=True)
    test_transform = get_transforms(args, train=False)

    trainset = ImageFolder(root=os.path.join(args.data, 'train'), transform=train_transform)
    trainset = InfoBatch(trainset, args.ratio, args.epoch, args.delta)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, pin_memory=True, sampler=trainset.pruning_sampler(),
                             num_workers=16)

    data_test = get_dataset(args, transform=test_transform, train=False)
    testloader = DataLoader(data_test, batch_size=32, pin_memory=True, num_workers=16)

    print("trainset size:", len(trainloader.dataset))

    model = get_model(args)
    model = model.to(args.device)
    optimizer, scheduler = get_optimizer_and_scheduler(args, model, trainloader)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1, reduction='none')

    global best_acc
    best_acc = 0.0

    for epoch in range(args.epoch):
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr,
                                                        steps_per_epoch=len(trainloader),
                                                        epochs=args.epoch, div_factor=args.div_factor,
                                                        final_div_factor=args.final_div, pct_start=args.pct_start,
                                                        last_epoch=epoch * len(trainloader) - 1)

        model.train()
        # for i, (img, target, indices, rescale_weight) in enumerate(trainloader):
        #     # img, target, indices, rescale_weight
        #     img, target, rescale_weight = img.to(device), target.to(device), rescale_weight.to(device)
        #     output = model(img)
        #     sample_wise_loss = criterion(output, target)
        #     scores = sample_wise_loss.detach().cpu().numpy()
        #     pred = output.argmax(1)
        #     acc = torch.eq(pred, target).float().mean().cpu().numpy()
        #
        #     optimizer.zero_grad()
        #     loss = sample_wise_loss * rescale_weight
        #     loss = torch.mean(loss)
        #     loss.backward()
        #     optimizer.step()
        #
        #     # trainset.__setscore__(indices.detach().cpu().numpy(), scores)
        #
        #     scheduler.step()

        total_acc, total_samples = 0.0, 0
        for i, (img, target) in enumerate(trainloader):
            # img, target, indices, rescale_weight
            img, target = img.to(device), target.to(device)
            output = model(img)
            loss = criterion(output, target)

            pred = output.argmax(1)
            correct = torch.eq(pred, target).sum().item()
            total_acc += correct
            total_samples += target.size(0)

            optimizer.zero_grad()
            loss = torch.mean(loss)
            loss.backward()
            optimizer.step()

            scheduler.step()

        test(testloader, model, device)
        print(f"Epoch: {epoch}, Best accuracy: {best_acc}, train acc: {total_acc * 100 / total_samples:.2f}")


def test(testloader, model, device):
    global best_acc
    model.eval()
    test_loss, correct, total = 0, 0, 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100. * correct / total

    if acc > best_acc:
        best_acc = acc

if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    main(args)
