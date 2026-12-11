import os
import torch
import numpy as np
import torchvision
import math
import time
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from collections import defaultdict
from torch.utils.data import Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from operator import itemgetter
from typing import Iterator, List, Optional, Union
import builtins

def get_custom_dynamic_ratio(mean_val, nowepoch):
    if mean_val >= 0.5:
        x = 2 * mean_val - 0.95
        x = max(0.0, min(1.0, x))
        if nowepoch % 2 == 0:
            return 0.95
        else:
            return x
    else:
        best_diff = float('inf')
        best_base = 0.05
        best_n = 1
        for base_val in [0.05, 0.1]:
            for n in range(1, 200):
                current_mean = (0.95 + n * base_val) / (n + 1)
                diff = abs(current_mean - mean_val)
                if diff < best_diff:
                    best_diff = diff
                    best_base = base_val
                    best_n = n
        cycle_length = best_n + 1
        if nowepoch % cycle_length == 0:
            return 0.95
        else:
            return best_base

class InfoBatch(Dataset):
    def __init__(self, dataset, ratio=0.5, num_epoch=None, delta=None):
        self.dataset = dataset
        self.ratio = ratio
        self.num_epoch = num_epoch
        self.delta = delta
        self.scores = np.ones([len(self.dataset)])
        self.transform = dataset.transform
        self.weights = np.ones(len(self.dataset))
        self.save_num = 0
        self.epoch = 0

    def __setscore__(self, indices, values):
        self.scores[indices] = values

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        data, target = self.dataset[index]
        weight = self.weights[index]
        # return data, target, index, weight

        return data, target

    def random_select(self):
        length = len(self.dataset)
        indices = np.arange(length)
        size = int(self.ratio * length)

        keep_index = np.random.choice(indices, size=size, replace=False)
        return keep_index

    def prune(self):
        # prune samples that are well learned, rebalence the weight by scaling up remaining
        # well learned samples' learning rate to keep estimation about the same
        # for the next version, also consider new class balance
        return self.random_select()

        if self.epoch==0:
            keep_ratio=1
        else:
            if self.ratio==0.7:
                if self.epoch%2==1:
                    keep_ratio=0.9
                else:
                    keep_ratio=0.5
            elif self.ratio==0.5:
                if self.epoch%2==1:
                    keep_ratio=0.95
                else:
                    keep_ratio=0.05
            elif self.ratio==0.3:
                if self.epoch%4==1:
                    keep_ratio=0.95
                else:
                    keep_ratio=0.1
            else:
                keep_ratio=get_custom_dynamic_ratio(self.ratio, self.epoch)
        sorted_indices = np.argsort(-self.scores).tolist()
        n_total = len(self.scores)
        n_keep = int(keep_ratio * n_total)
        pruned_samples = sorted_indices[:n_keep]

        print('Cut {} samples for next iteration'.format(len(self.dataset) - len(pruned_samples)))

        self.save_num += len(self.dataset) - len(pruned_samples)
        np.random.shuffle(pruned_samples)
        self.epoch += 1

        self.weights[pruned_samples] = 1 / keep_ratio

        return pruned_samples

    def pruning_sampler(self):
        return InfoBatchSampler(self, self.num_epoch, self.delta)

    def no_prune(self):
        samples = list(range(len(self.dataset)))
        np.random.shuffle(samples)
        return samples

    def mean_score(self):
        return self.scores.mean()

    def normal_sampler_no_prune(self):
        return InfoBatchSampler(self.no_prune)

    def get_weights(self, indexes):
        return self.weights[indexes]

    def total_save(self):
        return self.save_num

    def reset_weights(self):
        self.weights = np.ones(len(self.dataset))


class InfoBatchSampler:
    def __init__(self, infobatch_dataset, num_epoch=math.inf, delta=1):
        self.iterator = None
        self.seq = None

        self.infobatch_dataset = infobatch_dataset
        self.stop_prune = num_epoch * delta
        self.seed = 0

        self.reset()

    def reset(self):
        # np.random.seed(self.seed)
        self.seed += 1
        if self.seed > self.stop_prune:
            if self.seed <= self.stop_prune + 1:
                self.infobatch_dataset.reset_weights()
            # self.seq = self.infobatch_dataset.no_prune()
            self.seq = self.infobatch_dataset.prune()
        else:
            self.seq = self.infobatch_dataset.prune()

        self.iterator = iter(self.seq)

    def __next__(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.reset()
            raise StopIteration

    def __len__(self):
        return len(self.seq)

    def __iter__(self):
        return self

class DatasetFromSampler(Dataset):
    """Dataset to create indexes from `Sampler`.
    Args:
        sampler: PyTorch sampler
    """

    def __init__(self, sampler: Sampler):
        """Initialisation for DatasetFromSampler."""
        self.sampler = sampler
        self.sampler_list = None

    def __getitem__(self, index: int):
        """Gets element of the dataset.
        Args:
            index: index of the element in the dataset
        Returns:
            Single element by index
        """
        if self.sampler_list is None:
            self.sampler_list = list(self.sampler)
        return self.sampler_list[index]

    def __len__(self) -> int:
        """
        Returns:
            int: length of the dataset
        """
        return len(self.sampler)

class DistributedSamplerWrapper(DistributedSampler):
    """
    Wrapper over `Sampler` for distributed training.
    Allows you to use any sampler in distributed mode.
    It is especially useful in conjunction with
    `torch.nn.parallel.DistributedDataParallel`. In such case, each
    process can pass a DistributedSamplerWrapper instance as a DataLoader
    sampler, and load a subset of subsampled data of the original dataset
    that is exclusive to it.
    .. note::
        Sampler can change size during training.
    """

    def __init__(
        self,
        sampler,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
    ):
        """
        Args:
            sampler: Sampler used for subsampling
            num_replicas (int, optional): Number of processes participating in
                distributed training
            rank (int, optional): Rank of the current process
                within ``num_replicas``
            shuffle (bool, optional): If true (default),
                sampler will shuffle the indices
        """
        super(DistributedSamplerWrapper, self).__init__(
            DatasetFromSampler(sampler),
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
        )
        self.sampler = sampler

    def __iter__(self) -> Iterator[int]:
        """Iterate over sampler.
        Returns:
            python iterator
        """
#         self.sampler.reset()
        self.dataset = DatasetFromSampler(self.sampler)
        if self.drop_last and len(self.dataset) % self.num_replicas != 0:  # type: ignore[arg-type]
            # Split to nearest available length that is evenly divisible.
            # This is to ensure each rank receives the same amount of data when
            # using this Sampler.
            self.num_samples = math.ceil(
                (len(self.dataset) - self.num_replicas) / self.num_replicas  # type: ignore[arg-type]
            )
        else:
            self.num_samples = math.ceil(len(self.dataset) / self.num_replicas)  # type: ignore[arg-type]
        self.total_size = self.num_samples * self.num_replicas
        indexes_of_indexes = super().__iter__()
        subsampler_indexes = self.dataset
        return iter(itemgetter(*indexes_of_indexes)(subsampler_indexes))


@torch.no_grad()
def concat_all_gather(tensor, dim=0):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
    output = torch.cat(tensors_gather, dim=dim)
    return output

def is_master():
    if not torch.distributed.is_available():
        return True

    if not torch.distributed.is_initialized():
        return True

    if torch.distributed.get_rank() == 0:
        return True

    return False

def split_index(t):
    low_mask = 0b111111111111111
    low = torch.tensor([x&low_mask for x in t])
    high = torch.tensor([(x>>15)&low_mask for x in t])
    return low,high

def recombine_index(low,high):
    original_tensor = torch.tensor([(high[i]<<15)+low[i] for i in range(len(low))])
    return original_tensor