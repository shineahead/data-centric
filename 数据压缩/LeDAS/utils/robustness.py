"""TinyImageNet training perturbations adapted from ref/get_noisy_dataset.py.

Affected indices are fixed by seed_dataset, independently of model RNG/ratio.
Symmetric label replacement follows the reference and may draw the original
class; changed_indices records actual label changes separately. Corrupted
samples keep their labels and receive one of five random image corruptions
on each access, before the usual training augmentation. Source files are not
modified. NumPy's worker RNG is seeded by the PyTorch DataLoader.
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder


CORRUPTIONS = ("gaussian_noise", "occlusion", "low_resolution", "fog", "motion_blur")


def corrupt_image(image, kind, rng=None):
    """Apply a reference-style corruption using Pillow and floating-point math."""
    rng = np.random if rng is None else rng
    image = image.convert("RGB")
    pixels = np.array(image, dtype=np.float32)
    if kind == "gaussian_noise":
        # Reference std=0.1 on the [0,1] intensity scale. Keep signed noise
        # until clipping; casting noise to uint8 first would erase/wrap it.
        pixels += rng.normal(0, 0.1 * 255, pixels.shape)
    elif kind == "occlusion":
        width, height = image.size
        x1, y1 = rng.randint(0, max(1, width // 2)), rng.randint(0, max(1, height // 2))
        x2, y2 = rng.randint(max(1, width // 2), width + 1), rng.randint(max(1, height // 2), height + 1)
        pixels[y1:y2, x1:x2] = 0
    elif kind == "low_resolution":
        resampling = getattr(Image, "Resampling", Image)
        return image.resize((16, 16), resampling.BILINEAR).resize(image.size, resampling.BILINEAR)
    elif kind == "fog":
        overlay = rng.uniform(0.5, 1.0, pixels.shape) * 255
        pixels = 0.5 * pixels + 0.5 * overlay
    elif kind == "motion_blur":
        kernel = [0] * 10 + [1] * 5 + [0] * 10
        return image.filter(ImageFilter.Kernel((5, 5), kernel, scale=5))
    else:
        raise ValueError(f"Unknown corruption: {kind}")
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


class PerturbedTinyImageNet(Dataset):
    """Wrap untransformed ImageFolder samples, returning (image, target)."""

    def __init__(self, dataset, mode, ratio=0.2, seed=42, transform=None):
        if mode not in ("noisy", "corrupted"):
            raise ValueError("mode must be noisy or corrupted")
        if not 0 <= ratio <= 1:
            raise ValueError("noise_ratio must be in [0, 1]")
        if getattr(dataset, "transform", None) is not None:
            raise ValueError("Perturbations require an ImageFolder without transforms")
        self.dataset = dataset
        self.noise_mode, self.noise_ratio, self.seed_dataset = mode, ratio, seed
        self.transform = transform
        self.classes, self.class_to_idx = dataset.classes, dataset.class_to_idx
        self.samples = dataset.samples
        self.clean_targets = np.asarray(dataset.targets, dtype=np.int64).copy()
        self.targets = self.clean_targets.copy()

        # A local generator avoids changing augmentation/model initialization RNG.
        rng = np.random.RandomState(seed)
        self.affected_indices = rng.permutation(len(dataset))[:int(len(dataset) * ratio)]
        self.affected_mask = np.zeros(len(dataset), dtype=bool)
        self.affected_mask[self.affected_indices] = True
        if mode == "noisy":
            self.targets[self.affected_indices] = rng.randint(0, len(self.classes), len(self.affected_indices))
        self.changed_mask = self.targets != self.clean_targets
        self.changed_indices = np.flatnonzero(self.changed_mask)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # The project's ImageFolder.__getitem__ assumes a non-None transform;
        # load directly so corruption always sees the original PIL image.
        image = self.dataset.loader(self.samples[index][0])
        if self.noise_mode == "corrupted" and self.affected_mask[index]:
            image = corrupt_image(image, CORRUPTIONS[np.random.randint(len(CORRUPTIONS))])
        if self.transform is not None:
            image = self.transform(image)
        # InfoBatch adds the sample index and rescaling weight itself.
        return image, int(self.targets[index])

    def save_manifest(self, path):
        np.savez_compressed(
            path, mode=self.noise_mode, noise_ratio=self.noise_ratio,
            seed_dataset=self.seed_dataset, classes=np.asarray(self.classes),
            affected_indices=self.affected_indices, changed_indices=self.changed_indices,
            clean_targets=self.clean_targets, targets=self.targets,
            relative_paths=np.asarray([os.path.relpath(path, self.dataset.root)
                                       for path, _ in self.samples]),
        )


class TinyValidation(Dataset):
    """Read the official flat val/images layout using training class indices."""

    def __init__(self, root, class_to_idx, transform=None):
        self.transform = transform
        self.class_to_idx = dict(class_to_idx)
        self.classes = sorted(class_to_idx, key=class_to_idx.get)
        self.samples = []
        root = Path(root)
        with (root / "val_annotations.txt").open() as handle:
            for line in handle:
                fields = line.split()
                if not fields:
                    continue
                filename, class_name = fields[:2]
                if class_name not in class_to_idx:
                    raise ValueError(f"Validation class {class_name} is missing from training")
                path = root / "images" / filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.samples.append((str(path), class_to_idx[class_name]))
        self.samples.sort()
        if not self.samples:
            raise ValueError(f"Empty validation annotations in {root}")
        self.targets = [target for _, target in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def load_tiny_validation(root, class_to_idx, transform):
    root = Path(root)
    if (root / "images").is_dir() and (root / "val_annotations.txt").is_file():
        return TinyValidation(root, class_to_idx, transform)
    dataset = ImageFolder(str(root), transform=transform)
    if dataset.class_to_idx != class_to_idx:
        raise ValueError("Validation and training class folders must have identical label mappings")
    return dataset
