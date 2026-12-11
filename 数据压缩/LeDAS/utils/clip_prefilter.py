"""One-time CLIP image/observed-label filtering before dynamic delta-loss selection.

Uses cosine similarity for MATCHED pairs, rather than ref's B-by-B distance
matrix. Image/text adapters are independent frozen modules. Cached image
features default to already adapted, as in ref; cached text features must be
adapted and ordered by the dataset's classes. Plain feature tensors assume
ImageFolder sample order. Dict caches may additionally provide classes and
relative_paths, which are checked. Online corruption uses one deterministic
perturbed view per affected sample; ordinary training stays stochastic.
"""

import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from .robustness import CORRUPTIONS, corrupt_image
from .clip_weights import create_clip_model


logger = logging.getLogger(__name__)


def load_torch(path):
    options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        options['weights_only'] = True
    return torch.load(path, **options)


def load_adapter(path, device):
    if not path:
        return nn.Identity().to(device)
    state = load_torch(path)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    if not isinstance(state, dict):
        raise ValueError(f'{path}: expected a Linear adapter state_dict')
    state = {key[7:] if key.startswith('module.') else key: value for key, value in state.items()}
    if 'weight' not in state or state['weight'].ndim != 2:
        raise ValueError(f'{path}: expected a Linear adapter state_dict')
    outputs, inputs = state['weight'].shape
    adapter = nn.Linear(inputs, outputs, bias='bias' in state)
    adapter.load_state_dict(state)
    adapter.requires_grad_(False)
    return adapter.to(device).eval()


def source_folder(dataset):
    return dataset.dataset if hasattr(dataset, 'noise_mode') else dataset


def relative_paths(dataset):
    root = source_folder(dataset).root
    return [os.path.relpath(path, root).replace('\\', '/') for path, _ in dataset.samples]


def load_features(path, expected_rows, classes, paths=None, corruption_config=None):
    suffix = Path(path).suffix.lower()
    if suffix in ('.npy', '.npz'):
        payload = np.load(path, allow_pickle=False)
        if suffix == '.npz':
            with payload as record:
                payload = {key: record[key] for key in record.files}
    else:
        payload = load_torch(path)
    if isinstance(payload, dict):
        if 'classes' in payload and list(payload['classes']) != list(classes):
            raise ValueError(f'{path}: cached feature class order differs from training')
        if paths is not None and 'relative_paths' in payload:
            actual = [str(value).replace('\\', '/') for value in payload['relative_paths']]
            if actual != paths:
                raise ValueError(f'{path}: cached feature sample order differs from training')
        if corruption_config:
            for key, expected in corruption_config.items():
                if key in payload and payload[key] != expected:
                    raise ValueError(f'{path}: cached corruption setting {key} differs from training')
            if not all(key in payload for key in corruption_config):
                logger.warning('Corrupted-image cache %s lacks corruption metadata; '
                               'it must represent the configured corrupted training images', path)
        if 'features' not in payload:
            raise ValueError(f'{path}: feature dict must contain features')
        payload = payload['features']
    elif paths is not None:
        logger.warning('Image feature cache %s has no order metadata; assuming ImageFolder sample order', path)
        if corruption_config:
            logger.warning('Image feature cache %s must contain features of the corrupted views, not clean images', path)
    if isinstance(payload, (list, tuple)) and payload and torch.is_tensor(payload[0]):
        payload = torch.cat([value.reshape(-1, value.shape[-1]) for value in payload], dim=0)
    features = torch.as_tensor(payload).detach().cpu().float()
    if features.ndim >= 1 and features.numel() == expected_rows * features.shape[-1]:
        features = features.reshape(expected_rows, features.shape[-1])
    if features.ndim != 2 or features.shape[0] != expected_rows:
        raise ValueError(f'{path}: expected {expected_rows} feature rows, got {tuple(features.shape)}')
    if not torch.isfinite(features).all() or torch.any(features.norm(dim=1) == 0):
        raise ValueError(f'{path}: features must be finite, nonzero vectors')
    return features


def class_descriptions(dataset, path=None):
    if path:
        with open(path) as handle:
            mapping = json.load(handle)
    else:
        words = Path(source_folder(dataset).root).parent / 'words.txt'
        if not words.is_file():
            raise FileNotFoundError(f'{words}: provide TinyImageNet words.txt or --clip_class_names JSON')
        mapping = {}
        for line in words.read_text().splitlines():
            if line.strip():
                key, value = line.split('\t', 1)
                mapping[key] = value.split(',')[0]
    missing = [name for name in dataset.classes if name not in mapping]
    if missing:
        raise ValueError(f'Missing CLIP descriptions for class IDs: {missing[:5]}')
    return [mapping[name] for name in dataset.classes]


class ClipViews(Dataset):
    def __init__(self, dataset, preprocess, seed):
        self.dataset, self.preprocess, self.seed = dataset, preprocess, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        native = source_folder(self.dataset)
        image = native.loader(self.dataset.samples[index][0])
        if (getattr(self.dataset, 'noise_mode', 'clean') == 'corrupted'
                and self.dataset.affected_mask[index]):
            rng = np.random.RandomState((self.seed + index * 104729) % (2 ** 32))
            image = corrupt_image(image, CORRUPTIONS[rng.randint(len(CORRUPTIONS))], rng)
        return self.preprocess(image), index


def paired_similarity(image_features, text_features):
    if image_features.shape != text_features.shape:
        raise ValueError('Matched CLIP image/text features must have the same shape')
    if (not torch.isfinite(image_features).all() or not torch.isfinite(text_features).all()
            or torch.any(image_features.norm(dim=-1) == 0) or torch.any(text_features.norm(dim=-1) == 0)):
        raise ValueError('CLIP adapter outputs must be finite, nonzero vectors')
    return (F.normalize(image_features, dim=-1) * F.normalize(text_features, dim=-1)).sum(dim=-1)


@torch.no_grad()
def compute_clip_scores(dataset, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    corruption_config = ({'noise_mode': 'corrupted', 'noise_ratio': args.noise_ratio,
                          'seed_dataset': args.seed_dataset}
                         if getattr(dataset, 'noise_mode', 'clean') == 'corrupted' else None)
    images = (load_features(args.clip_image_features, len(dataset), dataset.classes,
                           relative_paths(dataset), corruption_config)
              if args.clip_image_features else None)
    texts = (load_features(args.clip_text_features, len(dataset.classes), dataset.classes)
             if args.clip_text_features else None)
    model, preprocess = None, None
    if images is None or texts is None:
        try:
            import open_clip
        except ImportError as error:
            raise ImportError('Install requirements-clip.txt for online CLIP encoding, '
                              'or provide both --clip_image_features and --clip_text_features') from error
        model, _, preprocess = create_clip_model(
            open_clip, args.clip_model, args.clip_pretrained,
            getattr(args, 'clip_download_dir', None), getattr(args, 'clip_force_quick_gelu', False),
        )
        model = model.to(device).eval()
        model.requires_grad_(False)
    if texts is None:
        names = class_descriptions(dataset, args.clip_class_names)
        tokenizer = open_clip.get_tokenizer(args.clip_model)
        text_adapter = load_adapter(args.clip_text_adapter, device)
        parts = []
        for offset in range(0, len(names), args.clip_batch_size):
            tokens = tokenizer([f'A photo of a {name}' for name in names[offset:offset + args.clip_batch_size]]).to(device)
            parts.append(text_adapter(model.encode_text(tokens).float()).cpu())
        texts = torch.cat(parts)
    texts = texts.to(device)
    image_adapter = (load_adapter(args.clip_image_adapter, device)
                     if images is None or not args.clip_features_adapted else nn.Identity().to(device))
    labels = torch.as_tensor(np.asarray(dataset.targets), dtype=torch.long)
    scores = np.empty(len(dataset), dtype=np.float32)
    if images is not None:
        batches = ((images[start:start + args.clip_batch_size], torch.arange(start, min(start + args.clip_batch_size, len(dataset))))
                   for start in range(0, len(dataset), args.clip_batch_size))
    else:
        generator = torch.Generator().manual_seed(args.seed_dataset)
        batches = DataLoader(ClipViews(dataset, preprocess, args.seed_dataset), batch_size=args.clip_batch_size,
                             shuffle=False, num_workers=args.num_workers, generator=generator,
                             pin_memory=device.type == 'cuda')
    for batch, indices in batches:
        features = batch.to(device)
        if images is None:
            features = model.encode_image(features).float()
        features = image_adapter(features)
        paired_text = texts[labels[indices].to(device)]
        scores[indices.numpy()] = paired_similarity(features, paired_text).cpu().numpy()
    return scores


def score_fingerprint(dataset, args):
    def file_info(path):
        if not path:
            return None
        path = Path(path)
        stat = path.stat()
        return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]

    words = Path(source_folder(dataset).root).parent / 'words.txt'
    return json.dumps({
        'version': 1, 'root': str(Path(source_folder(dataset).root).resolve()),
        'classes': dataset.classes, 'count': len(dataset),
        'paths_hash': hashlib.sha256('\n'.join(relative_paths(dataset)).encode()).hexdigest(),
        'targets_hash': hashlib.sha256(np.asarray(dataset.targets, dtype=np.int64).tobytes()).hexdigest(),
        'affected_hash': hashlib.sha256(np.asarray(getattr(dataset, 'affected_mask', []), dtype=bool).tobytes()).hexdigest(),
        'noise_mode': getattr(dataset, 'noise_mode', 'clean'), 'noise_ratio': args.noise_ratio,
        'seed_dataset': args.seed_dataset, 'model': args.clip_model, 'pretrained': args.clip_pretrained,
        'text_adapter': file_info(args.clip_text_adapter), 'image_adapter': file_info(args.clip_image_adapter),
        'image_features': file_info(args.clip_image_features), 'text_features': file_info(args.clip_text_features),
        'features_adapted': args.clip_features_adapted,
        'force_quick_gelu': getattr(args, 'clip_force_quick_gelu', False),
        'class_names': file_info(args.clip_class_names) if args.clip_class_names else (file_info(words) if words.is_file() else None),
        'checkpoint': file_info(args.clip_pretrained) if Path(args.clip_pretrained).is_file() else None,
    }, sort_keys=True)


class ClipFilteredDataset(Dataset):
    """Permanent subset with local masks and an explicit original-index mapping."""

    def __init__(self, dataset, selected, scores, cache, keep_ratio, seed=42):
        self.dataset = dataset
        self.original_indices = np.sort(selected)
        self.source_size = len(dataset)
        self.classes, self.class_to_idx = dataset.classes, dataset.class_to_idx
        self.samples = [dataset.samples[index] for index in self.original_indices]
        self.targets = np.asarray(dataset.targets)[self.original_indices]
        self.clean_targets = np.asarray(getattr(dataset, 'clean_targets', dataset.targets))[self.original_indices]
        self.noise_mode = getattr(dataset, 'noise_mode', 'clean')
        self.noise_ratio = getattr(dataset, 'noise_ratio', 0.0)
        self.seed_dataset = getattr(dataset, 'seed_dataset', seed)
        self.affected_mask = np.asarray(getattr(dataset, 'affected_mask', np.zeros(len(dataset), dtype=bool)))[self.original_indices]
        self.changed_mask = np.asarray(getattr(dataset, 'changed_mask', np.zeros(len(dataset), dtype=bool)))[self.original_indices]
        self.affected_indices, self.changed_indices = np.flatnonzero(self.affected_mask), np.flatnonzero(self.changed_mask)
        self.scores = scores
        self.clip_summary = {
            'source_samples': self.source_size, 'retained_samples': len(self.original_indices),
            'requested_keep_ratio': keep_ratio, 'actual_keep_ratio': len(self.original_indices) / self.source_size,
            'score_cache': str(cache), 'minimum_retained_similarity': float(scores[self.original_indices].min()),
            'source_affected_samples': int(np.asarray(getattr(dataset, 'affected_mask', [])).sum()),
            'source_changed_labels': int(np.asarray(getattr(dataset, 'changed_mask', [])).sum()),
            'retained_affected_samples': len(self.affected_indices), 'retained_changed_labels': len(self.changed_indices),
        }

    def __len__(self):
        return len(self.original_indices)

    def __getitem__(self, index):
        return self.dataset[int(self.original_indices[index])]

    def save_manifest(self, path):
        np.savez_compressed(path, mode=self.noise_mode, noise_ratio=self.noise_ratio,
                            seed_dataset=self.seed_dataset, classes=np.asarray(self.classes),
                            original_indices=self.original_indices, affected_indices=self.affected_indices,
                            changed_indices=self.changed_indices, clean_targets=self.clean_targets, targets=self.targets,
                            relative_paths=np.asarray(relative_paths(self.dataset))[self.original_indices],
                            source_affected_indices=np.flatnonzero(getattr(self.dataset, 'affected_mask', [])),
                            source_changed_indices=np.flatnonzero(getattr(self.dataset, 'changed_mask', [])))

    def save_clip_manifest(self, path):
        np.savez_compressed(path, original_indices=self.original_indices, similarities=self.scores,
                            source_targets=np.asarray(self.dataset.targets),
                            source_clean_targets=np.asarray(getattr(self.dataset, 'clean_targets', self.dataset.targets)),
                            summary=json.dumps(self.clip_summary, sort_keys=True))


def apply_clip_prefilter(dataset, args):
    if not len(dataset):
        raise ValueError('Cannot CLIP-filter an empty dataset')
    fingerprint = score_fingerprint(dataset, args)
    cache = Path(args.clip_score_cache or os.path.join(args.log_dir, 'clip_scores.npz'))
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as record:
            if record['fingerprint'].item() != fingerprint:
                raise ValueError(f'{cache}: CLIP cache configuration/data order mismatch; use a new cache path')
            scores = record['scores'].copy()
        logger.info('Loaded CLIP scores from %s', cache)
    else:
        # Constructing CLIP/adapters must not change classifier initialization.
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            with torch.random.fork_rng(devices=devices):
                scores = compute_clip_scores(dataset, args)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=cache.parent, suffix='.npz', delete=False) as handle:
                temporary = handle.name
                np.savez_compressed(handle, scores=scores, fingerprint=fingerprint)
            os.replace(temporary, cache)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
    if scores.shape != (len(dataset),) or not np.isfinite(scores).all():
        raise ValueError(f'{cache}: expected one finite CLIP similarity per training sample')
    keep = max(1, int(len(dataset) * args.clip_keep_ratio))
    # Stable ties and sorted retained indices make mapping reproducible.
    selected = np.argsort(-scores, kind='stable')[:keep]
    result = ClipFilteredDataset(dataset, selected, scores, cache, args.clip_keep_ratio, args.seed_dataset)
    logger.info('CLIP prefilter: kept %d/%d samples (%.2f%%); changed labels %d -> %d',
                len(result), len(dataset), 100 * len(result) / len(dataset),
                result.clip_summary['source_changed_labels'], len(result.changed_indices))
    return result
