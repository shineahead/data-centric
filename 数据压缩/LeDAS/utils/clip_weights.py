"""CLIP base-weight loading with a verified OpenAI fallback for ViT-B/32.

Official source/complete SHA256:
https://github.com/openai/CLIP/blob/main/clip/clip.py
The original download is TorchScript. Convert it to an ordinary state_dict
before passing it to recent OpenCLIP versions that use weights_only=True.
"""

import hashlib
import logging
import os
from pathlib import Path
import tempfile
import zipfile

import torch


logger = logging.getLogger(__name__)
OPENAI_B32_SHA256 = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
OPENAI_B32_URL = f'https://openaipublic.azureedge.net/clip/models/{OPENAI_B32_SHA256}/ViT-B-32.pt'
OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


def weights_cache_dir(directory=None):
    if directory:
        return Path(os.path.expandvars(str(directory))).expanduser()
    return Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'clip_delta'


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def download_openai_b32(directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'ViT-B-32.pt'
    if target.is_file() and file_sha256(target) == OPENAI_B32_SHA256:
        return target
    logger.info('Downloading official OpenAI ViT-B/32 weights to %s', target)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.download', delete=False) as handle:
            temporary = Path(handle.name)
        torch.hub.download_url_to_file(OPENAI_B32_URL, str(temporary),
                                       hash_prefix=OPENAI_B32_SHA256, progress=True)
        if file_sha256(temporary) != OPENAI_B32_SHA256:
            raise RuntimeError('Official OpenAI CLIP checkpoint SHA256 mismatch')
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return target


def is_torchscript(path):
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any('/code/' in name for name in archive.namelist())


def convert_openai_checkpoint(path, model_name, directory):
    directory.mkdir(parents=True, exist_ok=True)
    digest = file_sha256(path)
    safe_name = model_name.replace('/', '-').replace(':', '-')
    target = directory / f'{safe_name}-openai-{digest[:12]}.pth'
    if target.is_file():
        return target
    logger.info('Converting official CLIP TorchScript checkpoint to state_dict: %s', target)
    module = torch.jit.load(str(path), map_location='cpu').eval()
    state = dict(module.state_dict())
    for key in ('input_resolution', 'context_length', 'vocab_size'):
        state.pop(key, None)
    if not {'token_embedding.weight', 'visual.conv1.weight', 'text_projection'}.issubset(state):
        raise ValueError(f'{path}: expected a full OpenAI CLIP model, not an adapter')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.pth', delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(state, handle)
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return target


def create_clip_model(package, model_name, pretrained, download_dir=None, force_quick_gelu=False):
    """Load an explicit local file, or retry a failed OpenAI download directly.

    Only download failures for ViT-B-32/openai trigger the official fallback.
    Architecture, checkpoint, and memory errors are propagated without retries.
    """
    pretrained = os.path.expandvars(str(pretrained).strip())
    if not pretrained:
        raise ValueError('clip_pretrained must name pretrained weights, not an empty/random model')
    directory = weights_cache_dir(download_dir)
    local = Path(pretrained).expanduser()
    path_like = ('/' in pretrained or '\\' in pretrained
                 or local.suffix.lower() in ('.pt', '.pth', '.bin', '.safetensors'))

    def load_local(path, openai_profile=False):
        if not path.is_file():
            raise FileNotFoundError(f'CLIP base checkpoint does not exist: {path}')
        if is_torchscript(path):
            path = convert_openai_checkpoint(path, model_name, directory)
            openai_profile = True
        if path.name.startswith(model_name + '-openai-'):
            openai_profile = True
        options = {'pretrained': str(path.resolve())}
        if openai_profile or force_quick_gelu:
            options['force_quick_gelu'] = True
        if openai_profile:
            options.update(image_mean=OPENAI_MEAN, image_std=OPENAI_STD)
        logger.info('Loading CLIP base weights from local checkpoint %s', path)
        return package.create_model_and_transforms(model_name, **options)

    if local.is_file() or path_like:
        return load_local(local)
    official = model_name == 'ViT-B-32' and pretrained.lower() == 'openai'
    converted = directory / f'ViT-B-32-openai-{OPENAI_B32_SHA256[:12]}.pth'
    if official and converted.is_file():
        return load_local(converted, openai_profile=True)
    raw = directory / 'ViT-B-32.pt'
    if official and raw.is_file() and file_sha256(raw) == OPENAI_B32_SHA256:
        return load_local(raw, openai_profile=True)
    try:
        options = {'pretrained': pretrained}
        if force_quick_gelu:
            options['force_quick_gelu'] = True
        return package.create_model_and_transforms(model_name, **options)
    except RuntimeError as error:
        if not official or 'download' not in str(error).lower():
            raise
        logger.warning('OpenCLIP/Hugging Face download failed; trying verified OpenAI source: %s', error)
        try:
            path = download_openai_b32(directory)
            return load_local(path, openai_profile=True)
        except Exception as fallback_error:
            raise RuntimeError(
                'CLIP base weights could not be loaded from Hugging Face or the official OpenAI source. '
                'Download ViT-B-32.pt on a machine with access, copy it to the server, and run '
                'CLIP_PRETRAINED=/absolute/path/ViT-B-32.pt bash scripts/tiny_clip_delta_robustness.sh. '
                'This must be the full base model, not an adapter. '
                f'Official source error: {fallback_error}'
            ) from fallback_error
