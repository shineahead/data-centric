import torch.backends.cudnn as cudnn
import logging
import torch
import numpy as np
import random
import argparse
import os
import sys
import yaml

from datetime import datetime

# Keep --flag/--no-flag available when the standard-library action is missing.
BooleanOptionalAction = getattr(argparse, 'BooleanOptionalAction', None)
if BooleanOptionalAction is None:
    class BooleanOptionalAction(argparse.Action):
        def __init__(self, option_strings, dest, default=None, **kwargs):
            options = []
            for option in option_strings:
                options.append(option)
                if option.startswith('--'):
                    options.append('--no-' + option[2:])
            super().__init__(
                option_strings=options, dest=dest, nargs=0,
                default=default, **kwargs
            )

        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, not option_string.startswith('--no-'))

        def format_usage(self):
            return ' | '.join(self.option_strings)

DEFAULT_CONFIG = {
    "lr": 0.1,
    "resume": False,
    "batch_size": 128,
    "test_batch_size": 32,
    "num_epoch": 200,
    "model": "r18",
    "dataset": "cifar100",
    # "dataset_path": "/mnt/data2/NJUAI/ganhai/datasets",
    "dataset_path": "/nas/ganhai/datasets",
    "noise_mode": "clean",
    "noise_ratio": 0.2,
    "seed_dataset": 42,
    "num_workers": 16,
    "clip_prefilter": False,
    "clip_keep_ratio": 0.8,
    "clip_prepare_only": False,
    "clip_model": "ViT-B-32",
    "clip_pretrained": "openai",
    "clip_force_quick_gelu": False,
    "clip_features_adapted": True,
    "clip_batch_size": 256,
    "gpus": "0",
    "log_interval": 100,
    "seed": 42,
    "save_model": False,
    "log_dir": "logs",
    "optimizer": "lars",
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "scheduler": "onecycle",
    "warmup_epoch": 10,
    "warmup_multiplier": 10,
    "max_lr": 5.2,
    "div_factor": 25,
    "final_div": 10000,
    "pct_start": 0.3,
    "ratio": 0.5,
    "delta": 0.875,
    "prune_method": "random",
    "use_hardness": True,
    "use_progress": True,
    "use_forgetting": True,
    "bandit_enabled": True,
    "use_staleness": True,
    "bandit_lr": 1e-3,
    "bandit_hidden_dim": 32,
    "bandit_baseline_momentum": 0.9,
    "bandit_entropy_coef": 1e-3,
    "label_smoothing": 0.1,
    "dist": False,
    "local_rank": 0,
    "world_size": 1,
    "port": None,
}

# set the random seed
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# set the logger
def set_logger(args):
    logger = logging.getLogger() # root logger
    logger.setLevel(logging.INFO)
    plain_formatter = logging.Formatter(
        '[%(asctime)s] %(levelname)s %(message)s', datefmt='%m/%d %H:%M:%S'
    )

    # get the console processor
    s_handler = logging.StreamHandler(stream=sys.stdout)
    s_handler.setFormatter(plain_formatter)
    s_handler.setLevel(logging.INFO)
    logger.addHandler(s_handler)

    # get the file processor
    log_dir = args.log_dir
    formatted = f"{args.ratio}-{args.seed}-{args.model}.log"
    log_prefix = getattr(args, 'log_prefix', None)
    if log_prefix:
        formatted = f"{log_prefix}-{formatted}"

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    f_handler = logging.FileHandler(os.path.join(log_dir, formatted))
    f_handler.setFormatter(plain_formatter)
    f_handler.setLevel(logging.INFO)
    logger.addHandler(f_handler)

    # catch errors
    def handle_exception(exc_type, exc_value, exc_traceback):
        """全局异常处理器"""
        logger.error("未捕获的异常:", exc_info=(exc_type, exc_value, exc_traceback))

    # 设置全局异常处理器
    sys.excepthook = handle_exception


def flatten_config(config):
    flat_config = {}
    for key, value in config.items():
        if isinstance(value, dict):
            flat_config.update(flatten_config(value))
        else:
            flat_config[key] = value
    return flat_config


def resolve_config_path(config_name):
    if config_name is None:
        return None

    if os.path.isfile(config_name):
        return config_name

    config_path = os.path.join("config", config_name)
    if os.path.isfile(config_path):
        return config_path

    raise FileNotFoundError(f"Config file not found: {config_name}")


# get the config file
def load_yaml(config_name):
    path = resolve_config_path(config_name)
    if path is None:
        return {}

    with open(path, 'r') as f:
        config = yaml.safe_load(f) or {}

    return flatten_config(config)

def build_parser():
    parser = argparse.ArgumentParser(
        description='PyTorch CIFAR Training with InfoBatch',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Training
    parser.add_argument('--lr', type=float, help='learning rate')
    parser.add_argument('--resume', '-r', action=BooleanOptionalAction, help='resume from checkpoint')
    parser.add_argument('--batch_size', type=int, metavar='N', help='input batch size for training')
    parser.add_argument('--test_batch_size', type=int, metavar='N', help='input batch size for testing')
    parser.add_argument('--num_epoch', type=int, help='number of epochs to train')
    parser.add_argument('--model', type=str, help='model type (r18, r50, r101)')
    parser.add_argument('--dataset', type=str, choices=[
        'cifar10', 'cifar100', "tinyimagenet"
    ])
    parser.add_argument('--dataset_path', type=str, help='path to dataset')
    parser.add_argument('--noise_mode', choices=['clean', 'noisy', 'corrupted'],
                        help='TinyImageNet training perturbation; validation stays clean')
    parser.add_argument('--noise_ratio', type=float,
                        help='fraction of training samples selected for perturbation')
    parser.add_argument('--seed_dataset', type=int,
                        help='independent seed for fixed perturbation indices and noisy labels')
    parser.add_argument('--num_workers', type=int, help='DataLoader workers; use 0 for single-process loading')
    parser.add_argument('--clip_prefilter', action=BooleanOptionalAction,
                        help='permanently CLIP-filter training samples before delta-loss selection')
    parser.add_argument('--clip_keep_ratio', type=float, help='fraction retained by initial CLIP filter (default 0.8)')
    parser.add_argument('--clip_prepare_only', action=BooleanOptionalAction,
                        help='build/reuse CLIP score cache and save selected indices, then exit before training')
    parser.add_argument('--clip_model', type=str, help='OpenCLIP architecture')
    parser.add_argument('--clip_pretrained', type=str, help='OpenCLIP pretrained tag or local base checkpoint')
    parser.add_argument('--clip_download_dir', type=str, help='cache for verified official CLIP weights (default: ~/.cache/clip_delta)')
    parser.add_argument('--clip_force_quick_gelu', action=BooleanOptionalAction,
                        help='force QuickGELU for a local OpenAI-compatible state_dict (automatic for official TorchScript)')
    parser.add_argument('--clip_text_adapter', type=str, help='reference text Linear adapter checkpoint')
    parser.add_argument('--clip_image_adapter', type=str, help='reference image Linear adapter checkpoint')
    parser.add_argument('--clip_image_features', type=str, help='optional image feature cache in ImageFolder order')
    parser.add_argument('--clip_text_features', type=str, help='optional already-adapted text feature cache in training class order')
    parser.add_argument('--clip_features_adapted', action=BooleanOptionalAction,
                        help='cached image features have already passed through the adapter')
    parser.add_argument('--clip_class_names', type=str, help='optional class-ID-to-description JSON; otherwise use words.txt')
    parser.add_argument('--clip_score_cache', type=str, help='shared validated CLIP similarity cache (.npz)')
    parser.add_argument('--clip_batch_size', type=int, help='batch size for CLIP inference')
    parser.add_argument('--gpus', type=str, help='GPU ids to use')
    parser.add_argument('--log_interval', type=int, help='how many batches to wait before logging')
    parser.add_argument('--seed', type=int, help='random seed')
    parser.add_argument('--save_model', action=BooleanOptionalAction, help='save the best model')
    parser.add_argument('--log_dir', type=str, help='directory for log files')
    parser.add_argument('--results_output', type=str, help='save experiment configuration and metrics as JSON')
    parser.add_argument('--loss_output', type=str,
                        help='save ratio=1 per-sample training losses as a .npy array (samples, epochs)')
    parser.add_argument('--signal_weights_output', type=str,
                        help='record sampled and expected delta-loss weights per epoch to .csv, '
                             '.npy (sampled) and _expected.npy; both arrays have shape '
                             '(epochs, 3), ordered progress/hardness/forgetting')
    parser.add_argument('--log_prefix', type=str, help='optional prefix for log file names')
    parser.add_argument('--run_time', type=str, help='shared run timestamp for log directory')

    # Optimizer
    parser.add_argument('--optimizer', type=str, help='optimizer (sgd, lars, adam)')
    parser.add_argument('--momentum', type=float, metavar='M', help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, metavar='W', help='SGD weight decay')

    # Scheduler
    parser.add_argument('--scheduler', type=str, help='lr scheduler (cosine, step, onecycle)')
    parser.add_argument('--warmup_epoch', type=int, help='warmup epochs')
    parser.add_argument('--warmup_multiplier', type=int, help='warmup multiplier')

    # OneCycle parameters
    parser.add_argument('--max_lr', type=float, help='max learning rate for onecycle')
    parser.add_argument('--div_factor', type=float, help='initial_lr = max_lr/div_factor')
    parser.add_argument('--final_div', type=float, help='final_lr = initial_lr/final_div_factor')
    parser.add_argument('--pct_start', type=float, help='percentage of cycle spent increasing lr')

    # InfoBatch
    parser.add_argument('--ratio', type=float, help='InfoBatch sampling ratio')
    parser.add_argument('--delta', type=float,
                        help='InfoBatch annealing parameter (start pruning after delta * num_epoch)')
    parser.add_argument('--prune_method', type=str,
                        choices=['infobatch', 'random', 'delta_loss'],
                        help='pruning strategy for InfoBatch sampler')
    parser.add_argument('--use_hardness', action=BooleanOptionalAction,
                        help='include hardness in delta-loss pruning')
    parser.add_argument('--use_progress', action=BooleanOptionalAction,
                        help='include progress in delta-loss pruning')
    parser.add_argument('--use_forgetting', action=BooleanOptionalAction,
                        help='include forgetting in delta-loss pruning')
    parser.add_argument('--bandit_enabled', action=BooleanOptionalAction,
                        help='use the contextual bandit for delta-loss coefficients; '
                             'otherwise use fixed equal weights across enabled signals')
    parser.add_argument('--use_staleness', action=BooleanOptionalAction,
                        help='apply staleness compensation to delta-loss scores')
    parser.add_argument('--bandit_lr', type=float,
                        help='learning rate for the contextual bandit policy')
    parser.add_argument('--bandit_hidden_dim', type=int,
                        help='hidden size of the contextual bandit policy')
    parser.add_argument('--bandit_baseline_momentum', type=float,
                        help='moving-average momentum for the policy-gradient baseline')
    parser.add_argument('--bandit_entropy_coef', type=float,
                        help='entropy regularization for bandit exploration')

    # Legacy/AdaAugment compatibility options
    parser.add_argument('--label_smoothing', type=float)

    # Distributed data parallel
    parser.add_argument('--dist', action=BooleanOptionalAction,
                        help='use distributed data parallel')
    parser.add_argument('--local_rank', type=int)
    parser.add_argument('--world_size', '-ws', type=int)
    parser.add_argument('--port', type=str)

    return parser


# get the args
def get_args():
    config = DEFAULT_CONFIG.copy()

    parser = build_parser()
    parser.set_defaults(**config)

    args = parser.parse_args()
    if args.noise_mode != 'clean' and args.dataset != 'tinyimagenet':
        parser.error('--noise_mode noisy/corrupted requires --dataset tinyimagenet')
    if not 0 <= args.noise_ratio <= 1:
        parser.error('--noise_ratio must be in [0, 1]')
    if not 0 <= args.seed_dataset < 2 ** 32:
        parser.error('--seed_dataset must be in [0, 2**32)')
    if args.num_workers < 0:
        parser.error('--num_workers must be nonnegative')
    if args.clip_prefilter and args.dataset != 'tinyimagenet':
        parser.error('--clip_prefilter currently supports tinyimagenet only')
    if not 0 < args.clip_keep_ratio <= 1:
        parser.error('--clip_keep_ratio must be in (0, 1]')
    if args.clip_batch_size <= 0:
        parser.error('--clip_batch_size must be positive')
    if args.clip_prepare_only and not args.clip_prefilter:
        parser.error('--clip_prepare_only requires --clip_prefilter')
    return args
