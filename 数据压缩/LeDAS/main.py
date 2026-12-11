import os
import csv
import json
import time
import torch
import logging
import torch.nn as nn
import numpy as np

import torchvision
from torch.utils.data import DataLoader

from utils import utils, get_model, get_dataset, get_optimizer, get_transform

# Preliminary
args = utils.get_args()
if args.loss_output:
    if args.ratio != 1:
        raise ValueError('--loss_output requires --ratio 1 to record every sample each epoch')
    if args.num_epoch <= 0:
        raise ValueError('--loss_output requires a positive --num_epoch')
    if not args.loss_output.endswith('.npy'):
        raise ValueError('--loss_output must end in .npy')
if args.signal_weights_output:
    if args.prune_method != 'delta_loss':
        raise ValueError('--signal_weights_output requires --prune_method delta_loss')
    if args.num_epoch <= 0:
        raise ValueError('--signal_weights_output requires a positive --num_epoch')
    if not args.signal_weights_output.endswith('.csv'):
        raise ValueError('--signal_weights_output must end in .csv')
utils.set_logger(args)
utils.set_seed(args.seed)

logger = logging.getLogger(__name__)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
best_acc, best_epoch, start_epoch, train_times, test_times = 0, 0, 0, [], []

# Load dataset
train_transform, test_transform = get_transform(args.dataset)
trainset, testset, num_classes = get_dataset(args, train_transform, test_transform)
clip_summary = getattr(trainset.dataset, 'clip_summary', None)
if clip_summary is not None:
    clip_manifest_path = os.path.join(args.log_dir, 'clip_prefilter.npz')
    trainset.dataset.save_clip_manifest(clip_manifest_path)
    logger.info(f'CLIP prefilter selection: {clip_summary} | manifest={clip_manifest_path}')
perturbed_data = trainset.dataset if hasattr(trainset.dataset, 'affected_mask') else None
selection_history, evaluation_history = [], []
if perturbed_data is not None:
    manifest_path = os.path.join(args.log_dir, 'perturbation_manifest.npz')
    perturbed_data.save_manifest(manifest_path)
    logger.info(
        f'Training mode={args.noise_mode} | requested perturbation={args.noise_ratio:.2%} | '
        f'affected={len(perturbed_data.affected_indices)}/{len(trainset)} | '
        f'actual changed labels={len(perturbed_data.changed_indices)}/{len(trainset)} | '
        f'seed_dataset={args.seed_dataset} | clean validation samples={len(testset)} | '
        f'manifest={manifest_path}'
    )
if args.clip_prepare_only:
    logger.info('CLIP preprocessing complete; exiting before classifier training')
    raise SystemExit(0)
trainloader = DataLoader(trainset, batch_size=args.batch_size,
                         sampler=trainset.pruning_sampler(), num_workers=args.num_workers,
                         pin_memory=True)
testloader = DataLoader(testset, batch_size=args.test_batch_size,
                        shuffle=False, num_workers=args.num_workers, pin_memory=True)


# --- Model, Agent, Optimizer, Loss ---
logger.info('==> Building model')

model = get_model(args.model, num_classes).to(device)
optimizer = get_optimizer(args, model)

# Get the total optimizing steps
lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.max_lr, steps_per_epoch=len(trainloader),
                                                   epochs=args.num_epoch, div_factor=args.div_factor,
                                                   final_div_factor=args.final_div, pct_start=args.pct_start)
criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing, reduction='none')
test_criterion = nn.CrossEntropyLoss()

# Rows follow training-set indices; clip_prefilter.npz maps a filtered set to
# original sample indices. Columns are zero-based epochs.
# Record the unreduced training loss, including augmentation and label smoothing.
loss_history = (
    np.full((len(trainset), args.num_epoch), np.nan, dtype=np.float32)
    if args.loss_output else None
)

signal_weight_history = None
signal_expected_weight_history = None
if args.signal_weights_output:
    signal_weight_history = np.full((args.num_epoch, 3), np.nan, dtype=np.float32)
    signal_expected_weight_history = np.full((args.num_epoch, 3), np.nan, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.signal_weights_output)), exist_ok=True)
    with open(args.signal_weights_output, 'w', newline='') as weight_file:
        csv.writer(weight_file).writerow([
            'epoch', 'progress', 'hardness', 'forgetting', 'selection_phase', 'weights_used',
            'expected_progress', 'expected_hardness', 'expected_forgetting',
        ])

# --- Training and Testing Functions ---
def train(epoch):
    model.train()
    logger.info(f'Epoch: {epoch}')

    total_loss, total_correct, total_samples = 0, 0, 0
    selected_affected, selected_changed = 0, 0
    start_time = time.time()

    for i, (idx, inputs, labels, rescale_weight) in enumerate(trainloader):
        inputs, labels, rescale_weight = inputs.to(device), labels.to(device), rescale_weight.to(device)

        # --- Forward passes ---
        outputs = model(inputs)
        batch_size = idx.shape[0]

        loss = criterion(outputs, labels) # [batch_size]
        sample_indices = idx.cpu().numpy()
        if perturbed_data is not None:
            selected_affected += int(perturbed_data.affected_mask[sample_indices].sum())
            selected_changed += int(perturbed_data.changed_mask[sample_indices].sum())
        sample_losses = loss.detach().cpu().numpy()
        trainset.__setscore__(sample_indices, sample_losses)
        if loss_history is not None:
            loss_history[sample_indices, epoch] = sample_losses

        optimizer.zero_grad()
        loss_to_backward = (loss * rescale_weight).mean()
        loss_to_backward.backward()
        optimizer.step()
        lr_scheduler.step()

        # --- Logging ---
        total_loss += loss_to_backward.item()
        _, predicted = outputs.max(1)
        total_correct += predicted.eq(labels).sum().item()
        total_samples += labels.size(0)

        if (i + 1) % args.log_interval == 0:
            logger.info(
                f'Batch: {i + 1}/{len(trainloader)} | Loss: {total_loss / (i + 1):.3f} | '
                f'Acc: {100. * total_correct / total_samples:.2f}% | '
            )

    if loss_history is not None and not np.isfinite(loss_history[:, epoch]).all():
        raise RuntimeError(f'Epoch {epoch}: missing or non-finite per-sample losses')

    if perturbed_data is not None:
        selection_history.append({
            'epoch': epoch, 'selected_samples': total_samples,
            'selected_affected': selected_affected, 'selected_changed_labels': selected_changed,
            'affected_fraction': selected_affected / total_samples,
            'changed_label_fraction': selected_changed / total_samples,
        })
        logger.info(f'Epoch {epoch} selected={total_samples} | '
                    f'affected among selected={selected_affected / total_samples:.2%} | '
                    f'changed labels among selected={selected_changed / total_samples:.2%}')

    end_time = time.time()
    epoch_time = end_time - start_time
    train_times.append(epoch_time)
    logger.info(f"Train Epoch {epoch} Time: {epoch_time:.2f} seconds")


def test(epoch):
    global best_acc
    global best_epoch
    model.eval()
    test_loss, correct, total = 0, 0, 0
    start_time = time.time()
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = test_criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    end_time = time.time()
    epoch_time = end_time - start_time
    test_times.append(epoch_time)

    acc = 100. * correct / total
    evaluation_loss = test_loss / len(testloader)
    bandit_reward = trainset.update_bandit(evaluation_loss, minimize=True)
    logger.info(f'Test Epoch: {epoch} | Test Acc: {acc:.2f}% | Test Loss: {evaluation_loss:.3f}')
    if args.prune_method == 'delta_loss' and args.bandit_enabled:
        weights = trainset.get_bandit_weights()
        logger.info(
            f'Delta-loss bandit weights [progress, hardness, forgetting]: '
            f'[{weights[0]:.4f}, {weights[1]:.4f}, {weights[2]:.4f}]'
            + (f' | reward: {bandit_reward:.6f}' if bandit_reward is not None else '')
        )
    logger.info(f"Test Epoch {epoch} Time: {epoch_time:.2f} seconds")

    if acc > best_acc:
        best_acc = acc
        best_epoch = epoch
        state = {'net': model.state_dict(), 'acc': acc, 'epoch': epoch}
        if args.save_model:
            os.makedirs('checkpoint', exist_ok=True)
            torch.save(state, f'./checkpoint/{args.dataset}_{args.model}_best.pth')
    logger.info(f'epoch:{epoch} Test Accuracy:{100. * correct / total} Test loss:{evaluation_loss}')
    logger.info(f'Best Accuracy:{best_acc} Best Epoch:{best_epoch}\n\n')
    return {'epoch': epoch, 'test_accuracy': acc, 'test_loss': evaluation_loss}


if __name__ == '__main__':
    for epoch in range(start_epoch, args.num_epoch):
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.max_lr,
                                                           steps_per_epoch=len(trainloader),
                                                           epochs=args.num_epoch, div_factor=args.div_factor,
                                                           final_div_factor=args.final_div, pct_start=args.pct_start,
                                                           last_epoch=epoch * len(trainloader) - 1)
        if signal_weight_history is not None:
            # Snapshot the current selection, before validation updates its policy.
            epoch_weights = trainset.get_bandit_weights()
            epoch_expected_weights = trainset.get_bandit_expected_weights()
            selection_epoch = trainloader.sampler.epoch - 1
            if (not trainloader.sampler.prune_enabled
                    or selection_epoch >= trainloader.sampler.stop_prune_epoch
                    or not 0 < args.ratio < 1):
                selection_phase = 'full_data'
            elif selection_epoch < 2:
                selection_phase = 'warmup'
            else:
                selection_phase = 'pruning'
        train(epoch)
        evaluation_history.append(test(epoch))

        if signal_weight_history is not None:
            signal_weight_history[epoch] = epoch_weights
            signal_expected_weight_history[epoch] = epoch_expected_weights
            # During warmup/full-data phases, these are retained policy weights;
            # weights_used=0 indicates they were not used to rank samples.
            with open(args.signal_weights_output, 'a', newline='') as weight_file:
                csv.writer(weight_file).writerow([
                    epoch, *epoch_weights, selection_phase, int(selection_phase == 'pruning'),
                    *epoch_expected_weights,
                ])
            np.save(os.path.splitext(args.signal_weights_output)[0] + '.npy',
                    signal_weight_history[:epoch + 1], allow_pickle=False)
            np.save(os.path.splitext(args.signal_weights_output)[0] + '_expected.npy',
                    signal_expected_weight_history[:epoch + 1], allow_pickle=False)
            logger.info(
                f'Epoch {epoch} selection weights [progress, hardness, forgetting]: '
                f'{epoch_weights.tolist()} | expected={epoch_expected_weights.tolist()} | '
                f'phase={selection_phase}'
            )

        # test() has applied this epoch's reward to its own sampled action.
        # Only now select the following epoch, using the updated bandit policy.
        # This also sets len(trainloader) for the next scheduler construction.
        if epoch + 1 < args.num_epoch:
            trainloader.sampler.prepare_next_epoch()

    if loss_history is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.loss_output)), exist_ok=True)
        np.save(args.loss_output, loss_history, allow_pickle=False)
        logger.info(f'Saved per-sample losses: {args.loss_output} | '
                    f'shape={loss_history.shape} | dtype={loss_history.dtype}')

    if args.results_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.results_output)), exist_ok=True)
        results = {
            'dataset': args.dataset, 'model': args.model, 'seed': args.seed,
            'noise_mode': args.noise_mode, 'noise_ratio': args.noise_ratio,
            'seed_dataset': args.seed_dataset, 'selection_ratio': args.ratio,
            'prune_method': args.prune_method, 'num_epoch': args.num_epoch, 'delta': args.delta,
            'best_test_accuracy': best_acc, 'best_epoch': best_epoch,
            'last_test_accuracy': evaluation_history[-1]['test_accuracy'],
            'evaluation_history': evaluation_history, 'selection_history': selection_history,
            'config': vars(args),
            'clip_prefilter': args.clip_prefilter,
        }
        if clip_summary is not None:
            results['clip_summary'] = clip_summary
            results['clip_keep_ratio'] = clip_summary['actual_keep_ratio']
            results['original_training_samples'] = clip_summary['source_samples']
            pruning_samples = len(trainset) if args.ratio >= 1 else max(1, int(len(trainset) * args.ratio))
            results['effective_selection_ratio'] = pruning_samples / clip_summary['source_samples']
        if perturbed_data is not None:
            results['affected_samples'] = len(perturbed_data.affected_indices)
            results['changed_labels'] = len(perturbed_data.changed_indices)
            results['training_samples'] = len(trainset)
            results['validation_samples'] = len(testset)
        with open(args.results_output, 'w') as result_file:
            json.dump(results, result_file, indent=2, allow_nan=False)
        logger.info(f'Saved experiment results to {args.results_output}')


    logger.info(f'Best Test Accuracy: {best_acc:.2f}%')
    logger.info(f'Total saved sample forwarding by InfoBatch: {trainset.total_save()}')
    logger.info(f"Train times per epoch: {train_times}")
    logger.info(f"Test times per epoch: {test_times}")
    logger.info(f"Average train time: {np.mean(train_times):.2f} seconds")
    logger.info(f"Average test time: {np.mean(test_times):.2f} seconds")
    logger.info(f"Total train time: {np.sum(train_times):.2f} seconds")
    logger.info(f"Total test time: {np.sum(test_times):.2f} seconds")
    logger.info(f'High {trainset.high_count_above}, Low {trainset.high_count_below}')
