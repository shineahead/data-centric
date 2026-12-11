import math
import numpy as np
from torch.utils.data import Dataset, Sampler

from .bandit import ContextualBandit

class InfoBatch(Dataset):
    """
    InfoBatch数据集类，用于实现自适应的样本选择和权重调整
    继承自PyTorch的Dataset类，支持根据样本学习情况动态调整训练样本
    """
    def __init__(
        self,
        dataset,
        ratio=0.5,
        num_epoch=None,
        delta=0.875,
        prune_method="random",
        bandit_enabled=True,
        bandit_lr=1e-3,
        bandit_hidden_dim=32,
        bandit_baseline_momentum=0.9,
        bandit_entropy_coef=1e-3,
        bandit_seed=None,
        use_hardness=True,
        use_progress=True,
        use_forgetting=True,
        use_staleness=True,
    ):
        """
        初始化InfoBatch数据集
        
        参数:
            dataset: 原始数据集
            ratio: 保留已学好样本的比例，默认0.5
            num_epoch: 总训练轮数
            delta: 停止剪枝的比例阈值，默认0.875
        """
        self.dataset = dataset  # 原始数据集
        self.ratio = ratio  # 保留已学好样本的比例
        self.num_epoch = num_epoch  # 总训练轮数
        self.delta = delta  # 停止剪枝的比例阈值
        self.prune_method = prune_method
        # Signal order matches the existing bandit weights and logging.
        self.delta_loss_signal_mask = np.array(
            [use_progress, use_hardness, use_forgetting], dtype=bool
        )
        self.delta_loss_signal_count = int(self.delta_loss_signal_mask.sum())
        if prune_method == "delta_loss" and self.delta_loss_signal_count == 0:
            raise ValueError("delta_loss requires at least one enabled signal")
        self.scores = np.ones([len(self.dataset)])  # 样本分数数组，初始化为全1
        self.weights = np.ones(len(self.dataset))  # 样本权重数组，初始化为全1
        self.save_num = 0  # 累计节省的样本数量
        self.high_count_above = 0  # 高分样本数量大于阈值的epoch数
        self.high_count_below = 0  # 高分样本数量小于等于阈值的epoch数
        self.epoch_count = 0       # 总epoch数
        self.all_indices = list(range(len(self.dataset)))

        self.prev_losses = None
        self.ema_current_loss = np.zeros(len(self.dataset))
        self.ema_delta_loss = np.zeros(len(self.dataset))
        self.delta_loss_scores = np.zeros(len(self.dataset))
        self.delta_loss_prune_count = 0
        self.delta_loss_ema_beta = 0.9
        self.staleness_lambda = 1.0
        self.staleness_tau = 5.0
        self.use_staleness = use_staleness
        self.last_selected_epoch = np.zeros(len(self.dataset))
        self.score_updated = np.zeros(len(self.dataset), dtype=bool)
        self.bandit = None
        # A single remaining signal has a fixed weight of one.
        if bandit_enabled and self.delta_loss_signal_count > 1:
            self.bandit = ContextualBandit(
                context_dim=5,
                action_dim=self.delta_loss_signal_count,
                hidden_dim=bandit_hidden_dim,
                lr=bandit_lr,
                baseline_momentum=bandit_baseline_momentum,
                entropy_coef=bandit_entropy_coef,
                seed=bandit_seed,
            )
        self.bandit_weights = np.zeros(3, dtype=np.float32)
        if self.delta_loss_signal_count > 0:
            self.bandit_weights[self.delta_loss_signal_mask] = (
                1.0 / self.delta_loss_signal_count
            )
        self.bandit_expected_weights = self.bandit_weights.copy()
        self.bandit_context = None
        self.bandit_last_reward = 0.0
        self.bandit_previous_metric = None
        self.bandit_update_count = 0
        self.prune_methods = {
            "infobatch": self.prune,
            "random": self.random_prune,
            "delta_loss": self.delta_loss_prune,
        }

        if self.prune_method not in self.prune_methods:
            raise ValueError(f"Unsupported prune_method: {self.prune_method}")

    def __setscore__(self, indices, values):
        self.scores[indices] = values
        self.score_updated[indices] = True

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        native_outputs = self.dataset[index]
        weight = self.weights[index]

        return index, *native_outputs, weight

    def prune(self, rng=None):
        rng = rng or np.random
        scores = np.asarray(self.scores)
        all_samples = np.arange(len(self.dataset))
        self.weights = np.ones(len(self.dataset))

        well_learned_mask = scores < scores.mean()
        well_learned_samples = all_samples[well_learned_mask]
        high_score_samples = all_samples[~well_learned_mask]

        if self.ratio <= 0 or len(well_learned_samples) == 0:
            selected_well_learned_samples = np.array([], dtype=all_samples.dtype)
        elif self.ratio >= 1:
            selected_well_learned_samples = well_learned_samples
        else:
            keep_num = int(len(well_learned_samples) * self.ratio)
            selected_well_learned_samples = rng.choice(
                well_learned_samples,
                keep_num,
                replace=False
            )

        selected_samples = np.concatenate([
            high_score_samples,
            selected_well_learned_samples
        ])

        if self.ratio > 0 and len(selected_well_learned_samples) > 0:
            self.weights[selected_well_learned_samples] = 1 / self.ratio

        print('Cut {} samples for next iteration'.format(len(self.dataset)-len(selected_samples)))
        self.save_num += len(self.dataset) - len(selected_samples)
        rng.shuffle(selected_samples)

        return selected_samples.tolist()

    def random_prune(self, rng=None):
        """
        随机选择下一轮训练样本，用作随机采样baseline。

        返回:
            selected_samples: 随机保留的样本索引列表
        """
        rng = rng or np.random
        all_samples = np.arange(len(self.dataset))
        self.weights = np.ones(len(self.dataset))

        if self.ratio >= 1:
            selected_samples = all_samples
        elif self.ratio <= 0:
            selected_samples = np.array([], dtype=all_samples.dtype)
        else:
            keep_num = int(len(self.dataset) * self.ratio)
            keep_num = max(1, keep_num)
            selected_samples = rng.choice(
                all_samples,
                keep_num,
                replace=False
            )
            self.weights[selected_samples] = 1 / self.ratio

        print('Randomly cut {} samples for next iteration'.format(len(self.dataset)-len(selected_samples)))
        self.save_num += len(self.dataset) - len(selected_samples)
        rng.shuffle(selected_samples)

        return selected_samples.tolist()

    def delta_loss_prune(self, rng=None):
        """
        根据delta loss动态分数选择下一轮训练样本。

        前两轮不裁剪，用于收集连续两轮loss；第三轮开始根据
        progress、hardness和forgetting的加权分数保留top-ratio样本。

        返回:
            selected_samples: 剪枝后保留的样本索引列表
        """
        rng = rng or np.random
        all_samples = np.arange(len(self.dataset))
        self.weights = np.ones(len(self.dataset))

        if self.delta_loss_prune_count > 0:
            self._update_loss_dynamics()

        if self.delta_loss_prune_count < 2:
            selected_samples = all_samples
            print('Delta loss warmup {}: Cut 0 samples for next iteration'.format(
                self.delta_loss_prune_count + 1
            ))
        elif self.ratio >= 1:
            selected_samples = all_samples
            print('Delta loss cut 0 samples for next iteration')
        elif self.ratio <= 0:
            selected_samples = np.array([], dtype=all_samples.dtype)
            print('Delta loss cut {} samples for next iteration'.format(len(self.dataset)))
        else:
            score = self._compute_delta_loss_score()
            keep_num = int(len(self.dataset) * self.ratio)
            keep_num = max(1, keep_num)

            shuffled_samples = rng.permutation(all_samples)
            sorted_local_idx = np.argsort(score[shuffled_samples], kind='stable')[::-1]
            selected_samples = shuffled_samples[sorted_local_idx[:keep_num]]
            self.weights[selected_samples] = 1 / self.ratio

            print('Delta loss cut {} samples for next iteration'.format(
                len(self.dataset) - len(selected_samples)
            ))

        self.save_num += len(self.dataset) - len(selected_samples)
        self.last_selected_epoch[selected_samples] = self.delta_loss_prune_count
        rng.shuffle(selected_samples)
        self.score_updated[:] = False
        self.delta_loss_prune_count += 1

        return selected_samples.tolist()

    def _update_loss_dynamics(self):
        updated_indices = np.where(self.score_updated)[0]
        if len(updated_indices) == 0:
            return

        current_losses = np.asarray(self.scores, dtype=np.float64)
        if self.prev_losses is None:
            self.prev_losses = current_losses.copy()
            self.ema_current_loss[updated_indices] = current_losses[updated_indices]
            return

        delta_loss = current_losses[updated_indices] - self.prev_losses[updated_indices]
        beta = self.delta_loss_ema_beta

        self.ema_current_loss[updated_indices] = (
            beta * self.ema_current_loss[updated_indices]
            + (1 - beta) * current_losses[updated_indices]
        )
        self.ema_delta_loss[updated_indices] = (
            beta * self.ema_delta_loss[updated_indices]
            + (1 - beta) * delta_loss
        )
        self.prev_losses[updated_indices] = current_losses[updated_indices]

    def _compute_delta_loss_score(self):
        hardness = self.ema_current_loss
        progress = -self.ema_delta_loss
        forgetting = np.maximum(self.ema_delta_loss, 0)

        total_epoch = self.num_epoch
        if total_epoch is None or not np.isfinite(total_epoch) or total_epoch <= 0:
            total_epoch = max(self.delta_loss_prune_count + 1, 1)

        current_epoch = min(self.delta_loss_prune_count, total_epoch)
        r = (total_epoch - current_epoch) / total_epoch

        # Excluded signals must also be absent from the bandit context.
        progress = (
            self._normalize(progress) if self.delta_loss_signal_mask[0]
            else np.zeros_like(progress)
        )
        hardness = (
            self._normalize(hardness) if self.delta_loss_signal_mask[1]
            else np.zeros_like(hardness)
        )
        forgetting = (
            self._normalize(forgetting) if self.delta_loss_signal_mask[2]
            else np.zeros_like(forgetting)
        )

        if self.bandit is not None:
            context = np.array([
                r,
                progress.mean(),
                hardness.mean(),
                forgetting.mean(),
                self.bandit_last_reward,
            ], dtype=np.float32)
            self.bandit_context = context
            self.bandit_weights = np.zeros(3, dtype=np.float32)
            self.bandit_weights[self.delta_loss_signal_mask] = self.bandit.select(context)
            self.bandit_expected_weights = np.zeros(3, dtype=np.float32)
            self.bandit_expected_weights[self.delta_loss_signal_mask] = self.bandit.last_expected_action
        else:
            # Fixed equal weights across enabled signals, independent of epoch.
            self.bandit_weights = np.zeros(3, dtype=np.float32)
            if self.delta_loss_signal_count > 0:
                self.bandit_weights[self.delta_loss_signal_mask] = (
                    1.0 / self.delta_loss_signal_count
                )
            self.bandit_expected_weights = self.bandit_weights.copy()

        base_score = (
            self.bandit_weights[0] * progress
            + self.bandit_weights[1] * hardness
            + self.bandit_weights[2] * forgetting
        )
        self.delta_loss_scores = self._apply_staleness_compensation(base_score)
        return self.delta_loss_scores

    def _apply_staleness_compensation(self, base_score):
        if not self.use_staleness:
            return base_score
        age = self.delta_loss_prune_count - self.last_selected_epoch
        bonus = 1 + self.staleness_lambda * (1 - np.exp(-age / self.staleness_tau))
        return base_score * bonus

    @staticmethod
    def _normalize(values):
        values = np.asarray(values, dtype=np.float64)
        min_value = values.min()
        max_value = values.max()
        if max_value - min_value < 1e-12:
            return np.zeros_like(values)
        return (values - min_value) / (max_value - min_value)

    def pruning_sampler(self):
        """返回带剪枝功能的采样器"""
        return InfoBatchSampler(self, self.num_epoch, self.delta, prune=True)

    def apply_prune(self, rng=None):
        """根据prune_method选择对应的剪枝策略"""
        return self.prune_methods[self.prune_method](rng)

    def no_prune(self, rng=None):
        """
        不进行剪枝，返回所有样本的随机排列
        
        返回:
            samples: 随机打乱的样本索引列表
        """
        rng = rng or np.random
        samples = np.arange(len(self.dataset))
        rng.shuffle(samples)
        return samples.tolist()

    def mean_score(self):
        """返回样本分数的平均值"""
        return self.scores.mean()

    def normal_sampler_no_prune(self):
        """返回不进行剪枝的普通采样器  这块传入的参数有问题，应该传入self"""
        return InfoBatchSampler(self, self.num_epoch, self.delta, prune=False)

    def get_weights(self, indexes):
        """
        获取指定索引的权重
        
        参数:
            indexes: 样本索引
            
        返回:
            对应索引的权重值
        """
        return self.weights[indexes]

    def total_save(self):
        """返回累计节省的样本总数"""
        return self.save_num

    def reset_weights(self):
        """重置所有样本权重为1"""
        self.weights = np.ones(len(self.dataset))

    def update_bandit(self, metric, minimize=False):
        """Update the bandit from the change in an evaluation metric.

        When ``minimize`` is true, a decrease in the metric is treated as a
        positive reward, which is appropriate for losses.
        """
        if self.bandit is None:
            return None

        metric = float(metric)
        if self.bandit_previous_metric is None:
            self.bandit_previous_metric = metric
            return None

        if minimize:
            metric_delta = self.bandit_previous_metric - metric
        else:
            metric_delta = metric - self.bandit_previous_metric
        # Normalize by the previous metric so the policy sees a comparable
        # reward when different tasks use losses with different scales.
        reward = metric_delta / max(abs(self.bandit_previous_metric), 1e-8)
        self.bandit_previous_metric = metric
        advantage = self.bandit.update(reward)
        self.bandit_last_reward = reward
        if advantage is not None:
            self.bandit_update_count += 1
        return reward

    def get_bandit_weights(self):
        """Return the most recent progress/hardness/forgetting weights."""
        return self.bandit_weights.copy()

    def get_bandit_expected_weights(self):
        """Return expected weights of the distribution that sampled the current action."""
        return self.bandit_expected_weights.copy()


class InfoBatchSampler(Sampler):
    """
    InfoBatch采样器类，用于控制样本的采样策略
    支持在训练过程中动态切换剪枝和非剪枝模式
    每轮验证及bandit更新完成后，显式调用prepare_next_epoch准备下一轮。
    """
    def __init__(self, infobatch_dataset, num_epoch=math.inf, delta=1., prune=True):
        """
        初始化采样器
        
        参数:
            infobatch_dataset: InfoBatch数据集实例
            num_epoch: 总训练轮数，默认无穷大
            delta: 停止剪枝的比例，默认1
        """
        self.infobatch_dataset = infobatch_dataset
        self.prune_enabled = prune
        self.stop_prune_epoch = self._get_stop_prune_epoch(num_epoch, delta)
        self.epoch = 0
        self.seq = []
        self.prepare_next_epoch()

    @staticmethod
    def _get_stop_prune_epoch(num_epoch, delta):
        if num_epoch is None:
            return math.inf
        return num_epoch * delta

    def _should_prune(self):
        return self.prune_enabled and self.epoch < self.stop_prune_epoch

    def prepare_next_epoch(self):
        """Prepare a selection after the previous epoch's validation/update.

        Iterating only reads the current selection. DataLoader prefetching may
        exhaust this iterator before training finishes, so selection and bandit
        sampling must never be triggered by iterator exhaustion.
        """
        rng = np.random.default_rng(self.epoch)

        if self._should_prune():
            self.seq = self.infobatch_dataset.apply_prune(rng)
        else:
            if self.epoch == math.ceil(self.stop_prune_epoch):
                self.infobatch_dataset.reset_weights()
            self.seq = self.infobatch_dataset.no_prune(rng)

        self.epoch += 1

    def __len__(self):
        """返回当前采样序列的长度"""
        return len(self.seq)

    def __iter__(self):
        """
        返回迭代器
        
        返回:
            当前epoch的样本索引迭代器
        """
        for index in self.seq:
            yield index
