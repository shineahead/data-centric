"""Contextual bandit policy used to combine delta-loss signals."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Dirichlet


class ContextualBandit:
    """
    Produce three non-negative weights from the current pruning context.

    The action is sampled from a Dirichlet policy so that it is always a
    normalized three-dimensional weight vector.  A REINFORCE update is
    applied after the next validation metric is available.
    """

    def __init__(
        self,
        context_dim=5,
        action_dim=3,
        hidden_dim=32,
        lr=1e-3,
        baseline_momentum=0.9,
        entropy_coef=1e-3,
        seed=None,
    ):
        rng_state = None
        if seed is not None:
            rng_state = torch.random.get_rng_state()
            torch.manual_seed(seed)

        self.policy = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        # Start from a uniform policy.  Learning then comes from the
        # contextual policy-gradient updates rather than random initialization.
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)
        if rng_state is not None:
            torch.random.set_rng_state(rng_state)

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.baseline_momentum = float(baseline_momentum)
        self.entropy_coef = float(entropy_coef)
        self.baseline = None
        self.pending_log_prob = None
        self.pending_entropy = None
        self.last_action = np.full(action_dim, 1.0 / action_dim, dtype=np.float32)
        self.last_expected_action = self.last_action.copy()

    def select(self, context):
        """Sample an action and retain the same distribution's expected weights."""
        context = torch.as_tensor(context, dtype=torch.float32).view(1, -1)
        logits = self.policy(context).squeeze(0)
        concentration = F.softplus(logits) + 1e-3
        distribution = Dirichlet(concentration)
        # E[w_i] = concentration_i / sum(concentration), before policy updates.
        self.last_expected_action = distribution.mean.detach().cpu().numpy().astype(np.float32)
        rng_state = torch.random.get_rng_state()
        action = distribution.sample()
        # Keep policy exploration independent from model/data augmentation RNG.
        torch.random.set_rng_state(rng_state)

        self.pending_log_prob = distribution.log_prob(action)
        self.pending_entropy = distribution.entropy()
        self.last_action = action.detach().cpu().numpy().astype(np.float32)
        return self.last_action.copy()

    def update(self, reward):
        """Apply one REINFORCE update for the most recently sampled action."""
        if self.pending_log_prob is None:
            return None

        reward = float(reward)
        if self.baseline is None:
            advantage = reward
            self.baseline = reward
        else:
            advantage = reward - self.baseline
            self.baseline = (
                self.baseline_momentum * self.baseline
                + (1.0 - self.baseline_momentum) * reward
            )

        policy_loss = -advantage * self.pending_log_prob
        policy_loss -= self.entropy_coef * self.pending_entropy

        self.optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.pending_log_prob = None
        self.pending_entropy = None
        return advantage
