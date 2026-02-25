"""
Generalized Reinforcement Policy Optimization (GRPO) training pipeline.

This module provides:
 1. A policy network architecture designed for RL tasks.
 2. GAE (Generalized Advantage Estimation) for advantage calculation.
 3. A GRPO-style policy loss and optimizer step.
 4. Integration hooks with an episode data loader for training.

The code is written with clarity and comments so it is easy to adapt
to your own environments and data loaders.
"""

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Policy network architecture
# ============================================================


class MLPPolicy(nn.Module):
    """
    A simple multi-layer perceptron (MLP) policy network for discrete actions.

    This network maps a state vector to a categorical distribution over actions.
    It can be used in both online RL and offline episode-based training.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        activation: Callable[[torch.Tensor], torch.Tensor] = F.relu,
    ) -> None:
        super().__init__()
        self.activation = activation

        layers: List[nn.Module] = []
        last_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h

        # Trunk produces hidden representation
        self.trunk = nn.Sequential(*layers)
        # Final linear layer produces logits for each discrete action
        self.logits_layer = nn.Linear(last_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass that returns action logits.

        Args:
            obs: Tensor of shape [batch_size, obs_dim].

        Returns:
            logits: Tensor of shape [batch_size, action_dim].
        """
        x = self.trunk(obs)
        logits = self.logits_layer(x)
        return logits

    def get_action_distribution(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        """
        Build a categorical distribution over actions from observations.
        """
        logits = self.forward(obs)
        return torch.distributions.Categorical(logits=logits)

    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample an action from the policy.

        Returns:
            action: Sampled actions (long tensor).
            log_prob: Log probability of the sampled actions.
        """
        dist = self.get_action_distribution(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob


class ValueNetwork(nn.Module):
    """
    A simple value function approximator V(s) using an MLP.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: Tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()

        layers: List[nn.Module] = []
        last_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h

        self.trunk = nn.Sequential(*layers)
        self.value_head = nn.Linear(last_dim, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass that returns state values.

        Args:
            obs: Tensor of shape [batch_size, obs_dim].

        Returns:
            values: Tensor of shape [batch_size], squeezed.
        """
        x = self.trunk(obs)
        values = self.value_head(x).squeeze(-1)
        return values


# ============================================================
# 2. Advantage calculation: GAE (Generalized Advantage Estimation)
# ============================================================


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
    last_value: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute GAE advantages and returns for a single trajectory.

    Args:
        rewards: Tensor [T] of rewards.
        values: Tensor [T] of value estimates V(s_t).
        dones: Tensor [T] of episode termination flags (1.0 if done, else 0.0).
        gamma: Discount factor.
        lam: GAE lambda parameter.
        last_value: Bootstrap value for V(s_{T}) (0 if terminal).

    Returns:
        advantages: Tensor [T] of advantage estimates.
        returns: Tensor [T] of discounted returns (advantages + values).
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_advantage = 0.0

    # Iterate backwards over the trajectory
    for t in reversed(range(T)):
        # If done[t] == 1, then there is no bootstrap from next state
        mask = 1.0 - dones[t]
        next_value = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * mask - values[t]
        last_advantage = delta + gamma * lam * mask * last_advantage
        advantages[t] = last_advantage

    returns = advantages + values
    return advantages, returns


# ============================================================
# 3. GRPO-style policy loss and optimizer
# ============================================================


@dataclass
class GRPOConfig:
    """
    Hyperparameters controlling the GRPO-style update.
    """

    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


class GRPOAgent:
    """
    A minimal GRPO-style agent that optimizes a policy (and optionally a value network)
    from batches of episodes.

    The loss implemented is:
        L = - E[ advantage * log pi(a|s) ]         (policy loss)
            - entropy_coef * E[H(pi(.|s))]        (entropy bonus)
            + value_coef * E[(V(s) - R)^2]        (value loss)

    Note: This is close in spirit to vanilla policy gradient with entropy
    and a learned baseline. GRPO variants for LLMs often operate on more
    complex structures (e.g., sequence-level rewards). This implementation
    focuses on the core RL optimization logic in PyTorch.
    """

    def __init__(
        self,
        policy: MLPPolicy,
        value_fn: Optional[ValueNetwork],
        config: Optional[GRPOConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.policy = policy
        self.value_fn = value_fn
        self.config = config or GRPOConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy.to(self.device)
        if self.value_fn is not None:
            self.value_fn.to(self.device)

        # Create a single optimizer over both policy and value parameters (if value_fn exists)
        params = list(self.policy.parameters())
        if self.value_fn is not None:
            params += list(self.value_fn.parameters())
        self.optimizer = torch.optim.Adam(params, lr=self.config.lr)

    def _policy_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute policy loss and entropy term.
        """
        dist = self.policy.get_action_distribution(obs)
        log_probs = dist.log_prob(actions)

        # Normalize advantages for numerical stability (optional but common)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Policy gradient loss: maximize advantage-weighted log probs
        policy_loss = -(advantages * log_probs).mean()

        # Entropy bonus encourages exploration
        entropy = dist.entropy().mean()
        entropy_loss = -self.config.entropy_coef * entropy

        return policy_loss + entropy_loss, entropy

    def _value_loss(self, obs: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        """
        Compute value function regression loss to the Monte Carlo returns.
        """
        if self.value_fn is None:
            return torch.tensor(0.0, device=self.device)
        values = self.value_fn(obs)
        return self.config.value_coef * F.mse_loss(values, returns)

    def update_from_batch(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> dict:
        """
        Perform a single GRPO update using one batch of (potentially multiple) trajectories.

        This function assumes that the batch is arranged as concatenated trajectories of
        equal length, or that `dones` correctly flags episode boundaries. For clarity,
        we compute GAE per batch as if it is one long trajectory, but you can adapt this
        to per-episode computation if necessary.
        """
        obs = obs.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)

        # Compute value estimates and GAE advantages
        if self.value_fn is not None:
            with torch.no_grad():
                values = self.value_fn(obs)
        else:
            # If no value function is provided, we use zero values (i.e., returns = rewards)
            values = torch.zeros_like(rewards)

        advantages, returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            gamma=self.config.gamma,
            lam=self.config.lam,
            last_value=0.0,
        )

        self.optimizer.zero_grad()

        policy_loss, entropy = self._policy_loss(obs, actions, advantages)
        value_loss = self._value_loss(obs, returns)

        loss = policy_loss + value_loss
        loss.backward()

        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(
            list(self.policy.parameters())
            + (list(self.value_fn.parameters()) if self.value_fn is not None else []),
            self.config.max_grad_norm,
        )
        self.optimizer.step()

        return {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
        }


# ============================================================
# 4. Integration with a data loader for training episodes
# ============================================================


class EpisodeBatch:
    """
    Simple container for one batch of transitions, typically coming from
    a PyTorch DataLoader.
    """

    def __init__(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        self.obs = obs
        self.actions = actions
        self.rewards = rewards
        self.dones = dones


class GRPOTrainer:
    """
    High-level training loop wrapper that connects a GRPOAgent with an
    iterable episode data loader.

    The data loader is expected to yield `EpisodeBatch`-like objects, or
    tuples/lists convertible to that structure.
    """

    def __init__(
        self,
        agent: GRPOAgent,
        dataloader: Iterable,
        device: Optional[torch.device] = None,
    ) -> None:
        self.agent = agent
        self.dataloader = dataloader
        self.device = device or agent.device

    def _to_episode_batch(self, batch) -> EpisodeBatch:
        """
        Helper to convert various batch formats into `EpisodeBatch`.

        Supported formats:
            - EpisodeBatch instance
            - Tuple/list: (obs, actions, rewards, dones)
        """
        if isinstance(batch, EpisodeBatch):
            return batch
        if isinstance(batch, (list, tuple)) and len(batch) == 4:
            obs, actions, rewards, dones = batch
            return EpisodeBatch(obs, actions, rewards, dones)
        raise TypeError(
            "Batch must be an EpisodeBatch or (obs, actions, rewards, dones) tuple/list."
        )

    def train(self, num_epochs: int) -> List[dict]:
        """
        Run GRPO training for a number of epochs over the provided dataloader.

        Returns:
            A list of dicts with logged metrics for each batch.
        """
        logs: List[dict] = []
        for epoch in range(num_epochs):
            for batch in self.dataloader:
                ep_batch = self._to_episode_batch(batch)

                # Ensure tensors are float / long as expected
                obs = ep_batch.obs.float()
                actions = ep_batch.actions.long()
                rewards = ep_batch.rewards.float()
                dones = ep_batch.dones.float()

                stats = self.agent.update_from_batch(
                    obs=obs,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                )
                stats["epoch"] = epoch
                logs.append(stats)
        return logs


__all__ = [
    "MLPPolicy",
    "ValueNetwork",
    "GRPOConfig",
    "GRPOAgent",
    "EpisodeBatch",
    "GRPOTrainer",
    "compute_gae",
]

