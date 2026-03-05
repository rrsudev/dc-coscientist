"""
GRPO adapter for LAB-Bench + Dynamic Cheatsheet style memory.

Design goals
------------
This module connects the generic GRPO pipeline in `grpo_pipeline.py` to the
LAB-Bench episode format:

  * Environment:
      - Each episode = one LAB-Bench multiple-choice query.
      - State s = (question x, current memory entries M_k).
      - Action a = high-level memory-control decision, e.g. how many entries
        to retrieve (k) and whether to write / update memory.

  * Reward:
      r = 1[ŷ = y] - λ_tok * |M_k| - λ_write * 1[write]
      where:
        - 1[ŷ = y] is 1.0 if the answer is correct (0.0 otherwise),
        - |M_k| is the number of tokens in the used memory,
        - 1[write] is 1 if the policy chose to write/update memory.

This file does NOT make network calls or directly invoke language models.
Instead, it expects you to provide:

  * A state encoder  f(x, M_k) -> R^d  (e.g., question+memory embedding),
  * An answer function  answer_fn(x, M_k, action) -> str  that runs your
    Dynamic Cheatsheet / Teacher Memory logic and returns the model's answer.

Those components are plugged into a small environment wrapper that produces
PyTorch tensors suitable for the GRPOAgent.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dynamic_cheatsheet.utils.evaluation import eval_for_multiple_choice


# ============================================================
# 1. Reward definition for LAB-Bench with memory
# ============================================================


@dataclass
class LABBenchRewardConfig:
    """
    Configuration of the LAB-Bench reward components.

    Attributes:
        lambda_tok: Penalty weight per token in M_k.
        lambda_write: Fixed penalty for choosing a write/update action.
        correct_reward: Reward if the answer is correct.
        incorrect_reward: Reward if the answer is incorrect.
    """

    lambda_tok: float = 1e-4
    lambda_write: float = 0.05
    correct_reward: float = 1.0
    incorrect_reward: float = 0.0


def compute_labbench_reward(
    *,
    question_with_choices: str,
    predicted_answer: str,
    correct_answer: str,
    memory_entries: Sequence[str],
    wrote_memory: bool,
    token_counter: Callable[[str], int],
    cfg: LABBenchRewardConfig,
) -> float:
    """
    Compute the scalar reward for a single LAB-Bench episode.

    Args:
        question_with_choices: Full MC question text including options (x).
        predicted_answer: Model's final answer string (ŷ).
        correct_answer: Correct option string/letter (y).
        memory_entries: List of memory snippets M_k used for this query.
        wrote_memory: Whether the policy decided to write/update memory.
        token_counter: Callable that returns token count for a string
                       (e.g., `LanguageModel.count_tokens` or tiktoken wrapper).
        cfg: Reward configuration (penalties and base rewards).
    """
    # 1[ŷ = y] correctness term
    is_correct = eval_for_multiple_choice(
        input_text=question_with_choices,
        final_answer=predicted_answer,
        target=correct_answer,
    )
    base = cfg.correct_reward if is_correct else cfg.incorrect_reward

    # Memory token penalty  λ_tok * |M_k|
    mem_text = "\n\n".join(memory_entries) if memory_entries else ""
    num_tokens = token_counter(mem_text) if mem_text else 0
    mem_penalty = cfg.lambda_tok * float(num_tokens)

    # Write penalty  λ_write * 1[write]
    write_penalty = cfg.lambda_write * float(bool(wrote_memory))

    return float(base - mem_penalty - write_penalty)


# ============================================================
# 2. Episode representation
# ============================================================


@dataclass
class LABBenchEpisode:
    """
    One LAB-Bench episode = one query with memory usage and a single GRPO step.

    This is a single-step episode (bandit-style):
        s_0 = (x, M_k),     a_0 = memory control decision,
        r_0 = reward as above, and the episode terminates.
    """

    # Raw fields (for logging / analysis)
    question_with_choices: str
    correct_answer: str
    predicted_answer: str
    memory_entries: List[str]
    wrote_memory: bool

    # RL interface
    obs_vector: np.ndarray  # state embedding f(x, M_k) in R^d
    action_index: int  # discrete action taken (e.g., encodes k and write flag)
    reward: float


class LABBenchEpisodeDataset(Dataset):
    """
    PyTorch Dataset wrapping a list of LABBenchEpisode objects.

    This produces data in the exact format expected by GRPOAgent.update_from_batch:
        obs      -> float32 tensor [T, obs_dim]
        actions  -> long tensor [T]
        rewards  -> float32 tensor [T]
        dones    -> float32 tensor [T]  (all ones, single-step episodes)
    """

    def __init__(self, episodes: Sequence[LABBenchEpisode]) -> None:
        super().__init__()
        if len(episodes) == 0:
            raise ValueError("LABBenchEpisodeDataset requires at least one episode.")
        self.episodes = list(episodes)

        # Sanity check obs dimensionality
        obs_dims = {ep.obs_vector.shape for ep in self.episodes}
        if len(obs_dims) != 1:
            raise ValueError(f"Inconsistent obs_vector shapes found: {obs_dims}")

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int):
        ep = self.episodes[idx]
        obs = torch.from_numpy(ep.obs_vector.astype(np.float32))
        action = torch.tensor(ep.action_index, dtype=torch.long)
        reward = torch.tensor(ep.reward, dtype=torch.float32)
        done = torch.tensor(1.0, dtype=torch.float32)  # single-step episode
        return obs, action, reward, done


# ============================================================
# 3. Simple on-policy collector for single-step GRPO
# ============================================================


@dataclass
class LABBenchActionSpace:
    """
    Discrete action space for memory control.

    Example encoding:
        - k_choices: [0, 2, 4]  (how many entries to include)
        - write_choices: [0, 1] (0=no write, 1=write/update)

    Then |A| = len(k_choices) * len(write_choices).
    Action index i maps to:
        k_index = i // len(write_choices)
        w_index = i % len(write_choices)
    """

    k_choices: Sequence[int] = (0, 2, 4)
    write_choices: Sequence[int] = (0, 1)

    def num_actions(self) -> int:
        return len(self.k_choices) * len(self.write_choices)

    def decode(self, action_index: int) -> Tuple[int, bool]:
        """
        Map a discrete action index -> (k, wrote_memory_flag).
        """
        n_write = len(self.write_choices)
        k_idx = action_index // n_write
        w_idx = action_index % n_write
        k = self.k_choices[k_idx]
        wrote_memory_flag = bool(self.write_choices[w_idx])
        return k, wrote_memory_flag


class LABBenchOnPolicyCollector:
    """
    Lightweight on-policy data collector for LAB-Bench + memory.

    This class does NOT manage GRPO updates directly; instead, it:
      1. Samples LAB-Bench queries (input, target),
      2. Lets a policy choose an action index,
      3. Uses your answer_fn(...) to generate an answer,
      4. Computes the reward with memory penalties,
      5. Returns a list of LABBenchEpisode objects that you can wrap in
         LABBenchEpisodeDataset and feed into GRPOAgent.update_from_batch.
    """

    def __init__(
        self,
        *,
        labbench_inputs: Sequence[str],
        labbench_targets: Sequence[str],
        memory_retriever: Callable[[str, int], List[str]],
        state_encoder: Callable[[str, List[str]], np.ndarray],
        answer_fn: Callable[[str, List[str], bool], str],
        token_counter: Callable[[str], int],
        action_space: LABBenchActionSpace,
        reward_cfg: Optional[LABBenchRewardConfig] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """
        Args:
            labbench_inputs: Sequence of LAB-Bench question strings (x).
            labbench_targets: Sequence of correct answers (y) (same length as inputs).
            memory_retriever: Function (question, k) -> list of memory snippets.
            state_encoder: Function (question, memory_snippets) -> obs_vector (np.ndarray).
            answer_fn: Function (question, memory_snippets, wrote_memory_flag) -> model answer string.
            token_counter: Function text -> token count (used in reward).
            action_space: Discrete action space over (k, write_flag).
            reward_cfg: Reward configuration; defaults to LABBenchRewardConfig().
            rng: Optional numpy random generator for query sampling.
        """
        if len(labbench_inputs) != len(labbench_targets):
            raise ValueError("labbench_inputs and labbench_targets must have same length.")

        self.inputs = list(labbench_inputs)
        self.targets = list(labbench_targets)
        self.memory_retriever = memory_retriever
        self.state_encoder = state_encoder
        self.answer_fn = answer_fn
        self.token_counter = token_counter
        self.action_space = action_space
        self.reward_cfg = reward_cfg or LABBenchRewardConfig()
        self.rng = rng or np.random.default_rng()

    def sample_query_index(self) -> int:
        return int(self.rng.integers(low=0, high=len(self.inputs)))

    def collect_episodes(
        self,
        *,
        policy,
        num_episodes: int,
        device: Optional[torch.device] = None,
    ) -> List[LABBenchEpisode]:
        """
        Collect on-policy single-step episodes using the given policy.

        The `policy` is expected to implement:
            - policy.forward(obs_tensor[1, obs_dim]) -> logits
            or
            - policy.get_action_distribution(obs_tensor) -> Categorical,
        exactly like `MLPPolicy` in `grpo_pipeline.py`.
        """
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        episodes: List[LABBenchEpisode] = []

        for _ in range(num_episodes):
            idx = self.sample_query_index()
            question = self.inputs[idx]
            correct = self.targets[idx]

            # Temporary "empty memory" for state encoding; actual memory_k chosen after action.
            # For many encoders, you may want to encode with some default k_max and then
            # mask or subsample; here we simply re-encode per (question, chosen M_k).
            # We'll do the latter for clarity.

            # Use a dummy empty memory to build an initial obs for action selection.
            # If you want the policy to see retrieved memory content, move retrieval before
            # this step and encode that instead.
            dummy_memory: List[str] = []
            obs_vec = self.state_encoder(question, dummy_memory)
            obs_tensor = torch.from_numpy(obs_vec.astype(np.float32)).unsqueeze(0).to(device)

            # Sample action from policy
            with torch.no_grad():
                if hasattr(policy, "get_action_distribution"):
                    dist = policy.get_action_distribution(obs_tensor)
                    action_tensor = dist.sample()
                else:
                    logits = policy(obs_tensor)
                    dist = torch.distributions.Categorical(logits=logits)
                    action_tensor = dist.sample()

            action_index: int = int(action_tensor.item())
            k, wrote_memory_flag = self.action_space.decode(action_index)

            # Retrieve top-k memory entries based on the chosen action
            memory_entries = self.memory_retriever(question, k)

            # Re-encode state with the actual memory content
            obs_vec = self.state_encoder(question, memory_entries)

            # Call the user-provided answer function (e.g., Dynamic Cheatsheet pipeline)
            predicted_answer = self.answer_fn(question, memory_entries, wrote_memory_flag)

            # Compute LAB-Bench reward with memory + write penalties
            reward = compute_labbench_reward(
                question_with_choices=question,
                predicted_answer=predicted_answer,
                correct_answer=correct,
                memory_entries=memory_entries,
                wrote_memory=wrote_memory_flag,
                token_counter=self.token_counter,
                cfg=self.reward_cfg,
            )

            episodes.append(
                LABBenchEpisode(
                    question_with_choices=question,
                    correct_answer=correct,
                    predicted_answer=predicted_answer,
                    memory_entries=list(memory_entries),
                    wrote_memory=bool(wrote_memory_flag),
                    obs_vector=obs_vec,
                    action_index=action_index,
                    reward=reward,
                )
            )

        return episodes


__all__ = [
    "LABBenchRewardConfig",
    "compute_labbench_reward",
    "LABBenchEpisode",
    "LABBenchEpisodeDataset",
    "LABBenchActionSpace",
    "LABBenchOnPolicyCollector",
]

