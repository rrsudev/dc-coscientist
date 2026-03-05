"""
GRPO training script for LAB-Bench LitQA2.

This script trains a policy to decide:
- k: how many memory entries to retrieve (0, 2, or 4)
- write: whether to write/update memory

Uses the same model setup as labbench_sft.py for consistency.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from grpo_pipeline import MLPPolicy, ValueNetwork, GRPOAgent, GRPOConfig, GRPOTrainer
from labbench_grpo_adapter import (
    LABBenchOnPolicyCollector, 
    LABBenchActionSpace,
    LABBenchEpisodeDataset
)
from labbench_litqa2_components import (
    LitQA2EmbeddingMemory, 
    make_litqa2_state_encoder,
    make_litqa2_answer_fn,
)
from labbench_sft import SFTConfig
from datasets import load_from_disk
from torch.utils.data import DataLoader


def run_grpo_training(
    config: SFTConfig,
    model_name: str = "ollama/deepseek-r1:7b",
    num_epochs: int = 10,
    num_episodes: int = 100,
):
    """
    Run GRPO training for LAB-Bench LitQA2.
    
    Args:
        config: SFTConfig with dataset/embedding paths and hidden_dim.
        model_name: LLM model name for the answer function.
        num_epochs: Number of outer training epochs.
        num_episodes: Number of episodes to collect per epoch.
    """
    # Load data
    dataset = load_from_disk(config.dataset_path)
    memory_bank = LitQA2EmbeddingMemory.from_csv(config.embeddings_csv)

    # Setup
    action_space = LABBenchActionSpace(k_choices=(0, 2, 4), write_choices=(0, 1))
    state_encoder = make_litqa2_state_encoder(memory_bank)

    # Derive obs_dim dynamically from the state encoder (same as SFT)
    sample_state = state_encoder(dataset["input"][0], [])
    obs_dim = sample_state.shape[0]  # 2 * embedding_dim + 1
    print(f"Observation dimension: {obs_dim} (embedding_dim={memory_bank.dim})")
    print(f"Using model: {model_name}")

    # Create the answer function using Dynamic Cheatsheet
    answer_fn = make_litqa2_answer_fn(
        model_name=model_name,
        generator_prompt_path="prompts/generator_prompt.txt",
        cheatsheet_prompt_path="prompts/curator_prompt_for_dc_cumulative.txt",
    )

    # Initialize policy (same hidden_dim as SFT)
    policy = MLPPolicy(
        obs_dim=obs_dim,
        action_dim=action_space.num_actions(),
        hidden_sizes=(config.hidden_dim, config.hidden_dim),
    )
    value_fn = ValueNetwork(
        obs_dim=obs_dim,
        hidden_sizes=(config.hidden_dim, config.hidden_dim),
    )
    agent = GRPOAgent(policy, value_fn, GRPOConfig(lr=3e-4))

    # Collector for on-policy episodes
    collector = LABBenchOnPolicyCollector(
        labbench_inputs=dataset["input"],
        labbench_targets=dataset["target"],
        memory_retriever=memory_bank.retrieve_top_k,
        state_encoder=state_encoder,
        answer_fn=answer_fn,
        token_counter=lambda x: len(x.split()),
        action_space=action_space,
    )

    # Training loop
    for epoch in range(num_epochs):
        episodes = collector.collect_episodes(policy=policy, num_episodes=num_episodes)
        episode_dataset = LABBenchEpisodeDataset(episodes)
        loader = DataLoader(episode_dataset, batch_size=32, shuffle=True)

        trainer = GRPOTrainer(agent, loader)
        logs = trainer.train(num_epochs=1)
        print(f"Epoch {epoch}: {logs[-1]}")

    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRPO training for LAB-Bench LitQA2")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="data/LABBench/LitQA2",
        help="Path to the LitQA2 dataset.",
    )
    parser.add_argument(
        "--embeddings_csv",
        type=str,
        default="embeddings/LABBench_LitQA2.csv",
        help="Path to the embeddings CSV.",
    )
    parser.add_argument(
        "--top_k_memory",
        type=int,
        default=3,
        help="Number of memory entries to retrieve.",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=512,
        help="Hidden dimension for policy/value networks.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="ollama/deepseek-r1:7b",
        help="LLM model name (e.g., ollama/deepseek-r1:7b, moonshot/kimi-latest-128k).",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=10,
        help="Number of outer training epochs.",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=100,
        help="Number of episodes to collect per epoch.",
    )

    args = parser.parse_args()

    cfg = SFTConfig(
        dataset_path=args.dataset_path,
        embeddings_csv=args.embeddings_csv,
        top_k_memory=args.top_k_memory,
        hidden_dim=args.hidden_dim,
    )

    run_grpo_training(
        cfg,
        model_name=args.model_name,
        num_epochs=args.num_epochs,
        num_episodes=args.num_episodes,
    )