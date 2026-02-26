# lab_models/run_sft_then_grpo.py

# ========== STAGE 1: SFT ==========
from labbench_sft import train_sft, SFTConfig

sft_config = SFTConfig(
    dataset_path="data/LABBench/LitQA2",
    embeddings_csv="embeddings/LABBench_LitQA2.csv",
    top_k_memory=3,
    num_epochs=5,
    checkpoint_path="checkpoints/sft_warmstart.pt"
)
train_sft(sft_config)

# ========== STAGE 2: GRPO ==========
from grpo_pipeline import MLPPolicy, ValueNetwork, GRPOAgent, GRPOConfig
import torch

# Load SFT checkpoint
ckpt = torch.load("checkpoints/sft_warmstart.pt")

# Initialize policy with SFT weights (or similar architecture)
# Note: SFT classifier predicts answer, GRPO policy predicts actions
# You may need to adapt the architecture or use SFT embeddings as initialization

policy = MLPPolicy(
    obs_dim=ckpt["input_dim"], 
    action_dim=6  # e.g., 3 k_choices × 2 write_choices
)
# Optionally initialize trunk from SFT model
# policy.trunk.load_state_dict(sft_model.net[:4].state_dict())

value_fn = ValueNetwork(obs_dim=ckpt["input_dim"])
agent = GRPOAgent(policy, value_fn, GRPOConfig())

# Continue with GRPO training loop as above...