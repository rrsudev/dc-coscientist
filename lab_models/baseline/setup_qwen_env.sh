#!/usr/bin/env bash
set -e

# Create and activate venv
python3 -m venv .qwen_venv
source .qwen_venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies (baseline + eval with semantic matching)
pip install "transformers>=4.40" accelerate einops sentencepiece sentence-transformers datasets

echo "Environment ready. To use it, run:"
echo "  source .qwen_venv/bin/activate"