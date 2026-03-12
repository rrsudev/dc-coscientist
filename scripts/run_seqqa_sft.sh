#!/usr/bin/env bash
# Generate SFT data for SeqQA (baseline, DC-RS, VMG)
# Uses Modal backend with Qwen2.5-32B-Instruct by default.
# Deploy first: cd lab_models && modal deploy modal_inference.py

set -e

# Baseline (single-turn teacher)
python lab_models/run_generate_sft_data.py --mode baseline \
  --dataset_path data/LABBench/SeqQA \
  --embeddings_csv embeddings/curriculum_SeqQA.csv \
  --output data/sft_train_SeqQA.json \
  --eval_output data/sft_eval_SeqQA.json \
  --backend modal \
  --domain SeqQA \
  --cache_path data/teacher_cache_SeqQA.json \
  --max_examples 100

# DC-RS (Dynamic Cheatsheet Retrieval-Synthesis)
python lab_models/run_generate_sft_data.py --mode dc_rs \
  --dataset_path data/LABBench/SeqQA \
  --embeddings_csv embeddings/curriculum_SeqQA.csv \
  --output data/sft_train_SeqQA_dc_rs.json \
  --eval_output data/sft_eval_SeqQA_dc_rs.json \
  --backend modal \
  --domain SeqQA \
  --cache_path data/teacher_cache_SeqQA_dc_rs.json \
  --max_examples 100

# VMG (Verification-Gated Memory)
python lab_models/run_generate_sft_data.py --mode vmg \
  --dataset_path data/LABBench/SeqQA \
  --embeddings_csv embeddings/curriculum_SeqQA.csv \
  --output data/sft_train_SeqQA_vmg.json \
  --eval_output data/sft_eval_SeqQA_vmg.json \
  --backend modal \
  --domain SeqQA \
  --cache_path data/teacher_cache_SeqQA_vmg.json \
  --max_examples 100
