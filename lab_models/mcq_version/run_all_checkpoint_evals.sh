#!/bin/bash
# Evaluate all SFT checkpoints: default, DC-RS, VMG × LitQA2, DbQA, ProtocolQA, SeqQA, CloningScenarios
# Letter-only prompt, exact match. Full set if <100, else 100 with seed 42.
#
# Checkpoints: checkpoints_mcq_{mode}_{task}_qwen2.5-7b-instruct
# Adjust CHECKPOINT_ROOT if your checkpoints are elsewhere (e.g. ./checkpoints or absolute path)

set -e
cd "$(dirname "$0")/../.."
REPO_ROOT="$(pwd)"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$REPO_ROOT}"
DATA_ROOT="$REPO_ROOT/data"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/checkpoint_mcq}"

TASKS=(LitQA2 DbQA ProtocolQA SeqQA CloningScenarios)

# Default eval files
DEFAULT_EVAL=(
  "$DATA_ROOT/sft_eval_LitQA2.json"
  "$DATA_ROOT/sft_eval_DbQA.json"
  "$DATA_ROOT/sft_eval_ProtocolQA.json"
  "$DATA_ROOT/sft_eval_SeqQA.json"
  "$DATA_ROOT/sft_eval_CloningScenarios.json"
)

# DC-RS eval files
DC_RS_EVAL=(
  "$DATA_ROOT/sft_eval_LitQA2_dc_rs.json"
  "$DATA_ROOT/sft_eval_DbQA_dc_rs.json"
  "$DATA_ROOT/sft_eval_ProtocolQA_dc_rs.json"
  "$DATA_ROOT/sft_eval_SeqQA_dc_rs.json"
  "$DATA_ROOT/sft_eval_CloningScenarios_dc_rs.json"
)

# VMG eval files
VMG_EVAL=(
  "$DATA_ROOT/sft_eval_LitQA2_vmg_global.json"
  "$DATA_ROOT/sft_eval_DbQA_vmg_global.json"
  "$DATA_ROOT/sft_eval_ProtocolQA_vmg_global.json"
  "$DATA_ROOT/sft_eval_SeqQA_vmg_global.json"
  "$DATA_ROOT/sft_eval_CloningScenarios_vmg_global.json"
)

run_eval() {
  local mode=$1
  local task=$2
  local ckpt="$CHECKPOINT_ROOT/checkpoints_mcq_${mode}_${task}_qwen2.5-7b-instruct"
  local eval_files=("${@:3}")

  if [[ ! -d "$ckpt" ]]; then
    echo "SKIP (checkpoint not found): $ckpt"
    return 0
  fi

  echo ""
  echo "=== $mode / $task ==="
  python lab_models/mcq_version/eval_checkpoint_mcq.py \
    --checkpoint "$ckpt" \
    --eval-data "${eval_files[@]}" \
    --output-dir "$OUT_DIR"
}

echo "Checkpoint root: $CHECKPOINT_ROOT"
echo "Output dir: $OUT_DIR"

for task in "${TASKS[@]}"; do
  run_eval "default" "$task" "${DEFAULT_EVAL[@]}"
done

for task in "${TASKS[@]}"; do
  run_eval "dc_rs" "$task" "${DC_RS_EVAL[@]}"
done

for task in "${TASKS[@]}"; do
  run_eval "vmg" "$task" "${VMG_EVAL[@]}"
done

echo ""
echo "Done. Results in $OUT_DIR"
