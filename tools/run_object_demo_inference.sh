#!/usr/bin/env bash
set -euo pipefail

SCENE_ROOT="${OBJECT_SCENE_ROOT:-/data2/object_demo_scene}"
PRED_ROOT="${OBJECT_PRED_ROOT:-/data2/eval_preds/object_ganda_tb}"
LOG_PATH="${OBJECT_LOG_PATH:-/data2/object_ganda_infer.log}"
VALIDATION_SEED="${OBJECT_VALIDATION_SEED:-42}"

mkdir -p "$(dirname "$LOG_PATH")" "$PRED_ROOT"
exec >"$LOG_PATH" 2>&1

cd /workspace
export PYTHONPATH=/workspace:/workspace/thirdparty/3DGRUT-ArtiFixer

python -m model_training.infer_benchmark \
  --model_id /model14b \
  --checkpoint_dir /data2/outputs/train14b_trackb/checkpoints/checkpoint_6000 \
  --scene_dir "$SCENE_ROOT" \
  --pred_dir "$PRED_ROOT" \
  --num_neighbors 6 \
  --num_frames 17 \
  --num_inference_steps 50 \
  --validation_seed "$VALIDATION_SEED" \
  --dataset_scaling_factor 1.0 \
  --overwrite
