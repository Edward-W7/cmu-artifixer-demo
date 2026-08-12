#!/usr/bin/env bash
set -euo pipefail

LOG_PATH="${CMU_SFM_LOG:-/data2/cmu_drone/sfm.log}"
exec >"$LOG_PATH" 2>&1

cd /data2/cmu_drone
python3 run_colmap_sfm.py \
  --image_dir frames \
  --work_dir sfm_out \
  --num_threads "${CMU_SFM_THREADS:-8}" \
  --blas_threads 1
