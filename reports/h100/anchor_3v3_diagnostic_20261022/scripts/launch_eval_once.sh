#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fudan/zhangrunzhe/multi-rl-coop
ROOT=/data/fd/zhangrunzhe/h100_results/anchor_diagnostic_s11_s12_20261022
export HOST_PROFILE=h100 JOB_NAME=bounded_3v3_dev JOB_GPUS=5 JOB_PORT=21450
unset DOSE_FOCAL_T DOSE_PROMPT_SUFFIX DOSE_PROMPT_SUFFIX_FILE PARTNER_SERVER
source ops/h200/env.sh
HF_HUB_OFFLINE=1 "$PY" /workspace/fudan/zhangrunzhe/anchor_diagnostic_s11_s12_20261022/preflight_eval.py
set -o noclobber
printf '%s\n' "$(date -u +%FT%TZ)" > "$ROOT/eval.started"
set +o noclobber
exec > "$ROOT/eval.launch.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$ROOT/job.exit"; date -u +%FT%TZ > "$ROOT/eval.finished"' EXIT
bash ops/h200/eval_dev.sh qwen8b "$ROOT/eval" LHRSWDK \
  base=BASE base_b=BASE \
  gpu5_s10=/data/fd/zhangrunzhe/imported/gpu5_team20_s10/checkpoints/it0020 \
  gpu5_s11=/data/fd/zhangrunzhe/imported/gpu5_team20_s11/checkpoints/it0020 \
  gpu5_s12=/data/fd/zhangrunzhe/imported/gpu5_team20_s12/checkpoints/it0020 \
  h100_s10=/data/fd/zhangrunzhe/h100_results/qwen8b/runs/team_c0_s10/checkpoints/it0020 \
  h100_s11=/data/fd/zhangrunzhe/h100_results/qwen8b/runs/bounded_team_c0_s11_20261022/checkpoints/it0020 \
  h100_s12=/data/fd/zhangrunzhe/h100_results/qwen8b/runs/bounded_team_c0_s12_20261022/checkpoints/it0020
