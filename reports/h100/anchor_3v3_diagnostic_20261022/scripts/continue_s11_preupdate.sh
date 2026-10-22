#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fudan/zhangrunzhe/multi-rl-coop
ROOT=/data/fd/zhangrunzhe/h100_results/anchor_diagnostic_s11_s12_20261022
set -o noclobber
printf '%s\n' "$(date -u +%FT%TZ)" > "$ROOT/s11.continue_started"
set +o noclobber
exec > "$ROOT/s11.continue.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$ROOT/s11.continue.exit"; date -u +%FT%TZ > "$ROOT/s11.continue.finished"' EXIT
export HOST_PROFILE=h100 JOB_NAME=bounded_team_c0_s11 JOB_GPUS=4 JOB_PORT=21410
unset DOSE_FOCAL_T DOSE_PROMPT_SUFFIX DOSE_PROMPT_SUFFIX_FILE PARTNER_SERVER
bash ops/h200/train_lora.sh qwen8b team_c0 11 20 6.54 /data/fd/zhangrunzhe/h100_results/qwen8b/runs/bounded_team_c0_s11_20261022
