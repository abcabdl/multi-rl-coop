#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/fd/zhangrunzhe/h100_results/anchor_diagnostic_s11_s12_20261022
HELPER=/workspace/fudan/zhangrunzhe/anchor_diagnostic_s11_s12_20261022
set -o noclobber
date -u +%FT%TZ > "$ROOT/after_training.started"
set +o noclobber
exec > "$ROOT/after_training.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$ROOT/after_training.exit"' EXIT
while [ ! -f "$ROOT/s11.continue.exit" ] || [ ! -f "$ROOT/s12.continue.exit" ]; do
  sleep 30
done
[ "$(cat "$ROOT/s11.continue.exit")" = 0 ]
[ "$(cat "$ROOT/s12.continue.exit")" = 0 ]
bash "$HELPER/launch_eval_once.sh"
/data/fd/zhangrunzhe/.venv/bin/python "$HELPER/analyze.py"
