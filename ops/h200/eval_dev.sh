#!/usr/bin/env bash
# Development panel (eval/dose_eval.py, same states and decoding as GPU5) for LoRA endpoints on one card.
# usage: eval_dev.sh <model> <out> <blocks> NAME=BASE|NAME=<adapter dir> ...
source ops/h200/env.sh; source ops/h200/lib.sh
model=$1 out=$2 blocks=$3; shift 3
BASE=${MODEL[$model]}
say "dev eval $model [$blocks] $*"
serve_run $(serve_cards $model) $PORT $BASE $SOLO_UTIL $out/serve_$(date +%s) --lora -- \
  $PY -u -m eval.dose_eval --base $BASE --blocks $blocks --output $out "$@"
