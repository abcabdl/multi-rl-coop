#!/usr/bin/env bash
# Sealed-split evaluation (eval/confirm_eval.py) at CONFIRM_SEED_OFFSET (env.sh: 2000 -> 92000-92315).
# usage: eval_confirm.sh <model> <out> NAME=BASE|NAME=<adapter dir>[:BLOCKS] ...
source ops/h200/env.sh; source ops/h200/lib.sh
model=$1 out=$2; shift 2
BASE=${MODEL[$model]}
say "confirm $model offset $CONFIRM_SEED_OFFSET $*"
serve_run $(serve_cards $model) $PORT $BASE $SOLO_UTIL $out/serve_$(date +%s) --lora -- \
  $PY -u -m eval.confirm_eval --base $BASE --output $out "$@"
