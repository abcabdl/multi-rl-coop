#!/usr/bin/env bash
# Base audit (G3 procedure, P3_SFT_G3.md): 16 groups x 8 rollouts from Base, both rewards -> within-group sigma.
# usage: audit.sh <model> <out> <task...>      (tasks: c0 cost)
source ops/h200/env.sh; source ops/h200/lib.sh
model=$1 out=$2; shift 2
BASE=${MODEL[$model]}
mkdir -p $out
for task in "$@"; do
  [ -f $out/audit_$task.json ] && continue
  say "audit $model $task"
  serve_run $(serve_cards $model) $PORT $BASE $SOLO_UTIL $out/serve_${task}_$(date +%s) -- \
    bash -c "$PY -u -m train.grpo --mode audit --task $task --model-path $BASE --server \$SERVER --output $out" || exit 1
done
$PY -m analysis.h200_gates sigma $out
