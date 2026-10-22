#!/usr/bin/env bash
# LoRA RL run, same trainer and contract as every GPU5 run (train/grpo.py, TRAIN_ARGS in env.sh).
# One card (8B): vLLM and trainer share it; rollout and update never overlap within an iteration.
# Several cards (32B): vLLM on the first SERVE_TP cards, trainer on the rest (device_map=auto if > 1).
# Resumes from the run's own log (contract-checked).
# usage: train_lora.sh <model> <arm> <seed> <iterations> <sigma|sigma.json> <out> [extra train.grpo args]
source ops/h200/env.sh; source ops/h200/lib.sh
model=$1 arm=$2 seed=$3 iters=$4 sigma=$5 out=$6; shift 6
BASE=${MODEL[$model]}
[ -f "$sigma" ] && sigma=$($PY -c "import json,sys; print(json.load(open('$sigma'))['$arm'])")
stage=$out/chunk_$(printf %04d $iters)_$(date +%s); mkdir -p $stage
SRV=$(serve_cards $model) TRN=$(train_cards $model) extra=
if [ ${#GPUS[@]} -eq 1 ]; then util=${SHARED_UTIL[$model]}; else util=$SOLO_UTIL; fi
[[ $TRN == *,* ]] && extra="--device-map auto"
say "train $model $arm s$seed -> $iters (sigma $sigma, vLLM gpus $SRV util $util, trainer gpus $TRN)"
serve_until $SRV $PORT $BASE $util $stage/done $stage/serve --lora
srv=$!
CUDA_VISIBLE_DEVICES=$TRN $PY -u ops/rl_window.py --role client --port $PORT --output $stage/client --done $stage/done -- \
  bash -c "$PY -u -m train.grpo --mode train --arm $arm --seed $seed --iterations $iters --sigma $sigma --model-path $BASE --server \$SERVER --output $out/run $TRAIN_ARGS $extra $*"
rc=$?
wait $srv
keep_checkpoints $out
n=$(wc -l < $out/run/iterations.jsonl 2>/dev/null || echo 0)
say "end $arm s$seed iterations=$n/$iters rc=$rc"
[ $rc -eq 0 ] && [ "$n" -eq "$iters" ]
