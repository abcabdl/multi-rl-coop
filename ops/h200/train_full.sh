#!/usr/bin/env bash
# Full-parameter run (train/grpo_full.py) on two cards. h100: trainer (bf16 weights, fp32 AdamW in host RAM) and
# reference model on the first card; h200: trainer (fp32 master, 8-bit AdamW) on the first, reference on the second.
# The frozen-Base partner server (persistent) and the per-iteration policy server use the second card.
# usage: train_full.sh <model> <arm> <seed> <iterations> <lr> <sigma|sigma.json> <out>
source ops/h200/env.sh; source ops/h200/lib.sh
model=$1 arm=$2 seed=$3 iters=$4 lr=$5 sigma=$6 out=$7
BASE=${MODEL[$model]}
[ -f "$sigma" ] && sigma=$($PY -c "import json,sys; print(json.load(open('$sigma'))['$arm'])")
[ "$GPU_A" != "$GPU_B" ] || { say "needs two cards"; exit 2; }
[ -e $out/iterations.jsonl ] && { say "$out already has a run; full-parameter runs do not resume"; exit 2; }
mkdir -p $out
say "full FT $model $arm s$seed lr $lr sigma $sigma -> $iters (trainer gpu $GPU_A, serve gpu $GPU_B)"
serve_until $GPU_B $PORT $BASE $FULL_PARTNER_UTIL $out/partner_done $out/partner_serve_$(date +%s)
srv=$!
until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 5; kill -0 $srv 2>/dev/null || exit 1; done
CUDA_VISIBLE_DEVICES=$GPU_A,$GPU_B $PY -u -m train.grpo_full --arm $arm --seed $seed --iterations $iters --lr $lr \
  --sigma $sigma --model-path $BASE --partner-server http://127.0.0.1:$PORT --output $out \
  --serve-gpu $GPU_B --serve-port $((PORT + 1)) --serve-util $FULL_POLICY_UTIL --ref-device $FULL_REF_DEVICE \
  --optim $FULL_OPTIM \
  --max-turns-per-episode 3 --tis-cap 2.0 --sampler-gap-limit 0.3 > $out/train.log 2>&1
rc=$?
touch $out/partner_done; wait $srv
n=$(wc -l < $out/iterations.jsonl 2>/dev/null || echo 0)
say "end full $arm iterations=$n/$iters rc=$rc"
[ $rc -eq 0 ] && [ "$n" -eq "$iters" ]
