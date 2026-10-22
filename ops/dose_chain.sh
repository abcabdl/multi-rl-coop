#!/usr/bin/env bash
# Dose run (reports/P4_DOSE_RUN_20261005.md): c0 Own/Team from Base at lr 5e-5 with TIS, 40 iterations in
# two 20-iteration chunks per arm (interleaved), evaluation after each round of chunks. Run from v2/ on GPU5.
set -uo pipefail
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
PY=$R/.venv/bin/python
BASE=$R/models/qwen3-8b-b968826
cd $R/v2
ROOT=results/dose_run_20261005
SEED=10
TRAIN_ARGS="--lr 5e-5 --max-turns-per-episode 3 --tis-cap 2.0 --sampler-gap-limit 0.3"
declare -A SIGMA=([own_c0]=4.13 [team_c0]=6.54)
mkdir -p $ROOT
log() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/chain.log; }

wait_handoffs() {  # wait_handoffs <dir> <count>: wait for both window controllers, then require restoration evidence
  wait
  local n=$(ls $1/*handoff*/gpu_after.json 2>/dev/null | wc -l)
  [ "$n" -ge "$2" ] || { log "FAILED: only $n/$2 GPU restorations recorded in $1"; exit 1; }
}

train_chunk() {  # train_chunk <arm> <target> <port>
  local arm=$1 target=$2 port=$3 out=$ROOT/${1}_s$SEED stage=$ROOT/${1}_s$SEED/chunk_$(printf %04d $2)
  mkdir -p $stage
  rm -f $stage/done
  log "train $arm -> $target"
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 0 --seconds 15500 --output $stage/server_handoff -- \
    $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port $port \
      --output $stage/serve --until $stage/done > $stage/server.controller.log 2>&1 &
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 1 --seconds 15300 --output $stage/train_handoff -- \
    $PY -u ops/rl_window.py --role client --port $port --output $stage/client --done $stage/done -- \
      bash -c "$PY -u -m train.grpo --mode train --arm $arm --seed $SEED --iterations $target --sigma ${SIGMA[$arm]} --model-path $BASE --server \$SERVER --output $out/run $TRAIN_ARGS" \
      > $stage/train.controller.log 2>&1 &
  wait_handoffs $stage 2
  local n=$(wc -l < $out/run/iterations.jsonl 2>/dev/null || echo 0)
  log "end $arm iterations=$n"
  [ "$n" -eq "$target" ] || { log "FAILED $arm at $n/$target"; exit 1; }
  # keep the evaluated checkpoints out of the trainer's rolling cleanup
  for k in 10 20 30 40; do
    src=$out/run/adapters/it$(printf %04d $k)
    [ -d $src ] && [ ! -d $out/checkpoints/it$(printf %04d $k) ] && mkdir -p $out/checkpoints && \
      cp -r $src $out/checkpoints/it$(printf %04d $k) && rm -f $out/checkpoints/it$(printf %04d $k)/optimizer.pt
  done
}

eval_round() {  # eval_round <tag> <gpu0 endpoints> <gpu1 endpoints>
  local stage=$ROOT/eval_$1
  mkdir -p $stage
  log "eval $1"
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 0 --seconds 15000 --output $stage/gpu0_handoff -- \
    $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port 19960 --output $stage/serve0 -- \
      $PY -u -m eval.dose_eval --base $BASE --output $stage/gpu0 $2 > $stage/gpu0.controller.log 2>&1 &
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 1 --seconds 15000 --output $stage/gpu1_handoff -- \
    $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port 19961 --output $stage/serve1 -- \
      $PY -u -m eval.dose_eval --base $BASE --output $stage/gpu1 $3 > $stage/gpu1.controller.log 2>&1 &
  wait_handoffs $stage 2
  log "eval $1 done: $(ls $stage/gpu*/*_summary.json 2>/dev/null | wc -l) endpoint summaries"
}

O=$ROOT/own_c0_s$SEED/checkpoints; T=$ROOT/team_c0_s$SEED/checkpoints
log "chain start pid $$"
train_chunk own_c0 20 19950
train_chunk team_c0 20 19951
eval_round r1 "base=BASE own10=$O/it0010 own20=$O/it0020" "base_b=BASE team10=$T/it0010 team20=$T/it0020"
train_chunk own_c0 40 19952
train_chunk team_c0 40 19953
eval_round r2 "base=BASE own30=$O/it0030 own40=$O/it0040" "base_b=BASE team30=$T/it0030 team40=$T/it0040"
log "chain complete"
