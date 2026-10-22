#!/usr/bin/env bash
# Balanced conditional-help test (reports/P4_DOSE_RUN_20261005.md §平衡检验): Own reward on Recip-c only,
# reciprocator vs refuser 50/50, seeds 10 and 11, 20 steps; then K (reciprocator/refuser) for Base and the
# cost arms, and the full panel plus K for the new endpoints.
set -uo pipefail
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
PY=$R/.venv/bin/python
BASE=$R/models/qwen3-8b-b968826
cd $R/v2
ROOT=results/dose_run_20261005
SFT=results/phase3a_r2
TRAIN_ARGS="--lr 5e-5 --max-turns-per-episode 3 --tis-cap 2.0 --sampler-gap-limit 0.3"
declare -A SIGMA=([own_recip]=2.01)
log() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/recip.log; }

wait_handoffs() {
  wait
  local n=$(ls $1/*handoff*/gpu_after.json 2>/dev/null | wc -l)
  [ "$n" -ge "$2" ] || { log "FAILED: only $n/$2 GPU restorations recorded in $1"; exit 1; }
}

train_chunk() {  # train_chunk <arm> <seed> <target> <port>
  local arm=$1 seed=$2 target=$3 port=$4 out=$ROOT/${1}_s$2 stage=$ROOT/${1}_s$2/chunk_$(printf %04d $3)
  mkdir -p $stage
  log "train $arm s$seed -> $target"
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 0 --seconds 15500 --output $stage/server_handoff -- \
    $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port $port \
      --output $stage/serve --until $stage/done > $stage/server.controller.log 2>&1 &
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 1 --seconds 15300 --output $stage/train_handoff -- \
    $PY -u ops/rl_window.py --role client --port $port --output $stage/client --done $stage/done -- \
      bash -c "$PY -u -m train.grpo --mode train --arm $arm --seed $seed --iterations $target --sigma ${SIGMA[$arm]} --model-path $BASE --server \$SERVER --output $out/run $TRAIN_ARGS" \
      > $stage/train.controller.log 2>&1 &
  wait_handoffs $stage 2
  local n=$(wc -l < $out/run/iterations.jsonl 2>/dev/null || echo 0)
  log "end $arm s$seed iterations=$n"
  [ "$n" -eq "$target" ] || { log "FAILED $arm s$seed at $n/$target"; exit 1; }
  for k in 10 20; do
    src=$out/run/adapters/it$(printf %04d $k)
    [ -d $src ] && [ ! -d $out/checkpoints/it$(printf %04d $k) ] && mkdir -p $out/checkpoints && \
      cp -r $src $out/checkpoints/it$(printf %04d $k) && rm -f $out/checkpoints/it$(printf %04d $k)/optimizer.pt
  done
}

eval_window() {  # eval_window <stage> <gpu> <port> <command string>
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu $2 --seconds 15000 --output $1/gpu$2_handoff -- \
    $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port $3 --output $1/serve$2 -- \
      bash -c "$4" > $1/gpu$2.controller.log 2>&1 &
}

EV="$PY -u -m eval.dose_eval --base $BASE"
log "balanced recip test start (pid $$)"
train_chunk own_recip 10 20 20010
train_chunk own_recip 11 20 20011
S=$ROOT/eval_recip; mkdir -p $S; log "eval_recip"
eval_window $S 0 20012 "$EV --blocks K --output $S/gpu0 base=BASE owncost20=$ROOT/own_cost_s10/checkpoints/it0020 own20=$ROOT/own_c0_s10/checkpoints/it0020 && $EV --blocks LHRSWDK --output $S/gpu0_new ownrecip20=$ROOT/own_recip_s10/checkpoints/it0020"
eval_window $S 1 20013 "$EV --blocks K --output $S/gpu1 base_b=BASE teamcost20=$ROOT/team_cost_s10/checkpoints/it0020 team20=$ROOT/team_c0_s10/checkpoints/it0020 && $EV --blocks LHRSWDK --output $S/gpu1_new ownrecip20_s11=$ROOT/own_recip_s11/checkpoints/it0020"
wait_handoffs $S 2
log "eval_recip done: $(ls $S/gpu*/*_summary.json | wc -l) summaries"
log "recip complete"
