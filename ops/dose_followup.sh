#!/usr/bin/env bash
# Dose run follow-up (reports/P4_DOSE_RUN_20261005.md §后续): waits for ops/dose_chain.sh, then
#   1. eval_ext: skill decomposition (S), warehouse packaging (W), defector partner (D) for Base/RL seed 10,
#      and the full LHRSWD panel for the three SFT adapters;
#   2. replication seeds 11 and 12: Own/Team c0, 20 steps (pre-specified endpoint it20, it10 kept);
#   3. eval_rep: full LHRSWD panel for the replication endpoints plus Base.
set -uo pipefail
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
PY=$R/.venv/bin/python
BASE=$R/models/qwen3-8b-b968826
cd $R/v2
ROOT=results/dose_run_20261005
SFT=results/phase3a_r2
TRAIN_ARGS="--lr 5e-5 --max-turns-per-episode 3 --tis-cap 2.0 --sampler-gap-limit 0.3"
declare -A SIGMA=([own_c0]=4.13 [team_c0]=6.54)
log() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/followup.log; }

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
O=$ROOT/own_c0_s10/checkpoints; T=$ROOT/team_c0_s10/checkpoints

log "followup waiting for dose_chain (pid $$)"
while pgrep -f "ops/dose_chain.sh" > /dev/null; do sleep 60; done
grep -q "chain complete" $ROOT/chain.log || { log "FAILED: dose_chain did not complete"; exit 1; }

S=$ROOT/eval_ext; mkdir -p $S; log "eval_ext"
eval_window $S 0 19970 "$EV --blocks SWD --output $S/gpu0 base=BASE own20=$O/it0020 own40=$O/it0040 && $EV --blocks LHRSWD --output $S/gpu0_sft sft0=$SFT/sft_s0 sft2=$SFT/sft_s2"
eval_window $S 1 19971 "$EV --blocks SWD --output $S/gpu1 base_b=BASE team20=$T/it0020 team40=$T/it0040 && $EV --blocks LHRSWD --output $S/gpu1_sft sft1=$SFT/sft_s1"
wait_handoffs $S 2
log "eval_ext done: $(ls $S/gpu*/*_summary.json | wc -l) summaries"

port=19972
for seed in 11 12; do
  for arm in own_c0 team_c0; do
    train_chunk $arm $seed 20 $port; port=$((port + 1))
  done
done

S=$ROOT/eval_rep; mkdir -p $S; log "eval_rep"
eval_window $S 0 19980 "$EV --blocks LHRSWD --output $S/gpu0 base=BASE own20_s11=$ROOT/own_c0_s11/checkpoints/it0020 own20_s12=$ROOT/own_c0_s12/checkpoints/it0020"
eval_window $S 1 19981 "$EV --blocks LHRSWD --output $S/gpu1 base_b=BASE team20_s11=$ROOT/team_c0_s11/checkpoints/it0020 team20_s12=$ROOT/team_c0_s12/checkpoints/it0020"
wait_handoffs $S 2
log "eval_rep done: $(ls $S/gpu*/*_summary.json | wc -l) summaries"
log "followup complete"
