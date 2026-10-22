#!/usr/bin/env bash
# K completion + signal-ratio sweep (reports/P4_DOSE_RUN_20261005.md §比例扫描). Earlier: balanced conditional-help test (reports/P4_DOSE_RUN_20261005.md §平衡检验): Own reward on Recip-c only,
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
declare -A SIGMA=([own_recip]=2.01 [own_recip33]=2.01 [own_recip17]=2.01)
log() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/sweep.log; }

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
SFT=results/phase3a_r2
log "sweep start (pid $$)"
S=$ROOT/eval_kfill; mkdir -p $S; A=$ROOT/eval_api; mkdir -p $A; log "eval_kfill on gpu1 + api serve window on gpu0"
# GPU0: serve Base with LoRA for the dev-side unseen-LLM transfer eval (eval/dose_api_eval.py via SSH tunnel);
# the dev client touches $A/done when finished. GPU1: all K-fill endpoints.
nohup $PY -u ops/gpu5_with_occupiers.py --gpu 0 --seconds 15000 --output $A/gpu0_handoff -- \
  $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port 20040 --output $A/serve --until $A/done \
  > $A/gpu0.controller.log 2>&1 &
eval_window $S 1 20021 "$EV --blocks K --output $S/gpu1 base_b=BASE own20_s11=$ROOT/own_c0_s11/checkpoints/it0020 own20_s12=$ROOT/own_c0_s12/checkpoints/it0020 own40=$ROOT/own_c0_s10/checkpoints/it0040 team20_s11=$ROOT/team_c0_s11/checkpoints/it0020 team20_s12=$ROOT/team_c0_s12/checkpoints/it0020 team40=$ROOT/team_c0_s10/checkpoints/it0040 sft0=$SFT/sft_s0 sft1=$SFT/sft_s1 sft2=$SFT/sft_s2"
wait_handoffs $S 1
[ -f $A/gpu0_handoff/gpu_after.json ] || { log "FAILED: api window did not restore gpu0"; exit 1; }
log "eval_kfill done: $(ls $S/gpu*/*_summary.json | wc -l) summaries; api window closed"
port=20022
for arm in own_recip33 own_recip17; do
  for seed in 10 11; do
    train_chunk $arm $seed 20 $port; port=$((port + 1))
  done
done
S=$ROOT/eval_sweep; mkdir -p $S; log "eval_sweep"
eval_window $S 0 20030 "$EV --blocks LHRSWDK --output $S/gpu0 base=BASE ownrecip33_s10=$ROOT/own_recip33_s10/checkpoints/it0020 ownrecip17_s10=$ROOT/own_recip17_s10/checkpoints/it0020"
eval_window $S 1 20031 "$EV --blocks LHRSWDK --output $S/gpu1 base_b=BASE ownrecip33_s11=$ROOT/own_recip33_s11/checkpoints/it0020 ownrecip17_s11=$ROOT/own_recip17_s11/checkpoints/it0020"
wait_handoffs $S 2
log "eval_sweep done: $(ls $S/gpu*/*_summary.json | wc -l) summaries"
log "sweep complete"
