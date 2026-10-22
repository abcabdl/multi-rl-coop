#!/usr/bin/env bash
# Review-response runs (reports/P4_DOSE_RUN_20261005.md §审稿意见), queued after dose_masked.sh and before the
# sealed confirmation: greedy decoding, partner-assessment prompt, mimo with more episodes, GRPO normalisation.
# Layout as before:
# same layout as the sweep: Reciprocity-share sweep with a shared GPU0 (reports/P4_DOSE_RUN_20261005.md §比例扫描):
# vLLM on the full GPU1, trainer on GPU0 next to another user's ~6 GB (wrapper --residual-mib 7000),
# micro-batch 1 to fit ~17.5 GB (same loss; only gradient accumulation chunking changes).
set -uo pipefail
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
PY=$R/.venv/bin/python
BASE=$R/models/qwen3-8b-b968826
cd $R/v2
ROOT=results/dose_run_20261005
SFT=results/phase3a_r2
TRAIN_ARGS="--lr 5e-5 --max-turns-per-episode 3 --tis-cap 2.0 --sampler-gap-limit 0.3 --micro 1"
declare -A SIGMA=([own_c0g]=1 [team_c0g]=1)  # unused by per-group normalisation
log() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/review.log; }

wait_handoffs() {
  wait
  local n=$(ls $1/*handoff*/gpu_after.json 2>/dev/null | wc -l)
  [ "$n" -ge "$2" ] || { log "FAILED: only $n/$2 GPU restorations recorded in $1"; exit 1; }
}

train_chunk() {  # train_chunk <arm> <seed> <target> <port>
  local arm=$1 seed=$2 target=$3 port=$4 out=$ROOT/${1}_s$2 stage=$ROOT/${1}_s$2/chunk_$(printf %04d $3)
  mkdir -p $stage
  log "train $arm s$seed -> $target"
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 1 --seconds 17200 --output $stage/server_handoff -- \
    $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port $port \
      --output $stage/serve --until $stage/done > $stage/server.controller.log 2>&1 &
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup $PY -u ops/gpu5_with_occupiers.py --gpu 0 --residual-mib 7000 --seconds 17000 --output $stage/train_handoff -- \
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
EP="base=BASE sft0=$SFT/sft_s0 sft1=$SFT/sft_s1 sft2=$SFT/sft_s2 own_s10=$ROOT/own_c0_s10/checkpoints/it0020 own_s11=$ROOT/own_c0_s11/checkpoints/it0020 own_s12=$ROOT/own_c0_s12/checkpoints/it0020 team_s10=$ROOT/team_c0_s10/checkpoints/it0020 team_s11=$ROOT/team_c0_s11/checkpoints/it0020 team_s12=$ROOT/team_c0_s12/checkpoints/it0020 bal_s10=$ROOT/own_recip_s10/checkpoints/it0020 bal_s11=$ROOT/own_recip_s11/checkpoints/it0020"
log "review waiting for dose_masked (pid $$)"
while ! grep -qE "masked complete|FAILED" $ROOT/masked.log; do sleep 120; done
S=$ROOT/eval_review; mkdir -p $S; log "greedy + partner-assessment evals on gpu1"
eval_window $S 1 20110 "DOSE_FOCAL_T=0 $EV --blocks HK --output $S/greedy $EP && DOSE_PROMPT_SUFFIX_FILE=$R/v2/data/review_prompts/partner_assessment.txt $EV --blocks K --output $S/assess $EP"
wait_handoffs $S 1
log "review evals done: $(ls $S/greedy/*_summary.json $S/assess/*_summary.json 2>/dev/null | wc -l) summaries"
A=$ROOT/eval_api4; mkdir -p $A; log "api window on gpu1: mimo with more Recip-c episodes"
nohup $PY -u ops/gpu5_with_occupiers.py --gpu 1 --seconds 15000 --output $A/gpu1_handoff -- \
  $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port 20043 --output $A/serve --until $A/done \
  > $A/gpu1.controller.log 2>&1 &
wait
[ -f $A/gpu1_handoff/gpu_after.json ] || { log "FAILED: api window did not restore gpu1"; exit 1; }
log "api window closed"
port=20111
for arm in own_c0g team_c0g; do
  train_chunk $arm 10 20 $port; port=$((port + 1))
done
S=$ROOT/eval_gnorm; mkdir -p $S; log "eval_gnorm on gpu1"
eval_window $S 1 20115 "$EV --blocks LHRSWDK --output $S/gpu1 base=BASE own_c0g20=$ROOT/own_c0g_s10/checkpoints/it0020 team_c0g20=$ROOT/team_c0g_s10/checkpoints/it0020"
wait_handoffs $S 1
log "eval_gnorm done: $(ls $S/gpu*/*_summary.json | wc -l) summaries"
log "review complete"
