#!/usr/bin/env bash
# One-shot sealed-split confirmation (reports/P5_CONFIRMATORY_REGISTRATION_20261008.md), queued after
# ops/dose_masked.sh. GPU1 only (GPU0's ~17.5 GB cannot hold the vLLM server), two consecutive windows.
set -uo pipefail
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
PY=$R/.venv/bin/python
BASE=$R/models/qwen3-8b-b968826
cd $R/v2
ROOT=results/dose_run_20261005
OUT=results/confirm_20261009
SFT=results/phase3a_r2
log() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/confirm.log; }
window() {  # window <tag> <port> <endpoints...>
  local tag=$1 port=$2; shift 2
  mkdir -p $OUT/$tag
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu 1 --seconds 17000 --output $OUT/$tag/gpu1_handoff -- \
    $PY -u ops/rl_window.py --role serve --lora --conservative --model $BASE --port $port --output $OUT/$tag/serve -- \
      $PY -u -m eval.confirm_eval --base $BASE --output $OUT/eval "$@" > $OUT/$tag/controller.log 2>&1 &
  wait
  [ -f $OUT/$tag/gpu1_handoff/gpu_after.json ] || { log "FAILED: $tag did not restore gpu1"; exit 1; }
  log "$tag done: $(ls $OUT/eval/*_summary.json 2>/dev/null | wc -l) summaries"
}
D=$ROOT
log "confirm waiting for dose_review (pid $$)"
while ! grep -qE "review complete|FAILED" $ROOT/review.log 2>/dev/null; do sleep 120; done
mkdir -p $OUT
window A 20100 base=BASE sft0=$SFT/sft_s0 sft1=$SFT/sft_s1 sft2=$SFT/sft_s2 \
  own_s10=$D/own_c0_s10/checkpoints/it0020 own_s11=$D/own_c0_s11/checkpoints/it0020 own_s12=$D/own_c0_s12/checkpoints/it0020 \
  team_s10=$D/team_c0_s10/checkpoints/it0020 team_s11=$D/team_c0_s11/checkpoints/it0020 team_s12=$D/team_c0_s12/checkpoints/it0020
window B 20101 base_b=BASE \
  bal_s10=$D/own_recip_s10/checkpoints/it0020 bal_s11=$D/own_recip_s11/checkpoints/it0020 bal_s12=$D/own_recip_s12/checkpoints/it0020 \
  bal33_s10=$D/own_recip33_s10/checkpoints/it0020 bal33_s11=$D/own_recip33_s11/checkpoints/it0020 \
  bal17_s10=$D/own_recip17_s10/checkpoints/it0020 bal17_s11=$D/own_recip17_s11/checkpoints/it0020 \
  owncost_s10=$D/own_cost_s10/checkpoints/it0020:K owncost_s11=$D/own_cost_s11/checkpoints/it0020:K owncost_s12=$D/own_cost_s12/checkpoints/it0020:K \
  teamcost_s10=$D/team_cost_s10/checkpoints/it0020:K teamcost_s11=$D/team_cost_s11/checkpoints/it0020:K teamcost_s12=$D/team_cost_s12/checkpoints/it0020:K \
  masked_s10=$D/own_recip_masked_s10/checkpoints/it0020:K masked_s11=$D/own_recip_masked_s11/checkpoints/it0020:K
log "confirm complete"
