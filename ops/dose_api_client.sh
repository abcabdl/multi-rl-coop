#!/usr/bin/env bash
# Dev-side client for the unseen-LLM transfer eval. Waits for the GPU5 serve window (ops/dose_sweep.sh),
# tunnels its port, evaluates every endpoint against each qualified API partner, then releases the window.
set -uo pipefail
cd /home/dev/Agent/Multi-RL/coop/v2
G=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
A=$G/v2/results/dose_run_20261005/${API_WINDOW:-eval_api2}
D=$G/v2/results/dose_run_20261005
OUT=${API_OUT:-results/dose_eval_api_20261007}
mkdir -p $OUT
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/client.log; }
log "waiting for GPU5 api serve window"
until timeout 30 ssh gpu5 "test -f $A/serve/server_ready" 2>/dev/null; do sleep 120; done
ssh -N -L ${API_PORT:-20041}:127.0.0.1:${API_PORT:-20041} gpu5 & TUNNEL=$!
trap 'kill $TUNNEL 2>/dev/null; timeout 30 ssh gpu5 "touch $A/done"; log "released window"' EXIT
sleep 10
models=$(python3 -c "
import json,glob
for f in sorted(glob.glob('results/partner_api_*_2026100[78]/qualification.json')):
    q=json.load(open(f))
    if q['qualified']: print(q['model'])
")
[ -n "${API_MODELS:-}" ] && models=$API_MODELS
log "qualified partners: $models"
for m in $models; do
  log "partner $m"
  python3 -u -m eval.dose_api_eval --server http://127.0.0.1:${API_PORT:-20041} --base $G/models/qwen3-8b-b968826 \
    --partner-model $m --output $OUT/$(echo $m | tr '.' '_') \
    base=BASE own20=$D/own_c0_s10/checkpoints/it0020 team20=$D/team_c0_s10/checkpoints/it0020 \
    own20_s11=$D/own_c0_s11/checkpoints/it0020 team20_s11=$D/team_c0_s11/checkpoints/it0020 \
    own20_s12=$D/own_c0_s12/checkpoints/it0020 team20_s12=$D/team_c0_s12/checkpoints/it0020 \
    sft0=$G/v2/results/phase3a_r2/sft_s0 ownrecip20=$D/own_recip_s10/checkpoints/it0020 >> $OUT/client.log 2>&1 \
    || log "eval failed for $m"
done
log "client done"
