#!/usr/bin/env bash
# Phase 3 job launchers for GPU5 (run from v2/). Every GPU job goes through gpu5_with_occupiers.py.
set -euo pipefail
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
PY=$R/.venv/bin/python
BASE=$R/models/qwen3-8b-b968826
REV=b968826d9c46dd6066d109eabc6255188de91218
SFT=$R/v2/results/phase3a_r2
cd $R/v2

merge() {  # merge <seed>   (CPU only)
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 $PY $R/continuation_scripts/merge_lora_adapter.py \
    --base-model $BASE --adapter $SFT/sft_s$1 --output $R/models/qwen3-8b-sft-s$1 --dtype bf16 \
    > $SFT/merge_s$1.log 2>&1
}

accept_cmd() {  # accept_cmd <tag> <model_path> <port> <outroot>
  echo "$PY -u ops/rl_window.py --role serve --model $2 --port $3 --output $4/serve_$1 -- bash -c '$PY -m eval.phase2_runner --manifest results/phase3a_prep/sft_acceptance_manifest.json --output $4/run_$1 --concurrency 32 --base-url \$SERVER/v1 --model $2 --local-path $2 --model-id Qwen/Qwen3-8B --revision $REV --model-check results/phase2_prep/model_check.json --max-tokens 256; $PY -m eval.summarize_endpoint $4/run_$1 > $4/summary_$1.json'"
}

audit_cmd() {  # audit_cmd <model_path> <port> <outroot>
  echo "$PY -u ops/rl_window.py --role serve --model $1 --port $2 --output $3/serve_audit -- bash -c '$PY -m train.grpo --mode audit --task c0 --model-path $1 --server \$SERVER --output $3/audit && $PY -m train.grpo --mode audit --task cost --model-path $1 --server \$SERVER --output $3/audit'"
}

train_pair() {  # train_pair <arm> <seed> <iters> <sigma> <outdir> <port> <server_gpu> <train_gpu> <model_path> [extra grpo args]
  local arm=$1 seed=$2 iters=$3 sigma=$4 out=$5 port=$6 sg=$7 tg=$8 model=$9; shift 9
  mkdir -p $out
  rm -f $out/done
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu $sg --seconds 17000 --output $out/server_handoff_$(date +%s) -- \
    $PY -u ops/rl_window.py --role serve --lora --model $model --port $port --output $out/serve_$(date +%s) --until $out/done \
    > $out/server.controller.log 2>&1 &
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu $tg --seconds 16800 --output $out/train_handoff_$(date +%s) -- \
    $PY -u ops/rl_window.py --role client --port $port --output $out/client_$(date +%s) --done $out/done -- \
    bash -c "$PY -u -m train.grpo --mode train --arm $arm --seed $seed --iterations $iters --sigma $sigma --model-path $model --server \$SERVER --output $out/run $*" \
    > $out/train.controller.log 2>&1 &
  echo "train_pair $arm s$seed launched (server gpu$sg, trainer gpu$tg)"
}

window() {  # window <gpu> <seconds> <outdir> <command string>
  nohup $PY -u ops/gpu5_with_occupiers.py --gpu $1 --seconds $2 --output $3 -- bash -c "$4" > $3.controller.log 2>&1 &
  echo "window gpu$1 pid $!"
}

"$@"
