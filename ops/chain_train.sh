#!/usr/bin/env bash
# Run RL arms one after another (mode S needs both GPUs). Usage:
#   chain_train.sh <outroot> <iters> <lr> <port0> "<arm> <seed> <sigma>" ...
set -uo pipefail
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
cd $R/v2
root=$1; iters=$2; lr=$3; port=$4; shift 4
mkdir -p $root
for spec in "$@"; do
  set -- $spec; arm=$1; seed=$2; sigma=$3
  out=$root/${arm}_s${seed}
  echo "$(date -u +%FT%TZ) start $arm s$seed" >> $root/chain.log
  bash ops/phase3_jobs.sh train_pair $arm $seed $iters $sigma $out $port 0 1 $R/models/qwen3-8b-b968826 --lr $lr --max-turns-per-episode 3 >> $root/chain.log 2>&1
  # wait until both windows have restored their occupiers
  while [ "$(ls $out/*_handoff_*/gpu_after.json 2>/dev/null | wc -l)" -lt 2 ]; do sleep 30; done
  n=$(wc -l < $out/run/iterations.jsonl 2>/dev/null || echo 0)
  echo "$(date -u +%FT%TZ) end $arm s$seed iterations=$n" >> $root/chain.log
  port=$((port + 1))
done
echo "$(date -u +%FT%TZ) chain complete" >> $root/chain.log
