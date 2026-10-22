# Host configuration for the 4xH200 plan (reports/P7_H200_PLAN_20261020.md). Fill in the paths, then
# `source ops/h200/env.sh` from v2/. Every other script in ops/h200 sources this file.
export COOP_WORKSPACE=${COOP_WORKSPACE:-/path/to/coop-rl}            # holds v2/ (this repo), models/, venvs
export PY=${PY:-$COOP_WORKSPACE/.venv/bin/python}                    # torch 2.6 / transformers 4.57.3 / peft 0.21 (+ bitsandbytes)
export COOP_VLLM_PY=${COOP_VLLM_PY:-$COOP_WORKSPACE/.venv-vllm/bin/python}   # vllm 0.8.5, same as GPU5
export H200_GPUS=${H200_GPUS:-0,1,2,3}
export H200_ROOT=${H200_ROOT:-results/h200_20261020}                 # relative to v2/
export SPLITORDER_DISPLAY=v3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Model directories (weights pinned by revision; record the revision in models/README after download).
declare -gA MODEL=(
  [qwen8b]=$COOP_WORKSPACE/models/qwen3-8b-b968826                   # same weights as every GPU5 run
  [llama8b]=$COOP_WORKSPACE/models/llama-3.1-8b-instruct             # meta-llama/Llama-3.1-8B-Instruct
  [gemma9b]=$COOP_WORKSPACE/models/gemma-2-9b-it                     # registered fallback if Llama fails the base gate
  [qwen32b]=$COOP_WORKSPACE/models/qwen3-32b                         # Qwen/Qwen3-32B
)
# vLLM memory fraction when the server shares its card with the trainer (8B LoRA) or has a card alone.
declare -gA SHARED_UTIL=([qwen8b]=0.40 [llama8b]=0.40 [gemma9b]=0.40)
SOLO_UTIL=0.85

# Training contract shared with every GPU5 main run (reports/P4_DOSE_RUN_20261005.md).
TRAIN_ARGS="--lr 5e-5 --max-turns-per-episode 3 --tis-cap 2.0 --sampler-gap-limit 0.3"
export CONFIRM_SEED_OFFSET=2000                                      # sealed states 92000-92315, never used
mkdir -p $COOP_WORKSPACE/v2/cache/tmp
