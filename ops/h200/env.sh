# Host configuration for the extension plan (reports/P7_H200_PLAN_20261020.md). Every script in ops/h200
# sources this file from the code checkout. Pick the host with HOST_PROFILE (h100 = yixin 8xH100 80GB,
# h200 = 4xH200 141GB); paths can be overridden by exporting the variables before sourcing.
HOST_PROFILE=${HOST_PROFILE:-h100}

if [ "$HOST_PROFILE" = h100 ]; then
  ME=zhangrunzhe
  ZRZ_DATA=${ZRZ_DATA:-/workspace/fudan/$ME/data}                     # all large data (moved from /data/fd/$ME on 2026-10-25)
  export COOP_V2=${COOP_V2:-/workspace/fudan/$ME/multi-rl-coop}         # this git checkout (code only)
  export COOP_CACHE=${COOP_CACHE:-$ZRZ_DATA/cache}                   # tmp / HF / vLLM caches
  export COOP_WORKSPACE=${COOP_WORKSPACE:-$ZRZ_DATA}                 # venvs and models live here
  export H200_ROOT=${H200_ROOT:-$ZRZ_DATA/h100_results}              # all run outputs (large)
  export H200_GPUS=${H200_GPUS:-0,1,2,3,4,5,6,7}
else
  export COOP_WORKSPACE=${COOP_WORKSPACE:-/path/to/coop-rl}
  export COOP_V2=${COOP_V2:-$COOP_WORKSPACE/v2}
  export COOP_CACHE=${COOP_CACHE:-$COOP_V2/cache}
  export H200_ROOT=${H200_ROOT:-$COOP_V2/results/h200_20261020}
  export H200_GPUS=${H200_GPUS:-0,1,2,3}
fi
export PY=${PY:-$COOP_WORKSPACE/.venv/bin/python}                    # torch 2.6 / transformers 4.57.3 / peft 0.21 (+ bitsandbytes)
export COOP_VLLM_PY=${COOP_VLLM_PY:-$COOP_WORKSPACE/.venv-vllm/bin/python}   # vllm 0.8.5, same as GPU5
export SPLITORDER_DISPLAY=v3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-$COOP_CACHE/huggingface}

# Model directories (download with ops/h200/setup_env.sh; revisions are recorded in models/REVISIONS.txt).
declare -gA MODEL=(
  [qwen8b]=$COOP_WORKSPACE/models/qwen3-8b-b968826                   # same weights as every GPU5 run
  [llama8b]=$COOP_WORKSPACE/models/llama-3.1-8b-instruct             # meta-llama/Llama-3.1-8B-Instruct
  [gemma9b]=$COOP_WORKSPACE/models/gemma-2-9b-it                     # registered fallback if Llama fails the base gate
  [qwen32b]=$COOP_WORKSPACE/models/qwen3-32b                         # Qwen/Qwen3-32B
)
# Card layout. 8B LoRA: vLLM (SHARED_UTIL) and trainer share one card. 32B: vLLM over SERVE_TP cards, trainer on
# the remaining cards of the job (device_map=auto when more than one).
declare -gA SHARED_UTIL=([qwen8b]=0.40 [llama8b]=0.40 [gemma9b]=0.40)
SOLO_UTIL=0.85
if [ "$HOST_PROFILE" = h100 ]; then
  declare -gA SERVE_TP=([qwen32b]=2)
  declare -gA JOB_CARDS=([lora8b]=1 [lora32b]=4 [eval8b]=1 [eval32b]=2 [full]=2)
  FULL_OPTIM=cpu_adamw; FULL_REF_DEVICE=cuda:0; FULL_PARTNER_UTIL=0.25; FULL_POLICY_UTIL=0.60
else
  declare -gA SERVE_TP=()
  declare -gA JOB_CARDS=([lora8b]=1 [lora32b]=2 [eval8b]=1 [eval32b]=1 [full]=2)
  FULL_OPTIM=adamw8bit; FULL_REF_DEVICE=cuda:1; FULL_PARTNER_UTIL=0.25; FULL_POLICY_UTIL=0.30
fi

# Training contract shared with every GPU5 main run (reports/P4_DOSE_RUN_20261005.md).
TRAIN_ARGS="--lr 5e-5 --max-turns-per-episode 3 --tis-cap 2.0 --sampler-gap-limit 0.3"
export CONFIRM_SEED_OFFSET=2000                                      # sealed states 92000-92315, never used
mkdir -p "$COOP_CACHE/tmp" "$H200_ROOT"
cd "$COOP_V2"
