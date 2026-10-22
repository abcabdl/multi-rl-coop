#!/usr/bin/env bash
# One-time environment setup on a new host (yixin H100 by default; see env.sh). Idempotent: re-run to resume.
#   - uv + Python 3.11 under $COOP_WORKSPACE/uv (no system changes)
#   - training venv  $COOP_WORKSPACE/.venv       : GPU5-pinned packages (torch 2.6.0+cu124 ...) + bitsandbytes
#   - vLLM venv      $COOP_WORKSPACE/.venv-vllm  : vllm==0.8.5 (same as GPU5)
#   - models under   $COOP_WORKSPACE/models      : Qwen3-8B (GPU5 revision), Qwen3-32B, Llama-3.1-8B-Instruct
#     Llama is gated: accept the licence on huggingface.co, then run with HF_TOKEN=<your HF token> exported.
# usage (from the checkout):  bash ops/h200/setup_env.sh [models|venvs]   (default: both)
set -euo pipefail
source ops/h200/env.sh
W=$COOP_WORKSPACE
export UV_CACHE_DIR=$COOP_CACHE/uv UV_PYTHON_INSTALL_DIR=$W/uv/python
UV=$W/uv/uv
what=${1:-all}

if [ ! -x $UV ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$W/uv UV_NO_MODIFY_PATH=1 sh
fi

if [ $what = all ] || [ $what = venvs ]; then
  $UV python install 3.11
  [ -x $W/.venv/bin/python ] || $UV venv -p 3.11 $W/.venv
  $UV pip install -p $W/.venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu124 -r ops/h200/requirements.train.txt
  [ -x $W/.venv-vllm/bin/python ] || $UV venv -p 3.11 $W/.venv-vllm
  $UV pip install -p $W/.venv-vllm/bin/python vllm==0.8.5
  $W/.venv/bin/python -c "import torch, transformers, peft; print('train venv', torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), transformers.__version__, peft.__version__)"
  $W/.venv-vllm/bin/python -c "import vllm, torch; print('vllm venv', vllm.__version__, torch.__version__)"
fi

if [ $what = all ] || [ $what = models ]; then
  mkdir -p $W/models
  get() {  # get <repo> <revision|main> <dir>
    if [ -f "$3/config.json" ] && ls "$3"/*.safetensors >/dev/null 2>&1; then echo "have $1"; return; fi
    $W/.venv/bin/hf download "$1" --revision "$2" --local-dir "$3" --exclude "original/*" \
      && sha=$($W/.venv/bin/python -c "from huggingface_hub import model_info; print(model_info('$1', revision='$2').sha)") \
      && echo "$1 $sha $(date -u +%F)" >> $W/models/REVISIONS.txt
  }
  get Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 ${MODEL[qwen8b]}
  get Qwen/Qwen3-32B main ${MODEL[qwen32b]}
  if [ -n "${HF_TOKEN:-}" ]; then get meta-llama/Llama-3.1-8B-Instruct main ${MODEL[llama8b]}
  else echo "skip Llama-3.1-8B-Instruct: gated, export HF_TOKEN after accepting the licence and re-run" >&2; fi
  du -sh $W/models/* 2>/dev/null
fi
