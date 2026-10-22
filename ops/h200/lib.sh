# Shared helpers; sourced by the job scripts (run from v2/ with env.sh already sourced).
set -uo pipefail
GPU_A=${JOB_GPUS%%,*}            # first assigned card
GPU_B=${JOB_GPUS##*,}            # last assigned card (== GPU_A for one-card jobs)
PORT=${JOB_PORT:-21000}
say() { echo "$(date -u +%FT%TZ) [$JOB_NAME] $*"; }

serve_until() {  # serve_until <gpu> <port> <model> <util> <until-file> <outdir> [extra rl_window args]
  local gpu=$1 port=$2 model=$3 util=$4 until=$5 out=$6; shift 6
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ops/rl_window.py --role serve --conservative --model $model --port $port \
    --gpu-util $util --output $out --until $until "$@" &
}

serve_run() {  # serve_run <gpu> <port> <model> <util> <outdir> <rl_window args...> -- <command...>
  local gpu=$1 port=$2 model=$3 util=$4 out=$5; shift 5
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ops/rl_window.py --role serve --conservative --model $model --port $port \
    --gpu-util $util --output $out "$@"
}

keep_checkpoints() {  # keep_checkpoints <run_out> : copy it10/20/40 adapters out of the rolling cleanup
  for k in 10 20 30 40; do
    local src=$1/run/adapters/it$(printf %04d $k) dst=$1/checkpoints/it$(printf %04d $k)
    [ -d $src ] && [ ! -d $dst ] && mkdir -p $1/checkpoints && cp -r $src $dst && rm -f $dst/optimizer.pt
  done
  return 0
}
