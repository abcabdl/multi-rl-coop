# Shared helpers; sourced by the job scripts (env.sh already sourced, cwd = code checkout).
set -uo pipefail
IFS=, read -ra GPUS <<< "${JOB_GPUS:-0}"
GPU_A=${GPUS[0]}                 # first assigned card
GPU_B=${GPUS[-1]}                # last assigned card (== GPU_A for one-card jobs)
PORT=${JOB_PORT:-21000}
say() { echo "$(date -u +%FT%TZ) [${JOB_NAME:-manual}] $*"; }
join() { local IFS=,; echo "$*"; }

serve_cards() {  # serve_cards <model>: the first SERVE_TP cards of the job (comma list)
  local tp=${SERVE_TP[$1]:-1}; join "${GPUS[@]:0:$tp}"
}
train_cards() {  # train_cards <model>: cards left for the trainer (all cards for a one-card job)
  local tp=${SERVE_TP[$1]:-1}
  if [ ${#GPUS[@]} -le 1 ]; then echo "$GPU_A"; else join "${GPUS[@]:$tp}"; fi
}

serve_until() {  # serve_until <gpus> <port> <model> <util> <until-file> <outdir> [extra rl_window args]
  local gpu=$1 port=$2 model=$3 util=$4 until=$5 out=$6; shift 6
  local tp=$(( $(tr -cd , <<< "$gpu" | wc -c) + 1 ))
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ops/rl_window.py --role serve --conservative --model $model --port $port \
    --gpu-util $util --tp $tp --output $out --until $until "$@" &
}

serve_run() {  # serve_run <gpus> <port> <model> <util> <outdir> <rl_window args...> -- <command...>
  local gpu=$1 port=$2 model=$3 util=$4 out=$5; shift 5
  local tp=$(( $(tr -cd , <<< "$gpu" | wc -c) + 1 ))
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ops/rl_window.py --role serve --conservative --model $model --port $port \
    --gpu-util $util --tp $tp --output $out "$@"
}

keep_checkpoints() {  # keep_checkpoints <run_out> : copy it10/20/30/40 adapters out of the rolling cleanup
  for k in 10 20 30 40; do
    local src=$1/run/adapters/it$(printf %04d $k) dst=$1/checkpoints/it$(printf %04d $k)
    [ -d $src ] && [ ! -d $dst ] && mkdir -p $1/checkpoints && cp -r $src $dst && rm -f $dst/optimizer.pt
  done
  return 0
}
