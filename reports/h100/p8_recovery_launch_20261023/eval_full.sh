#!/usr/bin/env bash
# Evaluation of full-weight endpoints: a persistent Base server with LoRA enabled (focal for NAME=BASE
# and LoRA endpoints, partner for everything) plus one server per full checkpoint, served as policy_<NAME> and
# evaluated as NAME=SERVED:policy_<NAME>. LoRA adapters in the same batch give the LoRA-vs-full comparison.
# usage: eval_full.sh <model> <dev|confirm> <out> <blocks|-> NAME=BASE|NAME=<checkpoint or adapter dir>[:BLOCKS] ...
source ops/h200/env.sh; source ops/h200/lib.sh
model=$1 kind=$2 out=$3 blocks=$4; shift 4
BASE=${MODEL[$model]}
# Full checkpoints can use a second assigned GPU, avoiding competing KV caches.
# The original single-card layout remains available for existing callers.
base_util=0.40; policy_util=0.40
if [ "$GPU_A" != "$GPU_B" ]; then base_util=0.75; policy_util=0.75; fi
mkdir -p $out
if [ $kind = dev ]; then EV="$PY -u -m eval.dose_eval --base $BASE --blocks $blocks --output $out"
else EV="$PY -u -m eval.confirm_eval --base $BASE --output $out"; fi
serve_until $GPU_A $PORT $BASE $base_util $out/partner_done $out/partner_serve_$(date +%s) --lora
srv=$!
# Release the persistent service on every exit, including an evaluation failure.
trap 'touch "$out/partner_done"; wait "$srv" || true' EXIT
until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 5; kill -0 $srv 2>/dev/null || exit 1; done
rc=0
for spec in "$@"; do
  name=${spec%%=*} rest=${spec#*=} path=${rest%%:*}
  suffix=; [ "$rest" != "$path" ] && suffix=:${rest#*:}
  if [ "$path" = BASE ] || [ -f "$path/adapter_config.json" ]; then
    SERVER=http://127.0.0.1:$PORT $EV "$spec" || rc=1
  else
    serve_run $GPU_B $((PORT + 1)) $path $policy_util $out/serve_${name}_$(date +%s) --served-name policy_$name -- \
      bash -c "PARTNER_SERVER=http://127.0.0.1:$PORT $EV $name=SERVED:policy_$name$suffix" || rc=1
  fi
done
touch $out/partner_done; wait $srv
exit $rc
