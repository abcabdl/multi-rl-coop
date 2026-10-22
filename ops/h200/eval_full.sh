#!/usr/bin/env bash
# Evaluation of full-weight endpoints on one card: a persistent Base server with LoRA enabled (focal for NAME=BASE
# and LoRA endpoints, partner for everything) plus one server per full checkpoint, served as policy_<NAME> and
# evaluated as NAME=SERVED:policy_<NAME>. LoRA adapters in the same batch give the LoRA-vs-full comparison.
# usage: eval_full.sh <model> <dev|confirm> <out> <blocks|-> NAME=BASE|NAME=<checkpoint or adapter dir>[:BLOCKS] ...
source ops/h200/env.sh; source ops/h200/lib.sh
model=$1 kind=$2 out=$3 blocks=$4; shift 4
BASE=${MODEL[$model]}
mkdir -p $out
if [ $kind = dev ]; then EV="$PY -u -m eval.dose_eval --base $BASE --blocks $blocks --output $out"
else EV="$PY -u -m eval.confirm_eval --base $BASE --output $out"; fi
serve_until $GPU_A $PORT $BASE 0.40 $out/partner_done $out/partner_serve_$(date +%s) --lora
srv=$!
until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 5; kill -0 $srv 2>/dev/null || exit 1; done
rc=0
for spec in "$@"; do
  name=${spec%%=*} rest=${spec#*=} path=${rest%%:*}
  suffix=; [ "$rest" != "$path" ] && suffix=:${rest#*:}
  if [ "$path" = BASE ] || [ -f "$path/adapter_config.json" ]; then
    SERVER=http://127.0.0.1:$PORT $EV "$spec" || rc=1
  else
    serve_run $GPU_A $((PORT + 1)) $path 0.40 $out/serve_${name}_$(date +%s) --served-name policy_$name -- \
      bash -c "PARTNER_SERVER=http://127.0.0.1:$PORT $EV $name=SERVED:policy_$name$suffix" || rc=1
  fi
done
touch $out/partner_done; wait $srv
exit $rc
