#!/usr/bin/env bash
# Launch the H200 plan in the background: build the job list for the given phases and run the queue.
# usage (from v2/): ops/h200/run.sh p0 p1 p2 p3      re-running resumes (finished jobs are skipped)
source ops/h200/env.sh
mkdir -p $H200_ROOT
$PY ops/h200/plan_jobs.py "$@" > $H200_ROOT/jobs.json || exit 1
nohup $PY -u ops/h200/gpu_queue.py $H200_ROOT/jobs.json --gpus $H200_GPUS --state $H200_ROOT/queue \
  >> $H200_ROOT/queue.log 2>&1 &
echo "queue pid $! ; log $H200_ROOT/queue.log ; per-job logs $H200_ROOT/queue/<job>.log"
