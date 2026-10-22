#!/usr/bin/env bash
# Start ops/dose_sweep.sh only after GPU5 has been free of other projects' GPU jobs for 10 consecutive minutes
# and both occupiers pass the wrapper's dry-run checks. Never preempts another job.
R=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922
cd $R/v2
LOG=results/dose_run_20261005/sweep.log
echo "$(date -u +%FT%TZ) waiting for free GPUs (pid $$)" >> $LOG
quiet=0
while true; do
  if pgrep -f "gpu5_with_occupiers.py" > /dev/null || pgrep -f "stopclock" > /dev/null; then quiet=0; else quiet=$((quiet + 1)); fi
  if [ $quiet -ge 10 ]; then
    ok=1
    for g in 0 1; do
      d=$(mktemp -d -u /tmp/dose_dry_XXXX)
      $R/.venv/bin/python ops/gpu5_with_occupiers.py --gpu $g --dry-run --output $d > /dev/null 2>&1 || ok=0
      rm -rf $d
    done
    [ $ok -eq 1 ] && break
  fi
  sleep 60
done
echo "$(date -u +%FT%TZ) GPUs free; starting sweep" >> $LOG
exec bash ops/dose_sweep.sh
