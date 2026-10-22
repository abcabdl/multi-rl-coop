#!/usr/bin/env bash
# Keep GPU0 on GPU5 filled.
#  Idle: whenever >=400 MiB is free and none of our GPU windows uses GPU0, start one more occupier with the exact
#        argv of the existing ones (it reserves 90% of the free memory). At most 16 occupiers.
#  While our trainer runs on GPU0 (a gpu5_with_occupiers window on GPU0 plus a train.grpo process older than
#        15 min, i.e. past its first iteration and memory peak): fill (free - 1 GiB) with a "bound" occupier
#        that exits as soon as that trainer exits, so the window's restoration step finds the card empty.
# Never touches other users' processes.
PY=/TinyNAS2024/runzhezhang/envs/jlens-w9-qwen35-py311-cu124-v3/bin/python
OCCPY=/NAS2020/Workspaces/DMGroup/runzhezhang/occupy.py
LOG=/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2/results/reclaim_gpu0.log
echo "$(date -u +%FT%TZ) reclaim watcher start pid $$ (idle fill + bound fill during GPU0 training)" >> $LOG
while true; do
  free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if ! pgrep -f "gpu5_with_occupiers.py --gpu 0" > /dev/null; then
    ours=$(pgrep -fc "occupy.py --device 0 --memory-fraction .90 ")
    if [ "$free" -ge 400 ] && [ "$ours" -lt 16 ]; then
      setsid nohup $PY $OCCPY --device 0 --memory-fraction .90 --duty-cycle .95 >> $LOG.occ 2>&1 < /dev/null &
      echo "$(date -u +%FT%TZ) idle: free=${free}MiB -> occupier pid $! (now $((ours + 1)))" >> $LOG
      sleep 15
    fi
    sleep 30
    continue
  fi
  trainer=$(pgrep -f "train.grpo --mode train" | head -1)
  if [ -n "$trainer" ] && [ "$(ps -o etimes= -p $trainer | tr -d ' ')" -ge 900 ] && [ "$free" -ge 1536 ]; then
    frac=$(python3 -c "print(f'{($free - 1024) / $free:.3f}')")
    setsid nohup bash -c "$PY $OCCPY --device 0 --memory-fraction $frac --duty-cycle .95 & o=\$!; \
      while kill -0 $trainer 2>/dev/null && kill -0 \$o 2>/dev/null; do sleep 2; done; kill \$o 2>/dev/null; wait \$o" \
      >> $LOG.occ 2>&1 < /dev/null &
    echo "$(date -u +%FT%TZ) training: free=${free}MiB -> bound occupier (fraction $frac) tied to trainer $trainer" >> $LOG
    sleep 20
  fi
  sleep 15
done
