#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fudan/zhangrunzhe/multi-rl-coop
RUN=/data/fd/zhangrunzhe/h100_results/gpu5_h100_team20_once_20261022
set -o noclobber
printf '%s\n' "$(date -u +%FT%TZ)" > "$RUN/launch.started"
set +o noclobber
exec > "$RUN/launch.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/job.exit"; date -u +%FT%TZ > "$RUN/finished.utc"' EXIT
export HOST_PROFILE=h100
export JOB_NAME=gpu5_h100_team20_once_20261022
export JOB_GPUS=5
export JOB_PORT=21050
unset DOSE_FOCAL_T DOSE_PROMPT_SUFFIX DOSE_PROMPT_SUFFIX_FILE PARTNER_SERVER
source ops/h200/env.sh
"$PY" - <<'PYCHECK'
from pathlib import Path
import json
from eval import dose_eval as d
old=json.loads(Path('/data/fd/zhangrunzhe/h100_results/qwen8b/dev/manifest_p0_anchor_dev.json').read_text())
checks={'help_states':d.help_states(),'recip_tasks':d.recip_tasks(),'skill_tasks':d.skill_tasks(),'warehouse_states':d.warehouse_states(),'defector_tasks':d.recip_tasks(('defector',)),'learning_tasks':d.learning_tasks(),'help_samples':d.HELP_SAMPLES}
assert all(old[k]==v for k,v in checks.items())
assert d.FOCAL_T==1.0 and d.HELP_SAMPLES==8 and d.PROMPT_SUFFIX=='' and d.PARTNER_SERVER is None
print('Original development states, samples, temperature and prompt contract verified.',flush=True)
PYCHECK
bash ops/h200/eval_dev.sh qwen8b "$RUN/eval" LHRSWDK   base=BASE base_b=BASE   gpu5_team20_s10=/data/fd/zhangrunzhe/imported/gpu5_team20_s10/checkpoints/it0020   h100_team20_s10=/data/fd/zhangrunzhe/h100_results/qwen8b/runs/team_c0_s10/checkpoints/it0020
