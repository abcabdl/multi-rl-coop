from common import *

state=RUN/'queue'
done=[p.stem for p in state.glob('*.done')];failed=[p.stem for p in state.glob('*.failed')];skipped=[p.stem for p in state.glob('*.skipped')]
running=[]
if (RUN/'queue.log').exists():
 for line in (RUN/'queue.log').read_text().splitlines():
  if ' start on gpus ' in line:
   name=line.split()[1]
   if name not in done+failed+skipped:running.append(line)
training={}
for p in list((DATA/'fullft').glob('team_c0_s*/iterations.jsonl'))+list((DATA/'qwen32b/runs').glob('*/run/iterations.jsonl')):
 rows=[]
 for line in p.read_text().splitlines():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:pass
 if rows:
  r=rows[-1];training[str(p.parent.relative_to(DATA))]={k:r.get(k) for k in ['iteration','format_rate','sampler_logprob_abs_mean','tis_mean_weight','train_s','rollout_s','save_s']}
print(json.dumps(dict(utc=now(),done=len(done),total=21,failed=failed,skipped=skipped,running=running,training=training,
 queue_finished=(RUN/'queue_result.json').exists(),published=(RUN/'published.json').exists())))
