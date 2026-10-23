from common import *
import math

folder=DATA/'qwen32b/runs/smoke_team_c0_s99'
path=folder/'run/iterations.jsonl'
rows=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
placements=[];oom=[];commands=[]
for log in folder.rglob('*.log'):
 for line in log.read_text(errors='replace').splitlines():
  if line.startswith('trainer placement='):placements.append(json.loads(line.split('=',1)[1]))
  if re.search(r'CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError: CUDA',line):oom.append(str(log))
for p in folder.rglob('server_command.json'):commands.append(json.loads(p.read_text()))
def all_finite_range(key,lo,hi):
 return len(rows)==2 and all(isinstance(r.get(key),(int,float)) and math.isfinite(r[key]) and lo<=r[key]<=hi for r in rows)
checks=dict(two_iterations=len(rows)==2 and [r['iteration'] for r in rows]==[1,2],
 sampler_gap=all_finite_range('sampler_logprob_abs_mean',0,.02),
 tis=all_finite_range('tis_mean_weight',.95,1.05),format=all_finite_range('format_rate',.95,1),
 no_oom=not oom,
 trainer_two_cuda_devices=bool(placements) and all(set(p['parameter_numel_by_device'])=={'cuda:0','cuda:1'} and
  all(n>0 for n in p['parameter_numel_by_device'].values()) for p in placements),
 serving_tp2=bool(commands) and all('--tensor-parallel-size' in c and c[c.index('--tensor-parallel-size')+1]=='2' and
  c[c.index('--host')+1]=='127.0.0.1' for c in commands))
result=dict(passed=all(checks.values()),checks=checks,iterations=rows,placements=placements,
 server_commands=commands,oom_log_paths=sorted(set(oom)),checked_utc=now())
dump(RUN/'p2_smoke_gate.json',result)
print(json.dumps(dict(passed=result['passed'],checks=checks)),flush=True)
raise SystemExit(0 if result['passed'] else 3)
