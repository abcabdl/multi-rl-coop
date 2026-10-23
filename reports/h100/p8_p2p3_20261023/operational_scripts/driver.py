from common import *

if (RUN/'queue').exists():raise RuntimeError('Queue already exists; refuse duplicate launch')
if not (RUN/'bounds_published.json').exists():raise RuntimeError('CPU bounds must be reported first')
for p in ROOT.glob('*GPU_RESERVATION*.json'):
 if p.name=='MULTI_RL_GPU_RESERVATION_20261022.json':continue
 r=json.loads(p.read_text())
 if (set(r.get('active_gpus',[]))|set(r.get('reserved_gpus',[])))&{0,1,2,3}:raise RuntimeError('Other active GPU reservation')
lines=output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).splitlines()
if any(int(line.split(',')[1])>100 for line in lines if int(line.split(',')[0]) in [0,1,2,3]):raise RuntimeError('Assigned GPUs occupied')
for table in ['/proc/net/tcp','/proc/net/tcp6']:
 for line in Path(table).read_text().splitlines()[1:]:
  f=line.split()
  if f[3]=='0A' and 23000<=int(f[1].split(':')[-1],16)<=23210:raise RuntimeError('P8 port range occupied')
env=dict(os.environ,HOST_PROFILE='h100',H200_ROOT=str(DATA),H200_GPUS='0,1,2,3')
env.pop('HF_TOKEN',None)
reservation=ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json'
dump(reservation,dict(updated_utc=now(),project='multi-rl-coop',state='P8 P3 then smoke-gated P2; latest user assignment overrides old 4-7 plan',
 active_gpus=[0,1,2,3],reserved_gpus=[0,1,2,3],other_project_observed_gpus=[4,5,6,7],run_plan=str(RUN/'jobs.json')))
dump(RUN/'launch.json',dict(started_utc=now(),gpus=[0,1,2,3],jobs=21,
 source_patch_sha256=sha(RUN/'local_adaptations.patch'),jobs_sha256=sha(RUN/'jobs.json'),
 bounds_publication=json.loads((RUN/'bounds_published.json').read_text()),p2_smoke_required=True))
with (RUN/'queue.log').open('x') as log:
 result=subprocess.run([PY,'-u','ops/h200/gpu_queue.py',str(RUN/'jobs.json'),'--gpus','0,1,2,3',
  '--state',str(RUN/'queue'),'--port-base','23000'],cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
dump(RUN/'queue_result.json',dict(exit_code=result.returncode,finished_utc=now()))
dump(reservation,dict(updated_utc=now(),project='multi-rl-coop',state='P8 queue ended; no additional runs',
 active_gpus=[],reserved_gpus=[],released_gpus=[0,1,2,3],run_plan=str(RUN/'jobs.json')))
print('P8 queue ended, exit code',result.returncode,flush=True)
