"""Resume untouched evaluations and pending P8 jobs, preserving the first attempt."""
from common import *
import shutil,time

OLD=DATA/'p8_20261023'
RESERVATION=ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json'
STOPCLOCK=Path('/data/fd/zhangrunzhe/stopclock/results/h200/rem2_20261023T040719Z')

def gpu_memory():
 return {int(a):int(b) for a,b in (s.split(',') for s in output([
  'nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).splitlines())}

def other_reservations():
 cards=set()
 for p in ROOT.glob('*GPU_RESERVATION*.json'):
  if p==RESERVATION:continue
  value=json.loads(p.read_text())
  cards.update(value.get('reserved_gpus',[]));cards.update(value.get('active_gpus',[]))
 return cards

def reserve(cards,state):
 dump(RESERVATION,dict(updated_utc=now(),project='multi-rl-coop',state=state,
  active_gpus=cards,reserved_gpus=cards,run_plan=str(RUN/'jobs.json'),
  note='P3 only 0,1; stopclock rem2 explicitly uses 2,3. P2 waits for its launcher to finish and GPUs 0-3 to be empty.'))

def queue(table,cards,label):
 env=dict(os.environ,HOST_PROFILE='h100',H200_ROOT=str(DATA),H200_GPUS=','.join(map(str,cards)))
 env.pop('HF_TOKEN',None)
 with (RUN/'queue.log').open('a') as log:
  log.write('\n'+now()+' recovery phase '+label+'\n');log.flush()
  return subprocess.run([PY,'-u','ops/h200/gpu_queue.py',str(table),'--gpus',env['H200_GPUS'],
   '--state',str(RUN/'queue'),'--port-base','25000'],cwd=CODE,env=env,
   stdout=log,stderr=subprocess.STDOUT).returncode

def run():
 if RUN==OLD or RUN.exists():raise RuntimeError('Recovery path must be new; no replay')
 if other_reservations()&{0,1}:raise RuntimeError('GPUs 0,1 reserved elsewhere')
 if any(gpu_memory()[g]>100 for g in (0,1)):raise RuntimeError('GPUs 0,1 occupied')
 # Verify only the pre-evaluation server startup failed; never replay an endpoint.
 gate=DATA/'fullft/gate_dev'
 files=[str(p.relative_to(gate)) for p in gate.rglob('*') if p.is_file()]
 if len(files)!=2 or {Path(p).name for p in files}!={'server.log','server_command.json'}:
  raise RuntimeError('Gate contains evaluation artifacts; manual endpoint accounting required')
 failed=gate.with_name('gate_dev_startup_failed_20261023T0530')
 if failed.exists():raise RuntimeError('Failure archive already exists')
 jobs=json.loads((OLD/'jobs.json').read_text())
 for j in jobs:
  if j['name'] in ['p3_gate_dev','p3_dev','p3_confirm']:j['gpus']=2
 # Confirm only hosting resource counts changed, not experiment commands.
 original=json.loads((OLD/'jobs.json').read_text())
 assert all(a['cmd']==b['cmd'] and a['after']==b['after'] for a,b in zip(jobs,original))
 RUN.mkdir();(RUN/'queue').mkdir()
 for name in ['p23_precheck','p3_full_s10']:
  source=OLD/'queue'/f'{name}.done'
  if not source.is_file():raise RuntimeError('Completed job marker missing')
  shutil.copy2(source,RUN/'queue'/source.name)
  log=OLD/'queue'/f'{name}.log'
  if log.exists():shutil.copy2(log,RUN/'queue'/log.name)
 for name in ['initial_provenance.json','bounds_summary.json','bounds_published.json']:
  if (OLD/name).exists():shutil.copy2(OLD/name,RUN/name)
 dump(RUN/'jobs.json',jobs);dump(RUN/'jobs_p3.json',jobs[:10])
 recovery=dict(created_utc=now(),previous_attempt=str(OLD),previous_partial_report='1ed742faefd4750fa6f8f7ce85f1d751ac6617b6',
  resumed_done=['p23_precheck','p3_full_s10'],failed_gate_archive=str(failed),prior_gate_artifacts=files,
  evaluation_endpoints_previously_completed=0,p3_gpus=[0,1],p2_gpus=[0,1,2,3],
  service_adaptation='Base and full policy on distinct assigned GPUs, 0.75 utilization each; decoding/panel/contracts unchanged.',
  prior_failure='Gate assigned physical GPU 2 while stopclock rem2 was running on GPUs 2,3; cache allocation failed.',
  stopclock_launcher=str(STOPCLOCK),p2_wait='Require stopclock command.exit, empty GPUs 0-3, no competing reservation.')
 dump(RUN/'recovery.json',recovery)
 adaptations=json.loads((OLD/'execution_adaptations.json').read_text())
 dump(RUN/'execution_adaptations.json',dict(previous=adaptations,recovery=recovery))
 gate.rename(failed)
 (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
 dump(RUN/'launch.json',dict(started_utc=now(),phase='P3 recovery',gpus=[0,1],jobs=len(jobs),jobs_sha256=sha(RUN/'jobs.json')))
 reserve([0,1],'P8 recovery: P3 on 0,1; do not use stopclock 2,3')
 rc=1
 try:
  rc=queue(RUN/'jobs_p3.json',[0,1],'P3')
  if rc==0:
   reserve([],'P3 complete; waiting for stopclock 2,3 before 4-card P2')
   while True:
    memory=gpu_memory()
    ready=(STOPCLOCK/'command.exit').exists() and not(other_reservations()&{0,1,2,3}) and all(memory[g]<=100 for g in (0,1,2,3))
    dump(RUN/'resource_wait.json',dict(checked_utc=now(),ready=ready,memory_mib=memory,
      stopclock_done=(STOPCLOCK/'command.exit').exists(),other_reserved=sorted(other_reservations())))
    if ready:break
    time.sleep(30)
   reserve([0,1,2,3],'P8 P2 smoke-gated queue on released GPUs 0-3')
   rc=queue(RUN/'jobs.json',[0,1,2,3],'P2')
 finally:
  reserve([],'P8 recovery queue ended; resources released')
  dump(RUN/'queue_result.json',dict(exit_code=rc,finished_utc=now()))
  (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
 print('Recovery queue ended:',rc,flush=True)

if __name__=='__main__':run()
