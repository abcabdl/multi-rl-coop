"""Transfer CPU scheduling without interrupting a live training job, then expand idle GPUs."""
from common import *
import signal,time

RESERVATION=ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json'
STOPCLOCK=Path('/data/fd/zhangrunzhe/stopclock/results/h200/rem2_20261023T040719Z')
BASE_CARDS=[4,5,6,7,0,1]

def memory():
 return {int(a):int(b) for a,b in (s.split(',') for s in output([
  'nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).splitlines())}

def others():
 cards=set()
 for p in ROOT.glob('*GPU_RESERVATION*.json'):
  if p==RESERVATION:continue
  v=json.loads(p.read_text());cards.update(v.get('reserved_gpus',[]));cards.update(v.get('active_gpus',[]))
 return cards

def atomic(path,value):
 temporary=path.with_name(path.name+'.next')
 dump(temporary,value);temporary.replace(path)

def resources(cards,state):
 atomic(RUN/'gpu_control.json',dict(gpus=cards,updated_utc=now()))
 atomic(RESERVATION,dict(project='multi-rl-coop',updated_utc=now(),active_gpus=cards,reserved_gpus=cards,
  state=state,run_plan=str(RUN/'jobs.json'),note='User authorized parallel use of free GPUs 3-7. 2,3 join only after stopclock ends and their memory is free.'))

def stat(pid):
 p=Path(f'/proc/{pid}/stat')
 if not p.exists():raise RuntimeError('Original child receipt disappeared; do not infer success')
 s=p.read_text();f=s[s.rfind(')')+2:].split()
 return f[0],int(f[49])

def main():
 if (RUN/'parallel_launch.json').exists():raise RuntimeError('Parallel handoff already launched')
 handoff=json.loads((RUN/'parallel_handoff_pending.json').read_text())
 assert len(handoff['children'])==1
 child=handoff['children'][0]
 assert 'train_full.sh qwen8b team_c0 10 20' in child['cmd'] and 'team_c0_s10_lr' in child['cmd']
 if others()&set(BASE_CARDS):raise RuntimeError('Expanded cards reserved by another project')
 if any(memory()[g]>100 for g in [4,5,6,7]):raise RuntimeError('Expanded cards occupied')
 resources(BASE_CARDS,'P8 expanding scheduler: current training untouched; P3 seeds 11,12 will run concurrently')
 while True:
  state,code=stat(child['pid'])
  if state=='Z':break
  time.sleep(2)
 # This is the real shell wait status, not a result inferred from the iteration count.
 receipt=dict(finished_utc=now(),pid=child['pid'],raw_wait_status=code,
  exit_code=os.waitstatus_to_exitcode(code),job='p3_retry_s10',no_training_interrupted=True)
 dump(RUN/'parallel_handoff_receipt.json',receipt)
 # Only idle CPU orchestration processes are retired. Their GPU child has already exited.
 for pid,expected in [(handoff['driver_pid'],'recover.py'),(handoff['scheduler_pid'],'gpu_queue.py')]:
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace')
  if expected not in cmd:raise RuntimeError('Orchestration PID identity changed')
 os.kill(handoff['driver_pid'],signal.SIGTERM)
 os.kill(handoff['scheduler_pid'],signal.SIGTERM)
 os.kill(handoff['scheduler_pid'],signal.SIGCONT)
 marker=RUN/'queue'/('p3_retry_s10.done' if receipt['exit_code']==0 else 'p3_retry_s10.failed')
 if marker.exists():raise RuntimeError('Original child already has a terminal marker')
 marker.write_text(str(time.time()))
 with (RUN/'queue.log').open('a') as log:
  log.write(now()+f" p3_retry_s10 adopted actual exit {receipt['exit_code']} (gpus 0,1)\n")
  log.write(now()+' parallel queue start, initially GPUs '+','.join(map(str,BASE_CARDS))+'\n')
 dump(RUN/'parallel_launch.json',dict(started_utc=now(),initial_gpus=BASE_CARDS,
  eventual_gpus=list(range(8)),user_authorization='Use newly free GPUs 3-7 and maximize concurrency',
  stopclock_protection='2,3 withheld until current stopclock launcher completes and both GPUs are empty',
  commands_dependencies_seeds_thresholds_unchanged=True,handoff=receipt))
 env=dict(os.environ,HOST_PROFILE='h100',H200_ROOT=str(DATA));env.pop('HF_TOKEN',None)
 rc=1;cards=BASE_CARDS
 try:
  with (RUN/'queue.log').open('a') as log:
   proc=subprocess.Popen([PY,'-u','ops/h200/gpu_queue.py',str(RUN/'jobs.json'),
    '--gpus',','.join(map(str,cards)),'--gpu-control',str(RUN/'gpu_control.json'),
    '--state',str(RUN/'queue'),'--port-base','25000'],cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
   while proc.poll() is None:
    if len(cards)==6 and (STOPCLOCK/'command.exit').exists() and not(others()&{2,3}):
     m=memory()
     if m[2]<=100 and m[3]<=100:
      cards=BASE_CARDS+[2,3]
      resources(cards,'P8 parallel queue on eight released GPUs; P2 smoke gate preserved')
      dump(RUN/'gpu_expansion.json',dict(expanded_utc=now(),gpus=cards,memory_mib=m))
    time.sleep(5)
   rc=proc.returncode
 finally:
  resources([],'P8 parallel queue ended; all resources released')
  (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
  dump(RUN/'queue_result.json',dict(exit_code=rc,finished_utc=now(),execution='parallel resource expansion'))
 print('Parallel queue ended',rc,flush=True)

if __name__=='__main__':main()
