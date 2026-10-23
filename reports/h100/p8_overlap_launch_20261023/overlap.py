"""Overlap P2 with P3 using disjoint GPUs after the user's parallelism authorization."""
from common import *
import signal,time

RESERVATION=ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json'
OLD_DRIVER=2038705
OLD_QUEUE=2040063

def atomic(path,value):
 temporary=path.with_name(path.name+'.next');dump(temporary,value);temporary.replace(path)

def reserve(cards,state):
 atomic(RESERVATION,dict(project='multi-rl-coop',updated_utc=now(),active_gpus=cards,reserved_gpus=cards,
  state=state,run_plan=str(RUN/'jobs_overlap.json'),
  note='Latest user authorization: maximize parallel execution on all released GPUs. P2 smoke uses 0-3 while P3 uses 4-7.'))

def status(pid):
 p=Path(f'/proc/{pid}/stat')
 if not p.exists():raise RuntimeError('Live P3 receipt disappeared; do not infer exit status')
 s=p.read_text();f=s[s.rfind(')')+2:].split()
 return f[0],int(f[49])

def identity(pid,expected):
 cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
 if expected not in cmd:raise RuntimeError('PID identity mismatch: '+str(pid))
 return cmd

def launch(table,control,port,log):
 env=dict(os.environ,HOST_PROFILE='h100',H200_ROOT=str(DATA));env.pop('HF_TOKEN',None)
 return subprocess.Popen([PY,'-u','ops/h200/gpu_queue.py',str(table),'--gpu-control',str(control),
  '--state',str(RUN/'queue'),'--port-base',str(port)],cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)

def main():
 if (RUN/'overlap_launch.json').exists() or (RUN/'queue_result.json').exists():raise RuntimeError('Refuse duplicate overlap launch')
 if not Path('/data/fd/zhangrunzhe/stopclock/results/h200/rem2_20261023T040719Z/command.exit').exists():
  raise RuntimeError('Stopclock has not finished')
 memory={int(a):int(b) for a,b in (s.split(',') for s in output([
  'nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).splitlines())}
 if any(memory[g]>100 for g in (0,1,2,3)):raise RuntimeError('P2 cards are not free')
 for p in ROOT.glob('*GPU_RESERVATION*.json'):
  if p==RESERVATION:continue
  v=json.loads(p.read_text())
  if (set(v.get('active_gpus',[]))|set(v.get('reserved_gpus',[])))&set(range(8)):
   raise RuntimeError('Competing project reservation')
 for table in ['/proc/net/tcp','/proc/net/tcp6']:
  for line in Path(table).read_text().splitlines()[1:]:
   f=line.split()
   if f[3]=='0A' and 27000<=int(f[1].split(':')[-1],16)<=27150:raise RuntimeError('P2 port range occupied')
 identity(OLD_DRIVER,'p8_20261023/parallel.py');identity(OLD_QUEUE,'ops/h200/gpu_queue.py')
 # Freeze CPU scheduling only. Existing training children continue running normally.
 os.kill(OLD_QUEUE,signal.SIGSTOP)
 children=[]
 for pid in Path(f'/proc/{OLD_QUEUE}/task/{OLD_QUEUE}/children').read_text().split():
  cmd=identity(int(pid),'train_full.sh qwen8b team_c0')
  seed=next((s for s in (11,12) if f'team_c0 {s} 20' in cmd),None)
  if seed is None:raise RuntimeError('Unexpected active job during handoff')
  children.append(dict(pid=int(pid),job=f'p3_full_s{seed}',gpus=[4,5] if seed==11 else [6,7]))
 if len(children)!=2 or len({c['job'] for c in children})!=2:raise RuntimeError('Expected both live P3 jobs')
 jobs=json.loads((RUN/'jobs.json').read_text())
 overlapping=json.loads(json.dumps(jobs))
 smoke=next(j for j in overlapping if j['name']=='p2_smoke')
 assert smoke['after']==['p23_precheck','p3_readout']
 smoke['after']=['p23_precheck']
 assert all(a['cmd']==b['cmd'] and a['gpus']==b['gpus'] and
  (a['after']==b['after'] or a['name']=='p2_smoke') for a,b in zip(jobs,overlapping))
 dump(RUN/'jobs_overlap.json',overlapping)
 dump(RUN/'jobs_p3_overlap.json',overlapping[:10])
 dump(RUN/'jobs_p2_overlap.json',[overlapping[0]]+overlapping[10:])
 atomic(RUN/'gpu_control_p2.json',dict(gpus=[0,1,2,3],updated_utc=now()))
 atomic(RUN/'gpu_control_p3.json',dict(gpus=[4,5,6,7],updated_utc=now()))
 receipt=dict(started_utc=now(),p3_live_children=children,p2_initial_gpus=[0,1,2,3],p3_gpus=[4,5,6,7],
  eventual_p2_gpus=list(range(8)),user_authorization='Maximize parallel use; user confirmed GPUs 0-3 are now free',
  scheduling_change='Remove only the P3-readout scheduling prerequisite from P2 smoke. P2 smoke checks and all experiment commands, seeds, contracts, thresholds, and evaluation counts are unchanged.',
  cpu_scheduler_paused=OLD_QUEUE,original_driver=OLD_DRIVER,no_training_interrupted=True)
 dump(RUN/'overlap_launch.json',receipt)
 reserve(list(range(8)),'P8 P2 smoke on 0-3 concurrent with unchanged P3 training on 4-7')
 with (RUN/'queue.log').open('a') as log:
  log.write(now()+' user-authorized P2/P3 overlap; P2 0-3, P3 4-7\n');log.flush()
  p2=launch(RUN/'jobs_p2_overlap.json',RUN/'gpu_control_p2.json',27000,log)
  p3=None;adopted={};p3_finished=False
  while True:
   for child in children:
    if child['job'] in adopted:continue
    state,raw=status(child['pid'])
    if state!='Z':continue
    code=os.waitstatus_to_exitcode(raw)
    adopted[child['job']]=dict(**child,finished_utc=now(),raw_wait_status=raw,exit_code=code)
    marker=RUN/'queue'/(child['job']+('.done' if code==0 else '.failed'))
    if marker.exists():raise RuntimeError('Existing terminal marker during adoption')
    marker.write_text(str(time.time()))
    log.write(now()+f" {child['job']} adopted actual exit {code} (gpus {','.join(map(str,child['gpus']))})\n");log.flush()
    dump(RUN/'overlap_p3_exit_receipts.json',adopted)
   if len(adopted)==2 and p3 is None:
    # Retire CPU-only orchestration only after all its training children exited.
    identity(OLD_DRIVER,'p8_20261023/parallel.py');identity(OLD_QUEUE,'ops/h200/gpu_queue.py')
    os.kill(OLD_DRIVER,signal.SIGTERM)
    os.kill(OLD_QUEUE,signal.SIGTERM);os.kill(OLD_QUEUE,signal.SIGCONT)
    p3=launch(RUN/'jobs_p3_overlap.json',RUN/'gpu_control_p3.json',25000,log)
   if p3 is not None and p3.poll() is not None and not p3_finished:
    p3_finished=True
    # Dedicated P3 queues have exited; its former GPUs can now join P2.
    atomic(RUN/'gpu_control_p2.json',dict(gpus=list(range(8)),updated_utc=now()))
    dump(RUN/'overlap_p3_finished.json',dict(finished_utc=now(),exit_code=p3.returncode,p2_gpus=list(range(8))))
    reserve(list(range(8)),'P3 queue ended; P2 can run two four-card jobs concurrently, still smoke-gated')
   if p3_finished and p2.poll() is not None:break
   time.sleep(5)
  rc=0 if p3.returncode==0 and p2.returncode==0 else 1
  dump(RUN/'overlap_queue_receipts.json',dict(p3_exit_code=p3.returncode,p2_exit_code=p2.returncode,finished_utc=now()))
 reserve([],'P8 overlapping queues ended; all resources released')
 (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
 dump(RUN/'queue_result.json',dict(exit_code=rc,finished_utc=now(),execution='user-authorized P2/P3 overlap'))
 print('Overlapping queues ended:',rc,flush=True)

if __name__=='__main__':main()
