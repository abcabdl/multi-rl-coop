"""Keep existing jobs running, disable GPU expansion, and release P3 cards after completion."""
from common import *
import signal,time

RESERVATION=ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json'

def atomic(path,value):
 temporary=path.with_name(path.name+'.serial_next');dump(temporary,value);temporary.replace(path)

def state(pid):
 s=Path(f'/proc/{pid}/stat').read_text();f=s[s.rfind(')')+2:].split()
 return f[0],int(f[49])

def reserve(finished):
 cards=([0,1,2,3] if 'p2' not in finished else [])+([4,5] if 'p3' not in finished else [])
 atomic(RESERVATION,dict(project='multi-rl-coop',updated_utc=now(),active_gpus=cards,reserved_gpus=cards,
  released_gpus=[g for g in range(8) if g not in cards],
  state='P8 latest user policy: P2 serial on 0-3; P3 only 4,5 and releases them on completion',
  note='No automatic expansion. 6,7 released immediately; 4,5 released after P3.'))

def main():
 if (RUN/'serial_monitor_launch.json').exists():raise RuntimeError('Serial monitor already started')
 handoff=json.loads((RUN/'serial_handoff.json').read_text())
 parent=handoff['paused_cpu_controller']
 assert 'overlap.py' in Path(f'/proc/{parent}/cmdline').read_bytes().decode(errors='replace')
 assert state(parent)[0]=='T'
 for q in handoff['queues']:
  cmd=Path(f"/proc/{q['pid']}/cmdline").read_bytes().decode(errors='replace')
  assert f"jobs_{q['phase']}_overlap.json" in cmd
 assert json.loads((RUN/'gpu_control_p2.json').read_text())['gpus']==[0,1,2,3]
 assert json.loads((RUN/'gpu_control_p3.json').read_text())['gpus']==[4,5]
 dump(RUN/'serial_monitor_launch.json',dict(started_utc=now(),handoff=handoff,
  no_gpu_jobs_interrupted=True,policy=json.loads((RUN/'serial_policy.json').read_text())))
 finished={};reserve(finished)
 while len(finished)<2:
  for q in handoff['queues']:
   if q['phase'] in finished:continue
   status,raw=state(q['pid'])
   if status!='Z':continue
   code=os.waitstatus_to_exitcode(raw)
   finished[q['phase']]=dict(pid=q['pid'],exit_code=code,raw_wait_status=raw,finished_utc=now())
   dump(RUN/'serial_queue_receipts.json',finished)
   if q['phase']=='p3':
    dump(RUN/'overlap_p3_finished.json',dict(finished_utc=now(),exit_code=code,
     p2_gpus=[0,1,2,3],released_gpus=[4,5,6,7],automatic_expansion=False))
   with (RUN/'queue.log').open('a') as log:
    log.write(now()+f" {q['phase']} queue exit {code}; serial policy resource release\n")
   reserve(finished)
  if len(finished)<2:time.sleep(5)
 # Retire only the paused CPU expansion controller after its two queues exited.
 os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
 rc=0 if all(v['exit_code']==0 for v in finished.values()) else 1
 dump(RUN/'overlap_queue_receipts.json',dict(p3_exit_code=finished['p3']['exit_code'],
  p2_exit_code=finished['p2']['exit_code'],finished_utc=now(),final_resource_policy='P2 serial on 0-3'))
 (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
 dump(RUN/'queue_result.json',dict(exit_code=rc,finished_utc=now(),execution='P2 serial on 0-3; P3 releases 4-7'))
 print('Bounded queues ended',rc,flush=True)

if __name__=='__main__':main()
