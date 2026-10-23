"""Resume the bounded P8 queue after an external storage-root move; no new runs."""
from common import *
import shutil, signal, time

PREVIOUS=DATA/'p8_recovery_20261023'
RESERVATION=ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json'
OLD='/data/fd/zhangrunzhe'
NEW='/data/fd/H100_2_zhangrunzhe'

def atomic(path,value):
    temporary=path.with_name(path.name+'.storage_next')
    dump(temporary,value);temporary.replace(path)

def reserve(finished):
    cards=([0,1,2,3] if 'p2' not in finished else [])+([4,5] if 'p3' not in finished else [])
    atomic(RESERVATION,dict(project='multi-rl-coop',updated_utc=now(),active_gpus=cards,
        reserved_gpus=cards,released_gpus=[g for g in range(8) if g not in cards],
        state='Storage recovery: P2 serial 0-3; P3 evaluation 4,5 then release; never expand P2',
        run_plan=str(RUN/'jobs.json'),data_root=NEW))

def prepare():
    if RUN==PREVIOUS or RUN.exists():raise RuntimeError('Refuse duplicate recovery directory')
    valid=json.loads((PREVIOUS/'storage_validation.json').read_text())
    assert valid['passed'] and valid['resume_iteration']==7
    memory={int(a):int(b) for a,b in (s.split(',') for s in output([
        'nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).splitlines())}
    assert all(memory[g]<=100 for g in range(6)), 'Required cards are occupied'
    for path in ROOT.glob('*GPU_RESERVATION*.json'):
        if path==RESERVATION:continue
        value=json.loads(path.read_text())
        assert not (set(value.get('active_gpus',[]))|set(value.get('reserved_gpus',[])))&set(range(6)), str(path)
    for table in ['/proc/net/tcp','/proc/net/tcp6']:
        for line in Path(table).read_text().splitlines()[1:]:
            fields=line.split()
            assert not(fields[3]=='0A' and 28000<=int(fields[1].split(':')[-1],16)<=29150), 'Recovery port occupied'
    RUN.mkdir();(RUN/'queue').mkdir()
    for name in ['initial_provenance.json','execution_adaptations.json','recovery.json','storage_migration.json',
                 'storage_validation.json','bounds_summary.json','bounds_published.json','p2_smoke_gate.json',
                 'cpu_test_incident.json','serial_policy.json']:
        source=PREVIOUS/name
        if source.exists():shutil.copy2(source,RUN/name)
    adopted=[]
    for path in sorted((PREVIOUS/'queue').glob('*.done')):
        shutil.copy2(path,RUN/'queue'/path.name);adopted.append(path.stem)
    expected={'p23_precheck','p3_full_s10','p3_gate_dev','p3_ladder','p3_retry_s10','p3_full_s11','p3_full_s12','p2_smoke'}
    assert set(adopted)==expected, adopted
    # Archive only unfinished artifacts that conflict with exclusive creation during built-in resume.
    archive=DATA/'qwen32b/runs/team_c0_s10'/'interrupted_storage_move_20261023'
    archive.mkdir(exist_ok=False)
    run=DATA/'qwen32b/runs/team_c0_s10/run'
    partial=run/'rollouts/it0008.jsonl.gz'
    partial.rename(archive/partial.name)
    for path in run.glob('config_train_*.json'):shutil.copy2(path,archive/path.name)
    done=DATA/'fullft/dev/partner_done'
    done.rename(done.with_name('partner_done.storage_move_20261023'))
    retired=[]
    # Both former queue processes are already zombies: save actual exit status, retire CPU parent only.
    for pid in (2288260,2346043):
        path=Path(f'/proc/{pid}/stat')
        if not path.exists():continue
        raw=path.read_text();fields=raw[raw.rfind(')')+2:].split()
        assert fields[0]=='Z', f'Old queue {pid} is still live'
        retired.append(dict(pid=pid,raw_wait_status=int(fields[49]),exit_code=os.waitstatus_to_exitcode(int(fields[49]))))
    parent=Path('/proc/2288258/cmdline')
    if parent.exists() and b'p8_20261023/overlap.py' in parent.read_bytes():
        os.kill(2288258,signal.SIGTERM);os.kill(2288258,signal.SIGCONT)
    session='multi-rl-p8-recovery-finish-20261023'
    panes=subprocess.run(['tmux','list-panes','-t',session,'-F','#{pane_pid}'],capture_output=True,text=True)
    if panes.returncode==0:
        for pid in panes.stdout.split():
            cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
            assert b'queue_result.json' in cmd and b'p8_recovery_20261023' in cmd, 'Unexpected old finisher'
        check(['tmux','kill-session','-t',session])
    tables={}
    for phase in ('p2','p3'):
        jobs=json.loads((PREVIOUS/f'jobs_{phase}_overlap.json').read_text())
        for job in jobs:
            job['cmd']=job['cmd'].replace(OLD,NEW)
            if job['name']=='p2_team_c0_s10':
                job['cmd']='export COOP_WORKSPACE='+OLD+'; '+job['cmd']
            if job['name']=='p3_dev':
                job['cmd']='export DOSE_REUSE_EXISTING_L=1 JOB_NAME=storage_p3_dev; '+job['cmd']
        tables[phase]=jobs;dump(RUN/f'jobs_{phase}.json',jobs)
        dump(RUN/f'gpu_control_{phase}.json',dict(gpus=[0,1,2,3] if phase=='p2' else [4,5]))
    dump(RUN/'jobs.json',tables['p3']+[j for j in tables['p2'] if j['name']!='p23_precheck'])
    receipt=dict(started_utc=now(),previous_run=str(PREVIOUS),data_root=NEW,completed_jobs_adopted=adopted,
        former_queue_exits=retired,infrastructure_failure='External live move of data/environment root broke installed paths and queue files',
        p2_resume=dict(checkpoint_iteration=7,next_logical_iteration=8,weights_and_optimizer_verified=True,
            archived_interrupted_round8=str(archive/partial.name),original_model_path_preserved_via_symlink=True),
        p3_resume=dict(completed_base_endpoints_skipped=True,completed_lora_s10_L_reused=True,
            completed_L_sha256=valid['l_block_sha256'],new_manifest='manifest_storage_p3_dev.json'),
        policy='P2 serial on GPUs 0-3, P3 evaluation on 4,5 then release; never use 6,7',
        no_new_scientific_runs=True,no_contract_or_threshold_change=True,no_completed_evaluation_repeated=True)
    dump(RUN/'storage_recovery.json',receipt)
    (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
    reserve({})

def main():
    prepare()
    env=dict(os.environ,HOST_PROFILE='h100',H200_ROOT=str(DATA),PY=PY,
        COOP_CACHE=NEW+'/cache',COOP_WORKSPACE=NEW,COOP_VLLM_PY=NEW+'/.venv-vllm/bin/python')
    env.pop('HF_TOKEN',None)
    running={};finished={}
    with (RUN/'queue.log').open('a') as log:
        for phase,port in [('p2',28000),('p3',29000)]:
            proc=subprocess.Popen([PY,'-u','ops/h200/gpu_queue.py',str(RUN/f'jobs_{phase}.json'),
                '--gpu-control',str(RUN/f'gpu_control_{phase}.json'),'--state',str(RUN/'queue'),
                '--port-base',str(port)],cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
            running[phase]=proc
        dump(RUN/'launch.json',dict(started_utc=now(),queues={k:v.pid for k,v in running.items()},controller_pid=os.getpid()))
        while len(finished)<2:
            for phase,proc in running.items():
                if phase in finished or proc.poll() is None:continue
                finished[phase]=dict(pid=proc.pid,exit_code=proc.returncode,finished_utc=now())
                dump(RUN/'serial_queue_receipts.json',finished);reserve(finished)
                log.write(now()+f' {phase} ended exit={proc.returncode}; its reservation released\n');log.flush()
            if len(finished)<2:time.sleep(5)
    (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
    dump(RUN/'queue_result.json',dict(exit_code=0 if all(v['exit_code']==0 for v in finished.values()) else 1,
        finished_utc=now(),execution='Storage recovery; P2 serial 0-3 and P3 evaluation 4,5'))

if __name__=='__main__':main()
