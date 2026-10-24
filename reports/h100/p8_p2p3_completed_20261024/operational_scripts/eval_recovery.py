"""Complete only the unstarted P2 B evaluation after a service-directory collision."""
from common import *
import shutil,time

PREVIOUS=DATA/'p8_storage_recovery_20261023'
RESERVATION=ROOT/'MULTI_RL_GPU_RESERVATION_20261022.json'

def reserve(active):
    cards=[0,1] if active else []
    temporary=RESERVATION.with_name(RESERVATION.name+'.eval_next')
    dump(temporary,dict(project='multi-rl-coop',updated_utc=now(),active_gpus=cards,reserved_gpus=cards,
        released_gpus=[g for g in range(8) if g not in cards],
        state='Only P2 unstarted B evaluation on 0,1; all training complete; no GPU expansion',
        run_plan=str(RUN/'jobs.json')))
    temporary.replace(RESERVATION)

def snapshot():
    return {str(p.relative_to(DATA)):sha(p) for name in ['qwen32b/dev','qwen32b/confirm_A']
            for p in (DATA/name).iterdir() if p.is_file() and (p.name.endswith('.gz') or p.name.endswith('_summary.json'))}

def main():
    if RUN.exists():raise RuntimeError('Refuse duplicate evaluation recovery')
    memory={int(a):int(b) for a,b in (s.split(',') for s in output([
        'nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits']).splitlines())}
    assert all(memory[g]<=100 for g in (0,1)), 'Required cards occupied'
    for path in ROOT.glob('*GPU_RESERVATION*.json'):
        if path==RESERVATION:continue
        value=json.loads(path.read_text())
        assert not(set(value.get('active_gpus',[]))|set(value.get('reserved_gpus',[])))&{0,1}, str(path)
    for table in ['/proc/net/tcp','/proc/net/tcp6']:
        for line in Path(table).read_text().splitlines()[1:]:
            fields=line.split()
            assert not(fields[3]=='0A' and 30000<=int(fields[1].split(':')[-1],16)<=30150), 'Port occupied'
    assert json.loads((PREVIOUS/'queue_result.json').read_text())['exit_code']==1
    error=(PREVIOUS/'queue/p2_dev_B.log').read_text()
    assert 'FileExistsError' in error and 'output.mkdir' in error
    dev=DATA/'qwen32b/dev';confirm=DATA/'qwen32b/confirm_B'
    for name in ('base_b','own_s10','bal_s10'):
        assert not list(dev.glob(name+'_*.gz')) and not (dev/(name+'_summary.json')).exists()
    assert not list(confirm.glob('*.gz')) and not list(confirm.glob('*_summary.json'))
    expected={'p23_precheck','p2_smoke','p2_team_c0_s10','p2_own_recip_s10','p2_own_c0_s10',
        'p2_team_c0_s11','p2_team_c0_s12','p2_dev_A','p2_confirm_A'}
    jobs=json.loads((PREVIOUS/'jobs_p2.json').read_text())
    assert {j['name'] for j in jobs}-expected=={'p2_dev_B','p2_confirm_B','p2_readout'}
    for name in expected:assert (PREVIOUS/'queue'/(name+'.done')).exists()
    RUN.mkdir();(RUN/'queue').mkdir()
    for name in ['initial_provenance.json','execution_adaptations.json','recovery.json','storage_migration.json',
        'storage_recovery.json','storage_validation.json','bounds_summary.json','bounds_published.json',
        'p2_smoke_gate.json','cpu_test_incident.json','serial_policy.json']:
        p=PREVIOUS/name
        if p.exists():shutil.copy2(p,RUN/name)
    shutil.copy2(PREVIOUS/'queue/p2_dev_B.log',RUN/'original_p2_dev_B_failure.log')
    for name in expected:shutil.copy2(PREVIOUS/'queue'/(name+'.done'),RUN/'queue'/(name+'.done'))
    dump(RUN/'jobs.json',jobs);dump(RUN/'gpu_control.json',dict(gpus=[0,1]))
    before=snapshot();dump(RUN/'completed_evaluation_sha256_before.json',before)
    receipt=dict(started_utc=now(),previous_run=str(PREVIOUS),
        original_failure='P2 dev A/B launched in the same second and requested the same serve_TIMESTAMP directory; B failed before any serving or sampling',
        fix='Service directories include JOB_NAME, nanosecond timestamp and shell PID in eval_dev.sh/eval_confirm.sh',
        jobs_to_execute=['p2_dev_B','p2_confirm_B','p2_readout'],completed_jobs_adopted=sorted(expected),
        no_completed_evaluation_repeated=True,no_training_launched=True,gpus=[0,1],
        previous_partial_report=json.loads((PREVIOUS/'published.json').read_text()))
    dump(RUN/'eval_recovery.json',receipt)
    reserve(True)
    env=dict(os.environ,HOST_PROFILE='h100',H200_ROOT=str(DATA),PY=PY,
        COOP_CACHE='/data/fd/H100_2_zhangrunzhe/cache',COOP_WORKSPACE='/data/fd/H100_2_zhangrunzhe',
        COOP_VLLM_PY='/data/fd/H100_2_zhangrunzhe/.venv-vllm/bin/python')
    env.pop('HF_TOKEN',None)
    with (RUN/'queue.log').open('a') as log:
        proc=subprocess.Popen([PY,'-u','ops/h200/gpu_queue.py',str(RUN/'jobs.json'),
            '--gpu-control',str(RUN/'gpu_control.json'),'--state',str(RUN/'queue'),'--port-base','30000'],
            cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
        dump(RUN/'launch.json',dict(started_utc=now(),controller_pid=os.getpid(),queue_pid=proc.pid))
        rc=proc.wait()
    reserve(False)
    changed=[name for name,value in before.items() if sha(DATA/name)!=value]
    dump(RUN/'completed_evaluation_unchanged.json',dict(passed=not changed,changed_files=changed,
        checked_utc=now(),files=len(before)))
    (RUN/'local_adaptations.patch').write_text(output(['git','diff','--binary'],cwd=CODE)+'\n')
    dump(RUN/'queue_result.json',dict(exit_code=rc if not changed else 1,finished_utc=now(),
        execution='Complete unstarted P2 B dev/confirm evaluation and readout only; completed A data unchanged'))
    import finish
    finish.main()

if __name__=='__main__':main()
