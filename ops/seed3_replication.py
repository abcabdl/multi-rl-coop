"""Fixed-budget independent RL seed: two-round gate, ten rounds, behavior and learning."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ops.phase4_recovery import BASE, PY, V2, restored, timestamp, write
from ops.guarded_followup import conservative_window

ROOT=V2/'results/guarded_seed3_replication_20261004'
TRAIN=ROOT/'training'
PRIOR=V2/'results/guarded_sampling_validation_20261004'
SOURCES=['ops/seed3_replication.py','ops/seed3_rl_validation.py','ops/short_rl_window.py',
    'ops/guarded_followup.py','ops/rl_window.py','ops/gpu5_with_occupiers.py',
    'analysis/seeded_rl_validation.py','analysis/seeded_sampling_validation.py',
    'analysis/replay_seeded_rl.py','analysis/seeded_rl_skills.py','analysis/seeded_rl_readout.py',
    'analysis/replay_behavior_panel.py','analysis/matched_learning_check.py',
    'eval/seed3_learning_check.py','eval/eval_adapters.py','eval/phase2_runner.py',
    'reports/P4_CLOSURE_SEED3_20261004.md', 'analysis/seed3_replication_comparison.py']


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def preflight():
    assert json.loads((PRIOR/'queued_followup_pipeline/state.json').read_text())['analysis_completed']
    prev=V2/'results/guarded_small_transfer_20261004'
    state=json.loads((prev/'state.json').read_text())
    assert state['status']=='completed' and state['analysis_completed']
    for gpu in (0,1):restored(prev/f'gpu{gpu}/handoff',gpu)
    contract=json.loads((PRIOR/'own_c0_s1/run/training_contract.json').read_text())
    assert all(digest(V2/n)==h for n,h in contract['source_sha256'].items())
    from ops.seed3_rl_validation import small_health
    from ops.full_sampling_readout import build_manifest
    from eval.seed3_learning_check import tasks
    assert len(small_health()['tasks'])==66 and len(build_manifest()['tasks'])==144 and len(tasks())==96
    return dict(training_source_sha256=contract['source_sha256'],
                execution_source_sha256={n:digest(V2/n) for n in SOURCES},
                health_tasks=66,behavior_items=432,learning_episodes=576,seed=3,fixed_target=10)


def command(args,log):
    with log.open('x') as f:
        subprocess.run([PY,'-u',*args],cwd=V2,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',SPLITORDER_DISPLAY='v3'),
            stdout=f,stderr=subprocess.STDOUT,check=True)


def audit(target):
    for module,extra in (
        ('analysis.seeded_rl_validation',[]),
        ('analysis.seeded_sampling_validation',[]),
        ('analysis.replay_seeded_rl',['--output',str(TRAIN/f'replay_it{target:04d}')]),
    ):
        command(['-m',module,str(TRAIN),*extra],ROOT/f'{module.rsplit(".",1)[-1]}_{target:04d}.log')
    state=json.loads((TRAIN/'state.json').read_text())
    assert state['seed']==3 and state['target']==target and state['status']=='completed_health_pass'
    assert json.loads((TRAIN/'sampling_verification.json').read_text())['all_probability_gates_passed']
    replay=json.loads((TRAIN/f'replay_it{target:04d}/verification.json').read_text())
    assert replay['llm_episodes_missing_partner_trace']==0
    assert sum(r.get('scripted_episodes_replayed',0)+r.get('llm_episodes_replayed',0) for r in replay['records'])==256*target
    initial={};streams={};oldstreams={}
    for arm in ('own_c0','team_c0'):
        run=TRAIN/f'{arm}_s3/run';old=PRIOR/f'{arm}_s1/run'
        a=json.loads((run/'training_contract.json').read_text());b=json.loads((old/'training_contract.json').read_text())
        assert a.pop('seed')==3 and b.pop('seed')==1 and a==b
        initial[arm]=digest(run/'adapters/it0000/adapter_model.safetensors')
        assert initial[arm]!=digest(old/'adapters/it0000/adapter_model.safetensors')
        streams[arm]=[];oldstreams[arm]=[]
        for k in range(1,target+1):
            for folder,sink in ((run,streams[arm]),(old,oldstreams[arm])):
                with gzip.open(folder/f'rollouts/it{k:04d}.jsonl.gz','rt') as f:
                    sink.append([json.loads(line)['task'] for line in f])
        assert streams[arm]!=oldstreams[arm]
        for gpu,kind in ((0,'server_handoff'),(1,'train_handoff')):
            restored(TRAIN/f'{arm}_s3/chunk_{target:04d}/{kind}',gpu)
    assert initial['own_c0']==initial['team_c0'] and streams['own_c0']==streams['team_c0']
    write(TRAIN/f'independent_seed_it{target:04d}.json',dict(seed=3,reference_seed=1,
        contract_identical_except_seed=True,initial_sha256=initial,
        same_initial_weights_within_pair=True,different_initial_weights_between_seeds=True,
        same_task_stream_within_pair=True,different_task_stream_between_seeds=True))


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preflight',action='store_true');args=p.parse_args()
    cert=preflight()
    if args.preflight:
        print(json.dumps(cert));return
    ROOT.mkdir(exist_ok=False)
    state=dict(status='registered',started_at=timestamp(),pid=os.getpid(),stages=[],
        final_test_used=False,seed=3,fixed_target=10,registration=cert)
    write(ROOT/'registration.json',state);write(ROOT/'state.json',state)
    try:
        preserved={}
        for target in (2,10):
            assert all(digest(V2/n)==h for n,h in cert['execution_source_sha256'].items())
            state.update(status='running',current_stage=f'train{target}',updated_at=timestamp());write(ROOT/'state.json',state)
            command(['-m','ops.seed3_rl_validation','--output',str(TRAIN),'--seed','3',
                     '--target',str(target),'--conservative-server'],ROOT/f'train{target}.log')
            state['current_stage']=f'audit{target}';write(ROOT/'state.json',state)
            audit(target)
            if target==2:
                preserved={str(p):digest(p) for p in TRAIN.glob('*_s3/checkpoints/it0002/*')}
                assert preserved;write(ROOT/'preserved_it0002_sha256.json',preserved)
            else:
                assert all(digest(Path(p))==h for p,h in preserved.items())
            state['stages'].append(dict(stage=f'train{target}',status='completed_and_audited',at=timestamp()))
            write(ROOT/'state.json',state)
        command(['-m','analysis.seeded_rl_skills',str(TRAIN),'--output',str(TRAIN/'skills_it0010')],ROOT/'skills.log')
        from ops.full_sampling_readout import build_manifest
        from analysis.seeded_rl_readout import analyze as behavior
        readout=ROOT/'readout';readout.mkdir()
        write(readout/'manifest.json',build_manifest())
        write(readout/'state.json',dict(status='running'))
        specs=[['base_full=BASE',f'own_full10={TRAIN}/own_c0_s3/checkpoints/it0010'],
               [f'team_full10={TRAIN}/team_c0_s3/checkpoints/it0010']]
        state['current_stage']='readout432';write(ROOT/'state.json',state)
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs=[pool.submit(conservative_window,g,readout/f'gpu{g}',19880+g,
                    [PY,'-m','eval.eval_adapters','--base',BASE,'--manifest',str(readout/'manifest.json'),
                     '--output',str(readout/f'gpu{g}/eval'),'--concurrency','1',*specs[g]]) for g in (0,1)]
                codes=[j.result() for j in jobs]
        write(readout/'state.json',dict(status='completed',exit_codes=codes))
        result=behavior(readout,TRAIN,V2)
        command(['-m','analysis.replay_behavior_panel',str(readout),'--output',str(readout/'original_response_replay'),
                 '--endpoints','base_full','own_full10','team_full10'],ROOT/'behavior_replay.log')
        write(readout/'state.json',dict(status='completed',exit_codes=codes,analysis_completed=True,
             base_repeat_flag=result['base_repeat']['engineering_flag']))
        state['stages'].append(dict(stage='readout432',status='completed',at=timestamp()))
        if result['base_repeat']['engineering_flag']:raise RuntimeError('same-backend Base repeat flagged; learning deferred for diagnosis')
        learning=ROOT/'learning';learning.mkdir()
        state['current_stage']='learning576';write(ROOT/'state.json',state)
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            conservative_window(0,learning/'window',19882,[PY,'-m','eval.seed3_learning_check','--seed','3',
                '--base',BASE,'--training',str(TRAIN),'--output',str(learning/'eval')])
        from analysis.matched_learning_check import analyze
        analyze(learning)
        write(learning/'state.json',dict(status='completed',analysis_completed=True))
        state['stages'].append(dict(stage='learning576',status='completed',at=timestamp()))
        state.update(status='comparison_pending',analysis_completed=True,current_stage='comparison');write(ROOT/'state.json',state)
        command(['-m','analysis.seed3_replication_comparison'],ROOT/'comparison.log')
        state.update(status='completed',current_stage='done',ended_at=timestamp())
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_at']=timestamp();write(ROOT/'state.json',state)


if __name__=='__main__':main()
