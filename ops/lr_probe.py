"""Fixed two-update LR-only probe with replay, gates and automatic resource restoration."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from eval.lr_probe import manifest, NAMES
from eval.phase2_manifest import validate_manifest
from ops.small_cost_validation import build_manifest
from ops.short_rl_window import run_pilot_chunk
from ops.guarded_followup import conservative_window
from ops.phase4_recovery import ARMS, BASE, PY, V2, restored, timestamp, write

NAME='guarded_lr_probe2_20261004'
OLD='guarded_small_cost_20261004'
PROTOCOL='reports/P4_LR_PROBE2_20261004.md'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def health_manifest(v2):
    m=build_manifest(v2)
    rows=[r for r in m['tasks'] if r['block']=='A_L2']
    assert len(rows)==16
    return validate_manifest(dict(m,tasks=rows,counts={'A_L2':16},purpose='lr_probe_Solo_health',
                                  protocol='P4_LR_PROBE2_20261004'))


def preflight(v2):
    import torch
    from safetensors.torch import load_file
    old=v2/'results'/OLD
    state=json.loads((old/'state.json').read_text())
    assert state['status']=='completed' and state['analysis_completed']
    assert all(s['health']['passed'] for s in state['stages'])
    weights=json.loads((v2/'results/unified_evidence_20261004/retained_cost_weights.json').read_text())
    assert weights['initial_adapters_equal']
    evidence=json.loads((v2/'results/unified_evidence_20261004/evidence_matrix.json').read_text())
    assert all(x['updates_gradient_clipped']==0 for x in evidence['optimizer'].values())
    adapters={};contracts={};initial={};retained={}
    for arm in ('own_cost','team_cost'):
        folder=old/f'{arm}_s1'
        c=json.loads((folder/'run/training_contract.json').read_text())
        assert c['arm']==arm and c['seed']==1 and c['lr']==3e-6
        assert c['model_path']==BASE and c['sigma']==ARMS[arm]
        assert c['minibatches']==1 and c['max_turns_per_episode']==3
        for name,h in c['source_sha256'].items():assert sha(v2/name)==h,name
        contracts[arm]=c
        for gpu,part in ((0,'server_handoff'),(1,'train_handoff')):
            assert restored(folder/f'chunk_0002/{part}',gpu)['job_exit_code']==0
        assert json.loads((folder/'chunk_0002/backend_verification.json').read_text())['conservative']
        att=json.loads((folder/f'chunk_0002/eval/run_{arm}_s1_it0002/lora_attestation.json').read_text())
        path=folder/'run/adapters/it0002'
        assert {n:sha(path/n) for n in att['adapter_sha256']}==att['adapter_sha256']
        adapters[arm.split('_')[0]+'3']=dict(adapter=str(path),sha256=att['adapter_sha256'])
        initial[arm]=load_file(str(folder/'run/adapters/it0000/adapter_model.safetensors'))
        for it in (0,2):
            for n in ('adapter_model.safetensors','adapter_config.json','optimizer.pt'):
                p=folder/f'run/adapters/it{it:04d}'/n;retained[str(p)]=sha(p)
        for n in ('training_contract.json','iterations.jsonl'):
            p=folder/'run'/n;retained[str(p)]=sha(p)
    assert all(torch.equal(initial['own_cost'][k],initial['team_cost'][k]) for k in initial['own_cost'])
    paths=[PROTOCOL,'ops/lr_probe.py','eval/lr_probe.py','analysis/lr_probe.py','analysis/lr_probe_training.py',
           'analysis/cost_learning_check_v2.py','eval/cost_learning_check.py','ops/small_cost_validation.py',
           'analysis/replay_short_rl.py','analysis/small_first_diagnosis.py','analysis/replay_behavior_panel.py',
           'ops/phase4_recovery.py','ops/short_rl_window.py','ops/rl_window.py','ops/gpu5_with_occupiers.py',
           'ops/guarded_followup.py','eval/eval_adapters.py','eval/phase2_runner.py','eval/phase2_manifest.py',
           'eval/summarize_endpoint.py','partners/local_partner.py','analysis/quick_spillover.py',
           'analysis/retained_cost_weights.py']
    sources={n:sha(v2/n) for n in paths}
    sources.update(contracts['own_cost']['source_sha256'])
    # Low-rank Frobenius identity used in CPU diagnosis, checked on a small dense example.
    a=torch.arange(15,dtype=torch.float64).reshape(3,5)/10
    b=torch.arange(12,dtype=torch.float64).reshape(4,3)/10
    assert torch.allclose((b@a).square().sum(),((b.T@b)*(a@a.T)).sum())
    return dict(reference_lr=3e-6,candidate_lr=6e-6,seed=1,updates=2,
        changed_factor='lr only; all other training contract fields identical',training_episodes=512,
        objective_episodes=320,health_episodes=48,source_sha256=sources,old_contracts=contracts,
        retained_sha256=retained,reference_endpoints=adapters,objective_manifest=manifest(),
        health_manifest=health_manifest(v2),no_automatic_extension=True,final_test_used=False)


def health_gate(rows,summary,base):
    failures=[]
    if [r['iteration'] for r in rows]!=[1,2]:failures.append('not exactly2 updates')
    for r in rows:
        for f,limit in [('kl',.5),('sampler_logprob_abs_mean',.05)]:
            if not math.isfinite(r[f]) or r[f]>limit:failures.append(f'{f} failed')
        if not all(math.isfinite(x) for x in r['grad_norm']):failures.append('nonfinite gradient')
        if not r['grad_norm'] or max(r['grad_norm'])<=0:failures.append('no gradient')
        if r['groups']==r['zero_variance_groups']:failures.append('no reward signal')
        if r['prompt_token_mismatches'] or r['sampler_compared_tokens']<=0:failures.append('probability coverage')
    for s in (summary,base):
        if any(s['coverage'][k]!=16 for k in ('planned','completed','status_ok')):failures.append('health coverage')
        if s['action_format']['value'] is None or s['action_format']['value']<.95:failures.append('format below95%')
    solo=summary['A_L2']['own_completed']['value'];ref=base['A_L2']['own_completed']['value']
    if solo<ref-.25:failures.append('Solo decline greater25pp')
    return dict(passed=not failures,failures=failures,solo=solo,base_solo=ref,
                format=summary['action_format']['value'],scope='engineering gate, not objective learning')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preflight',action='store_true')
    args=p.parse_args();cert=preflight(V2)
    if args.preflight:print(json.dumps(cert));return
    out=V2/'results'/NAME
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        state=dict(status='registered',pid=os.getpid(),started_at=timestamp(),stages=[],registration=cert)
        write(out/'registration.json',state);write(out/'state.json',state)
        write(out/'manifest.json',cert['objective_manifest']);write(out/'health_manifest.json',cert['health_manifest'])
        try:
            specs=dict(base=None,**cert['reference_endpoints'])
            for arm in ('own_cost','team_cost'):
                assert all(sha(V2/n)==h for n,h in cert['source_sha256'].items())
                folder=out/f'{arm}_s1';folder.mkdir()
                label=arm.split('_')[0];endpoint=label+'6_health'
                healthspecs=['base_health=BASE'] if label=='own' else []
                healthspecs.append(f'{endpoint}={folder}/run/adapters/it0002')
                train=[PY,'-u','-m','train.grpo','--mode','train','--arm',arm,'--seed','1',
                    '--iterations','2','--sigma',str(ARMS[arm]),'--model-path',BASE,
                    '--server','http://127.0.0.1:19100','--output',str(folder/'run'),
                    '--lr','6e-6','--max-turns-per-episode','3']
                ev=[PY,'-m','eval.eval_adapters','--base',BASE,'--manifest',str(out/'health_manifest.json'),
                    '--output',str(folder/'chunk_0002/eval'),'--concurrency','1',*healthspecs]
                write(folder/'next_worker.json',dict(train=train,eval=ev))
                state.update(status='running',current_arm=arm,current_stage='train2_and_health',updated_at=timestamp())
                write(out/'state.json',state)
                run_pilot_chunk(folder,arm,ARMS[arm],2,out/'health_manifest.json',19100,conservative=True)
                contract=json.loads((folder/'run/training_contract.json').read_text())
                expected=dict(cert['old_contracts'][arm],lr=6e-6);assert contract==expected
                from safetensors.torch import load_file
                import torch
                old=V2/'results'/OLD/f'{arm}_s1/run'
                aa=load_file(str(old/'adapters/it0000/adapter_model.safetensors'))
                bb=load_file(str(folder/'run/adapters/it0000/adapter_model.safetensors'))
                assert aa.keys()==bb.keys() and all(torch.equal(aa[k],bb[k]) for k in aa)
                from analysis.lr_probe_training import audit_arm
                audit=audit_arm(out,arm)
                prior=json.loads((V2/'results'/OLD/f'{arm}_s1/training_audit.json').read_text())
                assert audit['task_stream']==prior['task_stream']
                write(folder/'training_audit.json',audit)
                rows=[json.loads(s) for s in (folder/'run/iterations.jsonl').read_text().splitlines()]
                summary=json.loads((folder/f'chunk_0002/eval/summary_{endpoint}.json').read_text())
                base=json.loads((out/'own_cost_s1/chunk_0002/eval/summary_base_health.json').read_text())
                gate=health_gate(rows,summary,base);write(folder/'health_gate.json',gate)
                from analysis.quick_spillover import load_run
                from analysis.replay_behavior_panel import replay_file
                for name in (['base_health',endpoint] if label=='own' else [endpoint]):
                    healthroot=folder/f'chunk_0002/eval/run_{name}'
                    healthrows=load_run(healthroot)
                    assert len(healthrows)==16
                    receipt=replay_file(healthroot/'A_L2/trace.jsonl')
                    assert receipt['episodes']==16
                    write(folder/f'health_replay_{name}.json',receipt)
                state['stages'].append(dict(arm=arm,health=gate,audited_episodes=256,ended_at=timestamp()))
                write(out/'state.json',state)
                if not gate['passed']:raise RuntimeError(str(gate['failures']))
                path=folder/'run/adapters/it0002'
                specs[label+'6']=dict(adapter=str(path),sha256={n:sha(path/n) for n in
                                      ('adapter_config.json','adapter_model.safetensors')})
            assert tuple(specs)==NAMES
            write(out/'endpoints.json',specs)
            state.update(current_stage='objective320',current_arm=None,updated_at=timestamp());write(out/'state.json',state)
            conservative_window(0,out/'objective_window',19865,[PY,'-m','eval.lr_probe','--base',BASE,
                '--manifest',str(out/'manifest.json'),'--endpoints',str(out/'endpoints.json'),'--output',str(out/'eval')])
            from analysis.lr_probe import analyze
            result=analyze(out)
            if any(result['endpoints'][n]['format_rate']<.95 for n in ('base','own6','team6')):
                raise RuntimeError('objective format gate below95%')
            assert all(sha(Path(p))==h for p,h in cert['retained_sha256'].items())
            assert all(sha(V2/n)==h for n,h in cert['source_sha256'].items())
            state.update(status='completed',analysis_completed=True,training_episodes_replayed=512,
                         objective_episodes_replayed=320,health_episodes_replayed=48,
                         retained_files_unchanged=True,no_queued_followup=True,current_stage='done')
        except Exception as exc:
            state.update(status='failed',error=f'{type(exc).__name__}: {exc}',no_queued_followup=True)
            raise
        finally:
            state['ended_at']=timestamp();write(out/'state.json',state)


if __name__=='__main__':main()
