"""Fixed existing-endpoint packaging and scripted-partner transfer; no training."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path

from eval.phase2_manifest import validate_manifest
from ops.defector_small_transfer import manifest as script_manifest, preflight as script_preflight
from ops.guarded_followup import conservative_window
from ops.packaging_validation import canonical
from ops.phase4_recovery import BASE, PY, V2, restored, timestamp, write

ROOT = V2/'results/guarded_small_transfer_20261004'
TRAIN = V2/'results/guarded_sampling_validation_20261004'


def build(v2):
    scripts = script_manifest()
    paired = json.loads((v2/'results/serial_small_validation_20261003/paired_manifest.json').read_text())
    source = json.loads((v2/'results/guarded_sampling_readout_20261004/manifest.json').read_text())
    source = {t['task_id']: t for t in source['tasks'] if t['kind']=='decision'}
    rows = [t for t in paired['tasks'] if t.get('domain')=='warehouse']
    assert len(rows)==96 and {t['source_task_id'] for t in rows}==set(source)
    for t in rows:
        assert canonical(t)==canonical(source[t['source_task_id']])
    tasks = rows + scripts['tasks']
    plan = validate_manifest(dict(scripts, protocol='P4_GUARDED_SMALL_TRANSFER_20261004',
        tasks=tasks, counts=dict(Counter(t['block'] for t in tasks)), reused_development_states=True))
    return plan, scripts


def preflight(v2):
    plan, scripts = build(v2)
    cert = script_preflight(v2, scripts)
    partners, skins, inputs = set(), set(), {}
    n = 0
    for p in sorted((v2/'results/guarded_sampling_validation_20261004').glob('*/run/rollouts/it*.jsonl.gz')):
        with gzip.open(p, 'rt') as f:
            rows = [json.loads(s) for s in f]
        assert len(rows)==128
        n += len(rows)
        partners.update(x['task']['partner'] for x in rows)
        skins.update(x['task']['skin'] for x in rows)
        assert all(x['task']['c']==0 for x in rows)
        inputs[str(p.relative_to(v2))] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert n==2560 and 'defector' not in partners and 'warehouse' not in skins
    assert 'refuser' in partners
    return plan, dict(episodes_audited=n, training_partners=sorted(partners), training_skins=sorted(skins),
        canonical_packaging_pairs=96, scripted_prompt_certificate=cert, training_archive_sha256=inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan, cert = preflight(V2)
    if args.preflight:
        p = V2/'results/guarded_small_transfer_preflight_20261004'
        p.mkdir(exist_ok=False);write(p/'manifest.json',plan);write(p/'verification.json',cert)
        print(json.dumps(dict(tasks=len(plan['tasks']), episodes_audited=cert['episodes_audited'])));return
    prior = json.loads((TRAIN/'queued_followup_pipeline/state.json').read_text())
    assert prior['status']=='completed' and prior['analysis_completed']
    restored(V2/'results/guarded_sampling_learning_20261004/window/handoff',0)
    restored(V2/'results/guarded_sampling_readout_20261004/gpu1/handoff',1)
    ROOT.mkdir(exist_ok=False)
    write(ROOT/'manifest.json',plan);write(ROOT/'preflight.json',cert)
    source = ['ops/guarded_small_transfer.py','analysis/guarded_small_transfer.py',
        'analysis/replay_behavior_panel.py','ops/guarded_followup.py',
        'reports/P4_GUARDED_SMALL_TRANSFER_20261004.md']
    specs = [['base_transfer=BASE',f'own_transfer={TRAIN}/own_c0_s1/checkpoints/it0010'],
             [f'team_transfer={TRAIN}/team_c0_s1/checkpoints/it0010']]
    state = dict(status='registered',started_at=timestamp(),pid=os.getpid(),tasks=336,
        endpoint_specs=specs,final_test_used=False,no_training=True,
        source_sha256={n:hashlib.sha256((V2/n).read_bytes()).hexdigest() for n in source})
    write(ROOT/'registration.json',state);write(ROOT/'state.json',state)
    try:
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            state['status']='running';write(ROOT/'state.json',state)
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(conservative_window,g,ROOT/f'gpu{g}',19870+g,
                    [PY,'-m','eval.eval_adapters','--base',BASE,'--manifest',str(ROOT/'manifest.json'),
                     '--output',str(ROOT/f'gpu{g}/eval'),'--concurrency','1',*specs[g]]) for g in (0,1)]
                codes = [j.result() for j in jobs]
        state.update(status='completed',exit_codes=codes);write(ROOT/'state.json',state)
        from analysis.guarded_small_transfer import analyze
        analyze(ROOT,V2)
        state['analysis_completed']=True
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_at']=timestamp();write(ROOT/'state.json',state)


if __name__=='__main__':main()
