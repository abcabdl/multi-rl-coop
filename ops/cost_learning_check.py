"""Bounded 192-episode cost-learning diagnostic; never extend training."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from eval.cost_learning_check import manifest
from ops.guarded_followup import conservative_window
from ops.phase4_recovery import BASE, PY, V2, restored, timestamp, write

NAME = 'guarded_cost_learning192_20261004'
PRIOR = 'guarded_cost_budget10_20261004'


def preflight():
    prior = V2/'results'/PRIOR
    state = json.loads((prior/'state.json').read_text())
    assert state['status'] == 'completed' and state['analysis_completed'] and not state['base_repeat_flag']
    assert all(s['health']['passed'] for s in state['stages'])
    sources = dict(state['registration']['source_sha256'])
    sources.update(state['registration']['training_source_sha256'])
    for name, digest in sources.items(): assert hashlib.sha256((V2/name).read_bytes()).hexdigest() == digest, name
    for name in ('eval/cost_learning_check.py', 'analysis/cost_learning_check.py', 'ops/cost_learning_check.py',
                 'ops/guarded_followup.py', 'reports/P4_COST_LEARNING192_20261004.md'):
        sources[name] = hashlib.sha256((V2/name).read_bytes()).hexdigest()
    adapters = {}
    for name in ('own', 'team'):
        arm = name+'_cost_s1'
        att = json.loads((prior/arm/f'chunk_0010/eval/run_{arm}_it0010/lora_attestation.json').read_text())
        for filename, digest in att['adapter_sha256'].items():
            path = prior/arm/'run/adapters/it0010'/filename
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            adapters[str(path)] = digest
    for gpu, folder in ((0, 'server_handoff'), (1, 'train_handoff')):
        restored(prior/f'team_cost_s1/chunk_0010/{folder}', gpu)
    return dict(source_sha256=sources, adapter_sha256=adapters, manifest=manifest(),
                no_training=True, episodes=192, no_queued_followup=True, final_test_used=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args(); cert = preflight()
    if args.preflight: print(json.dumps(cert)); return
    out = V2/'results'/NAME
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        state = dict(status='registered', pid=os.getpid(), started_at=timestamp(), registration=cert)
        write(out/'registration.json', state); write(out/'state.json', state); write(out/'manifest.json', cert['manifest'])
        try:
            state.update(status='running'); write(out/'state.json', state)
            conservative_window(0, out/'window', 19863, [PY, '-m', 'eval.cost_learning_check',
                '--base', BASE, '--training', str(V2/'results'/PRIOR), '--manifest', str(out/'manifest.json'),
                '--output', str(out/'eval')])
            state.update(status='analyzing'); write(out/'state.json', state)
            from analysis.cost_learning_check import analyze
            analyze(out)
            assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in cert['adapter_sha256'].items())
            state.update(status='completed', analysis_completed=True, adapters_unchanged=True, no_queued_followup=True)
        except Exception as exc:
            state.update(status='failed', error=f'{type(exc).__name__}: {exc}'); raise
        finally:
            state['ended_at'] = timestamp(); write(out/'state.json', state)


if __name__ == '__main__': main()
