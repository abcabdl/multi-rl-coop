"""Clone the completed cost pilot, resume the same seed to fixed10, analyze, and stop."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

from ops.phase4_recovery import ARMS, BASE, PY, V2, restored, timestamp, write
from ops.short_rl_window import run_pilot_chunk
from ops.cost_budget_gate import health_gate

PRIOR_NAME = 'guarded_small_cost_20261004'
ROOT_NAME = 'guarded_cost_budget10_20261004'
PROTOCOL = 'reports/P4_COST_BUDGET10_20261004.md'
TARGET = 10


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(v2):
    prior = v2/'results'/PRIOR_NAME
    s = json.loads((prior/'state.json').read_text())
    assert s['status'] == 'completed' and s['analysis_completed'] and not s['base_repeat_flag']
    assert s['target'] == 2 and s['seed'] == 1
    cert = s['registration']
    for key in ('training_source_sha256', 'execution_source_sha256'):
        for n, h in cert[key].items(): assert digest(v2/n) == h, n
    preserved = {}
    for arm in ('own_cost', 'team_cost'):
        folder = prior/f'{arm}_s1'
        assert (folder/'run/adapters/it0002/optimizer.pt').is_file()
        gate = json.loads((folder/'chunk_0002/health_gate.json').read_text())
        audit = json.loads((folder/'training_audit.json').read_text())
        assert gate['passed'] and audit['all_replayed'] and audit['all_sampling_checks_passed']
        assert audit['episodes'] == 256
        for gpu, name in ((0, 'server_handoff'), (1, 'train_handoff')):
            restored(folder/f'chunk_0002/{name}', gpu)
        for p in (folder/'run').rglob('*'):
            if p.is_file(): preserved[str(p.relative_to(v2))] = digest(p)
    sources = dict(cert['execution_source_sha256'])
    for n in (PROTOCOL, 'ops/cost_budget_check.py', 'ops/cost_budget_gate.py',
              'analysis/cost_budget_training.py', 'analysis/cost_budget_readout.py'):
        sources[n] = digest(v2/n)
    return dict(seed=1, target=TARGET, initial_target=2, added_training_episodes=2048,
        cumulative_training_episodes=2560, lr=3e-6, behavior_items=144, solo_health_items=48,
        manifest_sha256=digest(prior/'manifest.json'), source_sha256=sources,
        training_source_sha256=cert['training_source_sha256'], preserved_prior_run_sha256=preserved,
        final_test_used=False, no_automatic_beyond10=True)


def clone_run(old, new, v2, cert):
    assert not new.exists()
    shutil.copytree(old, new)
    for p in old.rglob('*'):
        if p.is_file():
            h = cert['preserved_prior_run_sha256'][str(p.relative_to(v2))]
            assert digest(p) == digest(new/p.relative_to(old)) == h


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--preflight', action='store_true')
    args = p.parse_args(); cert = preflight(V2)
    if args.preflight:
        print(json.dumps(cert)); return
    prior = V2/'results'/PRIOR_NAME; out = V2/'results'/ROOT_NAME
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        shutil.copy2(prior/'manifest.json', out/'manifest.json')
        state = dict(status='registered', pid=os.getpid(), started_at=timestamp(), stages=[],
                     registration=cert, target=TARGET, seed=1, final_test_used=False)
        write(out/'registration.json', state); write(out/'state.json', state)
        try:
            for arm in ('own_cost', 'team_cost'):
                assert all(digest(V2/n) == h for n, h in cert['source_sha256'].items())
                folder = out/f'{arm}_s1'; folder.mkdir()
                state.update(status='running', current_arm=arm, current_stage='clone_then_train10_and_small_readout', updated_at=timestamp())
                write(out/'state.json', state)
                clone_run(prior/f'{arm}_s1/run', folder/'run', V2, cert)
                endpoint = f'{arm}_s1_it0010'
                specs = ['base_costcheck=BASE'] if arm == 'own_cost' else []
                specs.append(f'{endpoint}={folder}/run/adapters/it0010')
                train = [PY, '-u', '-m', 'train.grpo', '--mode', 'train', '--arm', arm,
                    '--seed', '1', '--iterations', '10', '--sigma', str(ARMS[arm]), '--model-path', BASE,
                    '--server', 'http://127.0.0.1:19100', '--output', str(folder/'run'),
                    '--lr', '3e-6', '--max-turns-per-episode', '3']
                evaluation = [PY, '-m', 'eval.eval_adapters', '--base', BASE,
                    '--manifest', str(out/'manifest.json'), '--output', str(folder/'chunk_0010/eval'),
                    '--concurrency', '1', *specs]
                write(folder/'next_worker.json', dict(train=train, eval=evaluation))
                run_pilot_chunk(folder, arm, ARMS[arm], 10, out/'manifest.json', 19100, conservative=True)
                rows = list(map(json.loads, (folder/'run/iterations.jsonl').read_text().splitlines()))
                summary = json.loads((folder/f'chunk_0010/eval/summary_{endpoint}.json').read_text())
                base = json.loads((out/'own_cost_s1/chunk_0010/eval/summary_base_costcheck.json').read_text())
                gate = health_gate(rows, summary, base)
                write(folder/'chunk_0010/health_gate.json', gate)
                from analysis.cost_budget_training import audit_arm
                audit = audit_arm(out, arm)
                write(folder/'training_audit.json', audit)
                state['stages'].append(dict(arm=arm, health=gate, audited_episodes=audit['episodes'], ended_at=timestamp()))
                write(out/'state.json', state)
                if not gate['passed']: raise RuntimeError(f'{arm}: {gate["failures"]}')
            state.update(current_stage='analysis', updated_at=timestamp()); write(out/'state.json', state)
            from analysis.cost_budget_readout import analyze
            result = analyze(out, V2)
            assert all(digest(V2/n) == h for n, h in cert['preserved_prior_run_sha256'].items())
            state.update(status='completed', analysis_completed=True, current_stage='done',
                training_episodes_replayed=2560, readout_items=192, original_two_round_run_unchanged=True,
                base_repeat_flag=result['base_repeat']['engineering_flag'], no_queued_followup=True)
        except Exception as exc:
            state.update(status='failed', error=f'{type(exc).__name__}: {exc}', no_queued_followup=True)
            raise
        finally:
            state['ended_at'] = timestamp(); write(out/'state.json', state)


if __name__ == '__main__': main()
