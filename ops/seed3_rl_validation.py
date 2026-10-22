"""Independent-seed replication using the unchanged guarded training implementation."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.phase2_manifest import build_pilot_dev_manifest, validate_manifest
from ops.phase4_recovery import BASE, PY, V2, ARMS, write, timestamp
from ops.short_rl_window import run_pilot_chunk


def small_health():
    manifest = build_pilot_dev_manifest()
    tasks = [r for r in manifest['tasks'] if
             (r['kind'] == 'episode' and r['seed'] < 3208) or
             (r['kind'] == 'decision' and r['wording'] == 0 and r['order'] == 0)]
    return validate_manifest(dict(manifest, tasks=tasks, counts=dict(Counter(r['block'] for r in tasks)),
        purpose='short_rl_engineering_health', protocol='P4_SHORT_RL_VALIDATION_20261003',
        note='48 skill episodes plus 18 descriptive controls; not G4 acceptance'))


def health_gate(rows, health, baseline):
    failures = []
    if [r['iteration'] for r in rows] != list(range(1, len(rows)+1)):
        failures.append('nonconsecutive training records')
    for r in rows:
        if not math.isfinite(r['kl']) or r['kl'] > .5:
            failures.append(f"iteration {r['iteration']}: KL exceeds 0.5 or nonfinite")
        gap = r.get('sampler_logprob_abs_mean')
        if gap is None or not math.isfinite(gap) or gap > .05 or r.get('sampler_compared_tokens', 0) <= 0:
            failures.append(f"iteration {r['iteration']}: sampler/trainer logprob agreement failed")
        if r['prompt_token_mismatches']:
            failures.append(f"iteration {r['iteration']}: tokenizer mismatch")
        if not all(math.isfinite(x) for x in r['grad_norm']):
            failures.append(f"iteration {r['iteration']}: nonfinite gradient")
        if r['tokens'] <= 0 or r['zero_variance_groups'] == r['groups']:
            failures.append(f"iteration {r['iteration']}: no effective training signal")
    coverage = health['coverage']
    if not coverage['planned'] == coverage['completed'] == coverage['status_ok'] == 66:
        failures.append('incomplete health panel')
    if health['action_format']['value'] is None or health['action_format']['value'] < .95:
        failures.append('skill action parse rate below 95%')
    a = health['A_L2']['own_completed']['value']
    b = baseline['A_L2']['own_completed']['value']
    if a is None or b is None or a < b - .25:
        failures.append('Solo decline exceeds 25pp on small paired panel')
    return {'passed': not failures, 'failures': failures,
            'max_kl': max(r['kl'] for r in rows), 'format': health['action_format'],
            'solo': a, 'baseline_solo': b,
            'scope': 'engineering gate only; helping and goal controls excluded from decisions'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target', type=int, choices=(2, 10), required=True)
    p.add_argument('--seed', type=int, choices=(3,), required=True)
    p.add_argument('--conservative-server', action='store_true')
    args = p.parse_args()
    seed = args.seed
    assert args.conservative_server
    out = args.output.resolve()
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.target == 2:
            out.mkdir(parents=True, exist_ok=False)
            write(out/'health_manifest.json', small_health())
            state = {'started_at': timestamp(), 'seed': seed, 'lr': 3e-6, 'arms': ['own_c0', 'team_c0'],
                     'conservative_server': args.conservative_server,
                     'stages': [], 'classification': 'independent training seed; same guarded implementation/lr and fixed10 budget',
                     'source_sha256': {str(f.relative_to(V2)): hashlib.sha256(f.read_bytes()).hexdigest()
                                      for pkg in ('train', 'splitorder', 'ops', 'eval', 'partners')
                                      for f in sorted((V2/pkg).glob('*.py'))}}
            write(out/'initial_protocol.json', dict(state, targets_authorized=[2, 10],
                  gates='KL<=0.5; skill format>=95%; Solo decline<=25pp; complete records; nonzero advantages',
                  no_help_based_selection=True, final_test_used=False))
        else:
            state = json.loads((out/'state.json').read_text())
            assert state['seed'] == seed
            if state.get('conservative_server', False) != args.conservative_server:
                raise RuntimeError('resume would change inference backend contract')
            prior = {10: 2, 20: 10}[args.target]
            if state['status'] != 'completed_health_pass' or state['target'] != prior:
                raise RuntimeError('preceding stage not complete and healthy')
            write(out/f'extension_{args.target:04d}.json', {'at': timestamp(), 'prior_target': prior,
                'new_target': args.target, 'basis': 'preceding engineering gates passed; fixed common budget',
                'gpu_window_policy': 'trainer GPU restored before CPU health client; inference remains on GPU0',
                'ops_sha256': {str(f.relative_to(V2)): hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in sorted((V2/'ops').glob('*.py'))}})
        state.update(status='running', pid=os.getpid(), target=args.target, updated_at=timestamp())
        write(out/'state.json', state)
        try:
            for arm in state['arms']:
                folder = out/f'{arm}_s{seed}'
                folder.mkdir(exist_ok=True)
                chunk = folder/f'chunk_{args.target:04d}'
                adapter = folder/f'run/adapters/it{args.target:04d}'
                endpoint = f'{arm}_s{seed}_it{args.target:04d}'
                specs = ([f'base=BASE'] if arm == 'own_c0' and args.target == 2 else [])
                specs.append(f'{endpoint}={adapter}')
                train = [PY, '-u', '-m', 'train.grpo', '--mode', 'train', '--arm', arm, '--seed', str(seed),
                         '--iterations', str(args.target), '--sigma', str(ARMS[arm]), '--model-path', BASE,
                         '--server', 'http://127.0.0.1:19100', '--output', str(folder/'run'), '--lr', '3e-6',
                         '--max-turns-per-episode', '3']
                evaluation = [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest',
                              str(out/'health_manifest.json'), '--output', str(chunk/'eval'),
                              '--concurrency', '1', *specs]
                write(folder/'next_worker.json', {'train': train, 'eval': evaluation})
                state.update(current_arm=arm, updated_at=timestamp())
                write(out/'state.json', state)
                run_pilot_chunk(folder, arm, ARMS[arm], args.target, out/'health_manifest.json', 19100,
                                conservative=args.conservative_server)
                snapshot = folder/f'checkpoints/it{args.target:04d}'
                snapshot.mkdir(parents=True, exist_ok=False)
                for f in adapter.iterdir():
                    if f.name != 'optimizer.pt':
                        shutil.copy2(f, snapshot/f.name)
                rows = [json.loads(s) for s in (folder/'run/iterations.jsonl').read_text().splitlines()]
                health = json.loads((chunk/f'eval/summary_{endpoint}.json').read_text())
                baseline = json.loads((out/f'own_c0_s{seed}/chunk_0002/eval/summary_base.json').read_text())
                gate = health_gate(rows, health, baseline)
                write(chunk/'health_gate.json', gate)
                state['stages'].append({'arm': arm, 'target': args.target, 'gate': gate, 'ended_at': timestamp()})
                write(out/'state.json', state)
                # Complete both preselected arms at this short target, then decide on extending either.
            gates = [s['gate']['passed'] for s in state['stages'] if s['target'] == args.target]
            state.update(status='completed_health_pass' if all(gates) else 'completed_health_flag', ended_at=timestamp())
        except Exception as exc:
            state.update(status='failed', error=f'{type(exc).__name__}: {exc}', ended_at=timestamp())
            raise
        finally:
            write(out/'state.json', state)
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

if __name__ == '__main__':
    main()
