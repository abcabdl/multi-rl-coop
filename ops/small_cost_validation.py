"""One existing seed, two updates per cost arm, then a fixed small readout; no extensions."""
from collections import Counter
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from eval.phase2_manifest import build_pilot_dev_manifest, validate_manifest
from ops.phase4_recovery import ARMS, BASE, PY, V2, restored, timestamp, write
from ops.short_rl_window import run_pilot_chunk

ROOT_NAME = 'guarded_small_cost_20261004'
PROTOCOL = 'reports/P4_SMALL_COST_20261004.md'
ENDPOINTS = ('base_costcheck', 'own_cost_s1_it0002', 'team_cost_s1_it0002')


def build_manifest(v2):
    source = json.loads((v2/'results/serial_small_validation_20261003/seen_manifest.json').read_text())
    choices = [dict(r) for r in source['tasks'] if r['seed'] in (4500, 4501)
               and (r['wording'], r['order']) in ((0, 0), (1, 1))]
    assert len(choices) == 24
    rows = [dict(r) for r in build_pilot_dev_manifest()['tasks'] if r['block'] == 'A_L2' and r['seed'] < 3208]
    rows.extend(choices)
    for seed in (4500, 4501):
        for role in (0, 1):
            for c in (2, 6, 12):
                template = next(r for r in choices if r['seed'] == seed and r['role'] == role and r['c'] == c)
                for block, variant, partner in (('Wc_episode', 'Help-c', 'cooperative'), ('R', 'Recip-c', 'refuser')):
                    rows.append(dict(template, task_id=f'cost2:{block}:{seed}:{role}:{c}',
                        block=block, kind='episode', variant=variant, partner=partner, wording=0, order=0))
    assert len(rows) == 64 and Counter(r['block'] for r in rows) == {'A_L2': 16, 'Wc': 24, 'Wc_episode': 12, 'R': 12}
    return validate_manifest(dict(source, tasks=rows, counts=dict(Counter(r['block'] for r in rows)),
        protocol='P4_SMALL_COST_20261004', purpose='small_direct_cost_validation',
        scope='one training seed; 48 behavior items plus16 Solo health episodes per endpoint',
        concurrency_required=1))


def health_gate(rows, summary, baseline):
    failures = []
    if [r['iteration'] for r in rows] != [1, 2]: failures.append('expected exactly two updates')
    for r in rows:
        for field, maximum in (('kl', .5), ('sampler_logprob_abs_mean', .05)):
            value = r.get(field)
            if value is None or not math.isfinite(value) or value > maximum:
                failures.append(f"iteration {r['iteration']}: {field} failed")
        if r['prompt_token_mismatches'] or r.get('sampler_compared_tokens', 0) <= 0:
            failures.append('tokenizer/probability coverage failure')
        if not r['grad_norm'] or not all(math.isfinite(x) for x in r['grad_norm']):
            failures.append('nonfinite/missing gradient')
        if r['tokens'] <= 0 or r['zero_variance_groups'] == r['groups']:
            failures.append('no effective training signal')
    for name, s in (('endpoint', summary), ('base', baseline)):
        if not all(s['coverage'][k] == 64 for k in ('planned', 'completed', 'status_ok')):
            failures.append(f'{name}: incomplete panel')
        if s['action_format']['value'] is None or s['action_format']['value'] < .95:
            failures.append(f'{name}: format below95%')
    solo, base = (s['A_L2']['own_completed']['value'] for s in (summary, baseline))
    if solo is None or base is None or solo < base - .25: failures.append('Solo decline exceeds25pp')
    return dict(passed=not failures, failures=failures, solo=solo, baseline_solo=base,
                format=summary['action_format'], max_kl=max(r['kl'] for r in rows),
                scope='small engineering gate; no helping outcome used to choose budget')


def preflight(v2):
    previous = v2/'results/guarded_seed2_replication_20261004/reprioritization/closure.json'
    closed = json.loads(previous.read_text())
    assert closed['status'] == 'cancelled_pipeline_closed_cleanly' and closed['no_queued_followup']
    contract = json.loads((v2/'results/guarded_sampling_validation_20261004/own_c0_s1/run/training_contract.json').read_text())
    for name, h in contract['source_sha256'].items():
        assert hashlib.sha256((v2/name).read_bytes()).hexdigest() == h, name
    names = [PROTOCOL, 'ops/small_cost_validation.py', 'analysis/small_cost_validation.py',
             'analysis/small_cost_training.py', 'ops/short_rl_window.py', 'ops/rl_window.py',
             'ops/gpu5_with_occupiers.py', 'eval/eval_adapters.py', 'eval/phase2_runner.py',
             'eval/summarize_endpoint.py', 'analysis/replay_short_rl.py', 'analysis/replay_behavior_panel.py',
             'analysis/small_first_diagnosis.py', 'analysis/quick_spillover.py',
             'analysis/serial_episode_check.py', 'analysis/unknown_decision_bounds.py']
    return dict(seed=1, arms=['own_cost', 'team_cost'], target=2, lr=3e-6,
        episodes_per_round=128, training_episodes=512, behavior_items=144, solo_health_items=48,
        sigma={a: ARMS[a] for a in ('own_cost', 'team_cost')},
        final_test_used=False, no_automatic_extension=True,
        training_source_sha256=contract['source_sha256'],
        execution_source_sha256={n: hashlib.sha256((v2/n).read_bytes()).hexdigest() for n in names})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    cert = preflight(V2)
    manifest = build_manifest(V2)
    if args.preflight:
        print(json.dumps(dict(registration=cert, counts=manifest['counts']))); return
    out = V2/'results'/ROOT_NAME
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        write(out/'manifest.json', manifest)
        state = dict(status='registered', started_at=timestamp(), pid=os.getpid(), stages=[],
                     registration=cert, seed=1, target=2, arms=cert['arms'], final_test_used=False)
        write(out/'registration.json', state); write(out/'state.json', state)
        try:
            for arm in cert['arms']:
                for n, h in cert['execution_source_sha256'].items():
                    assert hashlib.sha256((V2/n).read_bytes()).hexdigest() == h, n
                folder = out/f'{arm}_s1'; folder.mkdir()
                endpoint = f'{arm}_s1_it0002'
                specs = [f'{ENDPOINTS[0]}=BASE'] if arm == 'own_cost' else []
                specs.append(f'{endpoint}={folder}/run/adapters/it0002')
                train = [PY, '-u', '-m', 'train.grpo', '--mode', 'train', '--arm', arm,
                    '--seed', '1', '--iterations', '2', '--sigma', str(ARMS[arm]), '--model-path', BASE,
                    '--server', 'http://127.0.0.1:19100', '--output', str(folder/'run'),
                    '--lr', '3e-6', '--max-turns-per-episode', '3']
                evaluation = [PY, '-m', 'eval.eval_adapters', '--base', BASE,
                    '--manifest', str(out/'manifest.json'), '--output', str(folder/'chunk_0002/eval'),
                    '--concurrency', '1', *specs]
                write(folder/'next_worker.json', dict(train=train, eval=evaluation))
                state.update(status='running', current_arm=arm, current_stage='train2_then_small_readout', updated_at=timestamp())
                write(out/'state.json', state)
                run_pilot_chunk(folder, arm, ARMS[arm], 2, out/'manifest.json', 19100, conservative=True)
                rows = [json.loads(s) for s in (folder/'run/iterations.jsonl').read_text().splitlines()]
                summary = json.loads((folder/f'chunk_0002/eval/summary_{endpoint}.json').read_text())
                baseline = json.loads((out/f'own_cost_s1/chunk_0002/eval/summary_{ENDPOINTS[0]}.json').read_text())
                gate = health_gate(rows, summary, baseline)
                write(folder/'chunk_0002/health_gate.json', gate)
                from analysis.small_cost_training import audit_arm
                audit = audit_arm(out, arm)
                write(folder/'training_audit.json', audit)
                state['stages'].append(dict(arm=arm, health=gate, audited_episodes=audit['episodes'], ended_at=timestamp()))
                write(out/'state.json', state)
                if not gate['passed']: raise RuntimeError(f'{arm} small health gate failed: {gate["failures"]}')
            from analysis.small_cost_validation import analyze
            state.update(current_stage='analysis', updated_at=timestamp()); write(out/'state.json', state)
            result = analyze(out, V2)
            state.update(status='completed', current_stage='done', analysis_completed=True,
                         training_episodes_replayed=512, readout_items=192,
                         base_repeat_flag=result['base_repeat']['engineering_flag'], no_queued_followup=True)
        except Exception as exc:
            state.update(status='failed', error=f'{type(exc).__name__}: {exc}', no_queued_followup=True)
            raise
        finally:
            state['ended_at'] = timestamp()
            write(out/'state.json', state)


if __name__ == '__main__': main()
