"""Small full-episode readout at fixed new-RL iteration 10, after previous windows restore."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.phase2_manifest import validate_manifest
from ops.staged_validation import build_manifest as previous_manifest
from ops.phase4_recovery import BASE, PY, V2, one_window, write, timestamp, restored


def build_manifest():
    src = previous_manifest()
    rows = [r for r in src['tasks'] if r['block'] == 'R' or
            (r['block'] == 'Wc_episode' and r['c'] == 12)]
    assert len(rows) == 48
    return validate_manifest(dict(src, tasks=rows, counts=dict(Counter(r['block'] for r in rows)),
        purpose='fixed_it10_serial_episode_check', protocol='P4_SERIAL_EPISODE_CHECK_20261003',
        reused_development_states=True, not_for_hyperparameter_selection=True))


def main():
    out = V2/'results/serial_episode_check_20261003'
    out.mkdir(exist_ok=False)
    manifest = out/'manifest.json'
    write(manifest, build_manifest())
    train = V2/'results/short_rl_validation_20261003'
    readout = V2/'results/new_rl_readout_20261003'
    partner = V2/'results/partner_assisted_granite_20261003'
    specs = [['base=BASE', f'sft_s0={V2}/results/phase3a_r2/sft_s0',
              f'own_c0_s1_it0010={train}/own_c0_s1/checkpoints/it0010'],
             [f'sft_s1={V2}/results/phase3a_r2/sft_s1', f'sft_s2={V2}/results/phase3a_r2/sft_s2',
              f'team_c0_s1_it0010={train}/team_c0_s1/checkpoints/it0010']]
    state = {'status': 'waiting_for_prerequisites', 'started_at': timestamp(), 'tasks': 288,
             'endpoint_specs': specs, 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
             'source_sha256': {str(p.relative_to(V2)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__), V2/'analysis/serial_episode_check.py')}}
    write(out/'state.json', state)
    deadline = time.monotonic()+4*3600
    try:
        while True:
            states = [json.loads((r/'state.json').read_text()) for r in (train, readout, partner)]
            if any(s['status'] in ('failed', 'blocked_prerequisite', 'completed_health_flag') for s in states):
                raise RuntimeError('prerequisite engineering failure')
            summary = readout/'readout_summary.json'
            if (states[0]['status'] == 'completed_health_pass' and states[0]['target'] == 10
                    and all(s['status'] == 'completed' for s in states[1:]) and summary.exists()):
                assert not json.loads(summary.read_text())['base_repeat']['engineering_flag']
                assert json.loads((train/'analysis_it0010/verification.json').read_text())['all_raw_checks_passed']
                restored(readout/'gpu1/handoff', 1)
                restored(partner/'window/handoff', 0)
                for arm in ('own', 'team'):
                    for gpu, folder in [(0, 'server_handoff'), (1, 'train_handoff')]:
                        restored(train/f'{arm}_c0_s1/chunk_0010/{folder}', gpu)
                break
            if time.monotonic() > deadline:
                raise TimeoutError('prerequisites not completed within four hours')
            time.sleep(20)
        state.update(status='running', gpu_started_at=timestamp()); write(out/'state.json', state)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(one_window, g, out/f'gpu{g}', BASE, 19600+g,
                [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest', str(manifest),
                 '--output', str(out/f'gpu{g}/eval'), '--concurrency', '1', *specs[g]], True) for g in (0, 1)]
            codes = [job.result() for job in jobs]
        state.update(status='completed' if codes == [0, 0] else 'failed', exit_codes=codes)
        write(out/'state.json', state)
        if codes != [0, 0]:
            raise RuntimeError('episode evaluation failed')
        from analysis.serial_episode_check import analyze
        analyze(out)
        state['analysis_completed'] = True
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['ended_at'] = timestamp(); write(out/'state.json', state)


if __name__ == '__main__':
    main()
