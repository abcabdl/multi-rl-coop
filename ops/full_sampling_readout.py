"""Fixed three-endpoint readout, only after full-sampling ten-round audits pass."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.phase2_manifest import validate_manifest
from ops.phase4_recovery import BASE, PY, V2, one_window, restored, timestamp, write


def build_manifest(v2=V2):
    decision = json.loads((v2/'results/serial_small_validation_20261003/seen_manifest.json').read_text())
    episode = json.loads((v2/'results/serial_episode_check_20261003/manifest.json').read_text())
    rows = decision['tasks'] + episode['tasks']
    assert len(rows) == 144
    return validate_manifest(dict(decision, tasks=rows, counts=dict(Counter(r['block'] for r in rows)),
        purpose='fixed_full_sampling_10_readout', protocol='P4_FULL_SAMPLING_READOUT_20261003',
        reused_development_states=True, not_for_hyperparameter_selection=True))


def main():
    root = V2/'results/full_sampling_validation_20261003'
    out = V2/'results/full_sampling_readout_20261003'
    out.mkdir(exist_ok=False)
    write(out/'manifest.json', build_manifest())
    specs = [['base_full=BASE', f'own_full10={root}/own_c0_s1/checkpoints/it0010'],
             [f'team_full10={root}/team_c0_s1/checkpoints/it0010']]
    state = dict(status='waiting_for_audits', started_at=timestamp(), pid=os.getpid(), tasks=432,
        endpoint_specs=specs, training_root=str(root),
        decision_sha256=hashlib.sha256((V2/'reports/P4_FULL_SAMPLING_READOUT_20261003.md').read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),
        source_sha256={n: hashlib.sha256((V2/n).read_bytes()).hexdigest() for n in
            ('ops/full_sampling_readout.py', 'analysis/full_sampling_readout.py')})
    write(out/'registration.json', state)
    write(out/'state.json', state)
    try:
        deadline = time.monotonic()+5*3600
        while True:
            p = json.loads((root/'extension10_controller/state.json').read_text())
            if p['status'] in ('failed', 'completed_health_flag'):
                raise RuntimeError('extension prerequisite failed or health flagged')
            if p['status'] == 'completed_health_pass' and p.get('analysis_completed'):
                assert p['preserved_it0002_verified']
                assert json.loads((root/'analysis_it0010/verification.json').read_text())['all_raw_checks_passed']
                sampling = json.loads((root/'sampling_verification.json').read_text())
                assert sampling['target'] == 10 and sampling['all_probability_gates_passed']
                assert json.loads((root/'replay_it0010/verification.json').read_text())['llm_episodes_missing_partner_trace'] == 0
                for arm in ('own_c0', 'team_c0'):
                    for gpu, folder in ((0, 'server_handoff'), (1, 'train_handoff')):
                        restored(root/f'{arm}_s1/chunk_0010/{folder}', gpu)
                break
            if time.monotonic() > deadline:
                raise TimeoutError('ten-round prerequisite exceeded five hours')
            time.sleep(20)
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state.update(status='running', gpu_started_at=timestamp())
            write(out/'state.json', state)
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(one_window, g, out/f'gpu{g}', BASE, 19810+g,
                    [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest', str(out/'manifest.json'),
                     '--output', str(out/f'gpu{g}/eval'), '--concurrency', '1', *specs[g]], True) for g in (0, 1)]
                codes = [job.result() for job in jobs]
        if codes != [0, 0]:
            raise RuntimeError(f'readout failed: {codes}')
        state.update(status='completed', exit_codes=codes)
        write(out/'state.json', state)
        from analysis.full_sampling_readout import analyze
        result = analyze(out, root, V2)
        state.update(analysis_completed=True, base_repeat_flag=result['base_repeat']['engineering_flag'])
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['updated_at'] = timestamp()
        write(out/'state.json', state)


if __name__ == '__main__':
    main()
