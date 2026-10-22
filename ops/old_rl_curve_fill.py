"""Fill the old pilots' unmeasured 10/30 checkpoints; fixed panel, no checkpoint selection."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import BASE, PY, V2, one_window, write, timestamp


def main():
    out = V2/'results/old_rl_curve_fill_20261003'
    out.mkdir(exist_ok=False)
    src = V2/'results/serial_small_validation_20261003/seen_manifest.json'
    manifest = json.loads(src.read_text())
    manifest.update(purpose='exploratory_old_checkpoint_curve',
                    protocol='P4_OLD_RL_CURVE_FILL_20261003', no_checkpoint_selection=True)
    write(out/'manifest.json', manifest)
    specs = ['base_curve=BASE'] + [f'{a}_c0_it{it}={V2}/results/phase4_pilot/{a}_c0_s0/run/adapters/it{it:04d}'
                                  for it in (10, 30) for a in ('own', 'team')]
    state = {'status': 'running', 'started_at': timestamp(), 'endpoints': specs, 'tasks': 480,
             'classification': 'old seed0 pilot; revised seed1 training entirely separate'}
    write(out/'state.json', state)
    try:
        code = one_window(1, out/'gpu1', BASE, 19300,
            [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest', str(out/'manifest.json'),
             '--output', str(out/'gpu1/eval'), '--concurrency', '1', *specs], True)
        state.update(status='completed' if code == 0 else 'failed', exit_code=code)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['ended_at'] = timestamp()
        write(out/'state.json', state)
    from analysis.old_rl_curve import analyze
    result = analyze(out, V2/'results/serial_small_validation_20261003')
    if result['base_repeat']['engineering_flag']:
        raise RuntimeError('Base serial repeatability gate failed; diagnose before extending RL')


if __name__ == '__main__':
    main()
