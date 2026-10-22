"""One predeclared candidate; require verified download and restored preceding RL windows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import PY, one_window, write, timestamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--rl-prerequisite', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    download = json.loads(args.receipt.read_text())
    previous = json.loads(args.rl_prerequisite.read_text())
    if not download['complete'] or not previous['status'].startswith('completed_health_'):
        raise RuntimeError('download or preceding windows incomplete')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = {'status': 'running', 'name': 'olmo2-7b', 'purpose': 'phase4_qualification',
            'started_at': timestamp(), 'repo': download['repo'], 'revision': download['revision'],
            'model': download['model'], 'episodes': 40, 'seed_start': 4800, 'seed_end': 4819,
            'download_receipt_sha256': hashlib.sha256(args.receipt.read_bytes()).hexdigest()}
    write(out/'state.json', spec)
    try:
        code = one_window(0, out/'window', download['model'], 19200,
            [PY, '-m', 'eval.qualify_partner', '--name', 'olmo2-7b', '--model', download['model'],
             '--output', str(out/'qualification'), '--episodes', '40'])
        spec.update(status='completed' if code == 0 else 'failed', exit_code=code,
                    qualification=json.loads((out/'qualification/qualification.json').read_text()))
    except Exception as exc:
        spec.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        spec['ended_at'] = timestamp()
        write(out/'state.json', spec)


if __name__ == '__main__':
    main()
