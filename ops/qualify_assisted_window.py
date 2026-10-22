"""One assisted-policy qualification, queued after the current ten-step followup ends."""
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import PY, V2, one_window, write, timestamp


def main():
    out = V2/'results/partner_assisted_granite_20261003'
    out.mkdir(exist_ok=False)
    prior = V2/'results/short_rl_validation_20261003/followup_state.json'
    state = {'status': 'waiting_for_it10_followup', 'started_at': timestamp(),
             'policy': 'granite-3.1-8b+public_state_bookkeeping_v1', 'episodes': 40,
             'seed_start': 4820, 'seed_end': 4839,
             'policy_source_sha256': hashlib.sha256((V2/'eval/qualify_assisted_partner.py').read_bytes()).hexdigest()}
    write(out/'state.json', state)
    while True:
        progress = json.loads(prior.read_text())
        if progress['status'] == 'completed_it10_pending_analysis':
            break
        if progress['status'] in ('failed', 'stopped_for_health_diagnosis'):
            state.update(status='blocked_prerequisite', prerequisite=progress, ended_at=timestamp())
            write(out/'state.json', state)
            return
        time.sleep(20)
    spec = json.loads((V2/'results/phase4_prep/partner_downloads.json').read_text())['granite-3.1-8b']
    state.update(status='running', model=spec['path'], repo=spec['repo'], revision=spec['revision'],
                 gpu_started_at=timestamp())
    write(out/'state.json', state)
    try:
        code = one_window(0, out/'window', spec['path'], 19400,
            [PY, '-m', 'eval.qualify_assisted_partner', '--model', spec['path'],
             '--output', str(out/'qualification')])
        state.update(status='completed' if code == 0 else 'failed', exit_code=code,
                     qualification=json.loads((out/'qualification/qualification.json').read_text()))
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['ended_at'] = timestamp()
        write(out/'state.json', state)


if __name__ == '__main__':
    main()
