"""Deploy an attested sampling revision after fixed controls, then run two fresh RL rounds."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import PY, V2, restored, timestamp, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    control = V2/'results/full_sampling_revision_controller_20261003'
    output = V2/'results/full_sampling_validation_20261003'
    pending = V2/'results/sampling_contract_audit_20261003'
    control.mkdir(exist_ok=False)
    assert not output.exists()
    meta = json.loads((pending/'pending_metadata.json').read_text())
    files = [('train/grpo.py', 'grpo.py.pending', meta['old_sha256'], meta['pending_sha256']),
             ('ops/short_rl_validation.py', 'short_rl_validation.py.pending',
              meta['health_old_sha256'], meta['health_pending_sha256'])]
    for live, staged, old_hash, new_hash in files:
        assert digest(V2/live) == old_hash and digest(pending/staged) == new_hash
    state = dict(status='waiting_for_fixed_controls', started_at=timestamp(), pid=os.getpid(),
                 target=2, seed=1, lr=3e-6, fresh_base=True, expected_sources=files,
                 protocol_sha256=digest(V2/'reports/P4_FULL_SAMPLING_VALIDATION_20261003.md'),
                 controller_sha256=digest(Path(__file__)), output=str(output))
    write(control/'registration.json', state)
    write(control/'state.json', state)
    try:
        deadline = time.monotonic()+4*3600
        while True:
            ep = V2/'results/serial_episode_check_20261003'
            zero = V2/'results/zero_adapter_check_20261003'
            states = [json.loads((p/'state.json').read_text()) for p in (ep, zero)]
            if any(s['status'] == 'failed' for s in states):
                raise RuntimeError('fixed control execution failed; inspect before deploying')
            if all(s['status'] == 'completed' for s in states):
                assert states[0]['analysis_completed']
                assert not json.loads((zero/'zero_summary.json').read_text())['engineering_flag']
                for g in (0, 1):
                    restored(ep/f'gpu{g}/handoff', g)
                restored(zero/'gpu0/handoff', 0)
                break
            if time.monotonic() > deadline:
                raise TimeoutError('fixed controls exceeded four hours')
            time.sleep(20)

        # Exclude training during replacement. All fixed evaluations have ended.
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            backups = control/'before_deployment'
            backups.mkdir()
            for live, staged, old_hash, new_hash in files:
                assert digest(V2/live) == old_hash and digest(pending/staged) == new_hash
                archive = backups/live
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes((V2/live).read_bytes())
            for live, staged, old_hash, new_hash in files:
                temporary = (V2/live).with_suffix('.deploy_tmp')
                temporary.write_bytes((pending/staged).read_bytes())
                temporary.replace(V2/live)
                assert digest(V2/live) == new_hash
            write(control/'deployment.json', dict(at=timestamp(), files=files,
                  original_sources=str(backups), resumed_optimizer=False))

        state.update(status='running_two_round_validation', deployed_at=timestamp())
        write(control/'state.json', state)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', SPLITORDER_DISPLAY='v3')
        with (control/'validation.log').open('x') as log:
            code = subprocess.run([PY, '-u', '-m', 'ops.short_rl_validation', '--output', str(output),
                                   '--target', '2'], cwd=V2, env=env,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            raise RuntimeError(f'two-round controller exit {code}')
        with (control/'analysis.log').open('x') as log:
            for command in (
                [PY, '-m', 'analysis.short_rl_validation', str(output)],
                [PY, '-m', 'analysis.replay_short_rl', str(output), '--output', str(output/'replay')],
                [PY, '-m', 'analysis.full_sampling_validation', str(output)],
            ):
                subprocess.run(command, cwd=V2, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((output/'state.json').read_text())
        replay = json.loads((output/'replay/verification.json').read_text())
        assert replay['llm_episodes_missing_partner_trace'] == 0
        for arm in ('own', 'team'):
            for g, folder in ((0, 'server_handoff'), (1, 'train_handoff')):
                restored(output/f'{arm}_c0_s1/chunk_0002/{folder}', g)
        state.update(status=result['status'], analysis_completed=True, all_partner_traces_replayed=True)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['updated_at'] = timestamp()
        write(control/'state.json', state)


if __name__ == '__main__':
    main()
