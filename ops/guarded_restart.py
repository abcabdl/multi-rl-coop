"""Deploy the registered pre-update gate and run a fresh two-round engineering stage."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ops.phase4_recovery import PY, V2, restored, timestamp, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    control = V2/'results/guarded_restart_controller_20261004'
    output = V2/'results/guarded_sampling_validation_20261004'
    staging = V2/'results/probability_guard_staging_20261004'
    probe = V2/'results/sampler_parity_probe_20261004'
    control.mkdir(exist_ok=False)
    assert not output.exists()
    state = dict(status='checking_prerequisites', started_at=timestamp(), pid=os.getpid(), target=2,
                 output=str(output), protocol_sha256=digest(V2/'reports/P4_GUARDED_RESTART_20261004.md'),
                 controller_sha256=digest(Path(__file__)))
    write(control/'registration.json', state)
    write(control/'state.json', state)
    try:
        assert json.loads((probe/'state.json').read_text())['status'] == 'completed'
        parity = json.loads((probe/'verification.json').read_text())
        assert all(c['all_cycles_passed'] for c in parity['configurations'].values())
        for config in ('default', 'conservative'):
            restored(probe/config/'handoff', 0)
        restored(probe/'score_handoff', 1)
        receipt = json.loads((staging/'test_receipt.json').read_text())
        meta = json.loads((staging/'registration.json').read_text())
        assert receipt['failed'] == receipt['skipped'] == 0 and receipt['tests'] == 7
        assert digest(staging/'grpo.py.pending') == meta['after_sha256'] == receipt['pending_sha256']
        deploy = json.loads((staging/'ops_deployment_manifest.json').read_text())
        deploy.append(dict(live='train/grpo.py', staged='grpo.py.pending',
                           before_sha256=meta['before_sha256'], after_sha256=meta['after_sha256']))
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for spec in deploy:
                assert digest(V2/spec['live']) == spec['before_sha256']
                assert digest(staging/spec['staged']) == spec['after_sha256']
            for spec in deploy:
                live = V2/spec['live']
                backup = control/'before_deployment'/spec['live']
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.write_bytes(live.read_bytes())
                tmp = live.with_suffix('.guard_deploy_tmp')
                tmp.write_bytes((staging/spec['staged']).read_bytes())
                tmp.replace(live)
                assert digest(live) == spec['after_sha256']
            write(control/'deployment.json', dict(at=timestamp(), files=deploy,
                                                  root_cause_resolved=False, fresh_base=True))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', SPLITORDER_DISPLAY='v3')
        state.update(status='running_two_round_validation', deployed_at=timestamp())
        write(control/'state.json', state)
        with (control/'validation.log').open('x') as log:
            subprocess.run([PY, '-u', '-m', 'ops.short_rl_validation', '--output', str(output),
                            '--target', '2', '--conservative-server'], cwd=V2, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        with (control/'analysis.log').open('x') as log:
            for command in (
                [PY, '-m', 'analysis.short_rl_validation', str(output)],
                [PY, '-m', 'analysis.replay_short_rl', str(output), '--output', str(output/'replay')],
                [PY, '-m', 'analysis.full_sampling_validation', str(output)],
            ):
                subprocess.run(command, cwd=V2, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert json.loads((output/'sampling_verification.json').read_text())['all_probability_gates_passed']
        assert json.loads((output/'replay/verification.json').read_text())['llm_episodes_missing_partner_trace'] == 0
        for arm in ('own', 'team'):
            chunk = output/f'{arm}_c0_s1/chunk_0002'
            for gpu, folder in ((0, 'server_handoff'), (1, 'train_handoff')):
                restored(chunk/folder, gpu)
            assert json.loads((chunk/'backend_verification.json').read_text())['conservative']
        state.update(status=json.loads((output/'state.json').read_text())['status'], analysis_completed=True)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['updated_at'] = timestamp()
        write(control/'state.json', state)


if __name__ == '__main__':
    main()
