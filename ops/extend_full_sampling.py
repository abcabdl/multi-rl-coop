"""Execute the fixed ten-round extension after the registered partner window ends."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import PY, V2, restored, timestamp, write


def main():
    root = V2/'results/full_sampling_validation_20261003'
    out = root/'extension10_controller'
    out.mkdir(exist_ok=False)
    partner = V2/'results/partner_phi4_awq_20261003'
    decision = V2/'reports/P4_FULL_SAMPLING_EXTEND10_20261003.md'
    state = dict(status='waiting_for_partner', started_at=timestamp(), pid=os.getpid(),
                 target=10, decision_sha256=hashlib.sha256(decision.read_bytes()).hexdigest(),
                 controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(out/'registration.json', state)
    write(out/'state.json', state)
    try:
        deadline = time.monotonic()+3600
        while True:
            p = json.loads((partner/'state.json').read_text())
            if p['status'] == 'failed':
                raise RuntimeError('partner window engineering failure; inspect restoration first')
            if p['status'] == 'completed':
                assert p['qualification']['episodes'] == p['qualification']['ok_episodes'] == 40
                restored(partner/'window/handoff', 0)
                if p['qualification']['qualified']:
                    raise RuntimeError('qualified partner: execute predeclared transfer before extension')
                break
            if time.monotonic() > deadline:
                raise TimeoutError('partner prerequisite exceeded one hour')
            time.sleep(20)
        prior = json.loads((root/'state.json').read_text())
        assert prior['status'] == 'completed_health_pass' and prior['target'] == 2
        assert json.loads((root/'replay/verification.json').read_text())['llm_episodes_missing_partner_trace'] == 0
        assert json.loads((root/'sampling_verification.json').read_text())['all_probability_gates_passed']
        preserved = {}
        for arm in ('own_c0', 'team_c0'):
            folder = root/f'{arm}_s1'
            contract = json.loads((folder/'run/training_contract.json').read_text())
            assert all(hashlib.sha256((V2/n).read_bytes()).hexdigest() == h for n, h in contract['source_sha256'].items())
            assert (folder/'run/adapters/it0002/optimizer.pt').is_file()
            for f in (folder/'checkpoints/it0002').iterdir():
                preserved[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
        write(out/'preserved_it0002_sha256.json', preserved)
        state.update(status='training_to_10', gpu_started_at=timestamp())
        write(out/'state.json', state)
        with (out/'training.log').open('x') as log:
            subprocess.run([PY, '-u', '-m', 'ops.short_rl_validation', '--output', str(root), '--target', '10'],
                           cwd=V2, stdout=log, stderr=subprocess.STDOUT, check=True)
        state.update(status='auditing', updated_at=timestamp())
        write(out/'state.json', state)
        with (out/'analysis.log').open('x') as log:
            for command in (
                [PY, '-m', 'analysis.short_rl_validation', str(root)],
                [PY, '-m', 'analysis.replay_short_rl', str(root), '--output', str(root/'replay_it0010')],
                [PY, '-m', 'analysis.full_sampling_validation', str(root)],
            ):
                subprocess.run(command, cwd=V2, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        assert all(hashlib.sha256(Path(n).read_bytes()).hexdigest() == h for n, h in preserved.items())
        assert json.loads((root/'replay_it0010/verification.json').read_text())['llm_episodes_missing_partner_trace'] == 0
        assert json.loads((root/'sampling_verification.json').read_text())['all_probability_gates_passed']
        for arm in ('own_c0', 'team_c0'):
            for gpu, folder in ((0, 'server_handoff'), (1, 'train_handoff')):
                restored(root/f'{arm}_s1/chunk_0010/{folder}', gpu)
        for name in ('SAMPLING_REPORT.md', 'sampling_verification.json'):
            shutil.copy2(root/name, root/'analysis_it0010'/name)
        final = json.loads((root/'state.json').read_text())
        state.update(status=final['status'], analysis_completed=True, preserved_it0002_verified=True)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['updated_at'] = timestamp()
        write(out/'state.json', state)


if __name__ == '__main__':
    main()
