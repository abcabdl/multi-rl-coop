"""Paired training window; restore trainer GPU before CPU-driven health evaluation."""
import json
import subprocess

from ops.phase4_recovery import BASE, PY, V2, launch, restored, serving, timestamp, wrapper, write
from ops.rl_window import base_env


def run_pilot_chunk(folder, arm, sigma, target, manifest, port, conservative=False):
    chunk = folder/f'chunk_{target:04d}'
    chunk.mkdir(parents=True, exist_ok=False)
    (chunk/'worker.json').write_bytes((folder/'next_worker.json').read_bytes())
    config = json.loads((chunk/'worker.json').read_text())
    server_done, train_done = chunk/'server_done', chunk/'train_done'
    server_command = serving(BASE, port, chunk/'serve', until=server_done, lora=True)
    if conservative:
        server_command.append('--conservative')
    server = launch(wrapper(0, chunk/'server_handoff', server_command), chunk/'server.controller.log')
    client_code = eval_code = None
    trainer_receipt = None
    try:
        client = launch(wrapper(1, chunk/'train_handoff', [PY, '-u', 'ops/rl_window.py',
            '--role', 'client', '--port', str(port), '--output', str(chunk/'client'),
            '--done', str(train_done), '--', *config['train']]), chunk/'train.controller.log')
        client_code = client.wait()
        trainer_receipt = restored(chunk/'train_handoff', 1)
        if client_code or trainer_receipt['job_exit_code']:
            raise RuntimeError('trainer failed; health evaluation not started')
        with (chunk/'evaluation.log').open('x') as log:
            eval_code = subprocess.run(config['eval'], cwd=V2, stdout=log, stderr=subprocess.STDOUT,
                env=dict(base_env(), CUDA_VISIBLE_DEVICES='', SERVER=f'http://127.0.0.1:{port}'),
                timeout=5400).returncode
    finally:
        server_done.touch(exist_ok=True)
        server_code = server.wait()
        server_receipt = restored(chunk/'server_handoff', 0)
        write(chunk/'stage_result.json', {'client_exit': client_code, 'eval_exit': eval_code,
              'server_exit': server_code, 'receipts': [server_receipt, trainer_receipt],
              'trainer_restored_before_eval': trainer_receipt is not None,
              'ended_at': timestamp()})
    if eval_code or server_code or server_receipt['job_exit_code']:
        raise RuntimeError('health evaluation or inference server failed')
    if conservative:
        lines = (chunk/'serve/server.log').read_text(errors='replace').splitlines()
        evidence = [s for s in lines if 'enforce_eager=True' in s and 'enable_prefix_caching=False' in s]
        if not evidence:
            raise RuntimeError('conservative backend settings not attested in actual server log')
        write(chunk/'backend_verification.json', {'conservative': True, 'excerpts': evidence[:2]})
