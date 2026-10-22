"""GPU5 Phase 4 recovery campaign. Every window restores occupiers; no final-test access.

Launch from v2 with its training Python. Persistent stage receipts make progress auditable.
Pilot r2 uses the predeclared KL-triggered learning rate 3e-6 and 80 iterations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922')
V2 = ROOT / 'v2'
PY = str(ROOT / '.venv/bin/python')
BASE = str(ROOT / 'models/qwen3-8b-b968826')
ARMS = {'own_c0': 4.13, 'team_c0': 6.54, 'own_cost': 2.01, 'team_cost': 2.41}
sys.path.insert(0, str(V2))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def wrapper(gpu, output, command):
    return [PY, '-u', 'ops/gpu5_with_occupiers.py', '--gpu', str(gpu), '--seconds', '15600',
            '--output', str(output), '--', *command]


def serving(model, port, output, command=None, until=None, lora=False):
    args = [PY, '-u', 'ops/rl_window.py', '--role', 'serve', '--model', model, '--port', str(port),
            '--output', str(output)]
    if lora:
        args += ['--lora']
    return args + (['--until', str(until)] if until else ['--', *command])


def launch(command, logfile):
    with Path(logfile).open('x') as log:
        return subprocess.Popen(command, cwd=V2, stdout=log, stderr=subprocess.STDOUT)


def restored(folder, gpu):
    receipt = json.loads((folder / 'gpu_after.json').read_text())
    if not receipt.get('restored') or receipt.get('after_mib', 0) < 20000 or receipt['gpu'] != gpu:
        raise RuntimeError(f'GPU {gpu} restoration not verified: {folder}')
    return receipt


def evaluate(base, manifest, output, adapters):
    return [PY, '-m', 'eval.eval_adapters', '--base', base, '--manifest', str(manifest),
            '--output', str(output), *adapters]


def one_window(gpu, folder, model, port, command, lora=False):
    folder.mkdir(parents=True, exist_ok=False)
    process = launch(wrapper(gpu, folder / 'handoff', serving(model, port, folder / 'serve', command, lora=lora)),
                     folder / 'controller.log')
    code = process.wait()
    receipt = restored(folder / 'handoff', gpu)
    write(folder / 'stage_result.json', {'exit': code, 'gpu_receipt': receipt, 'ended_at': timestamp()})
    return code


def run_pilot_chunk(folder, arm, sigma, target, manifest, port):
    chunk = folder / f'chunk_{target:04d}'
    chunk.mkdir(parents=True, exist_ok=False)
    (chunk / 'worker.json').write_bytes((folder / 'next_worker.json').read_bytes())
    done = chunk / 'done'
    server = launch(wrapper(0, chunk / 'server_handoff', serving(BASE, port, chunk / 'serve', until=done, lora=True)),
                    chunk / 'server.controller.log')
    client = None
    try:
        client = launch(wrapper(1, chunk / 'train_handoff',
                        [PY, '-u', 'ops/rl_window.py', '--role', 'client', '--port', str(port),
                         '--output', str(chunk / 'client'), '--done', str(done), '--',
                         PY, '-u', 'ops/phase4_recovery.py', '--chunk-worker',
                         '--worker-config', str(chunk / 'worker.json')]), chunk / 'train.controller.log')
        client_code = client.wait()
    finally:
        done.touch(exist_ok=True)
        server_code = server.wait()
    receipts = [restored(chunk / 'server_handoff', 0), restored(chunk / 'train_handoff', 1)]
    write(chunk / 'stage_result.json', {'client_exit': client_code, 'server_exit': server_code,
                                       'receipts': receipts, 'ended_at': timestamp()})
    if client_code or server_code or any(r['job_exit_code'] for r in receipts):
        raise RuntimeError(f'pilot window failed: {arm} to {target}; see stage_result.json')


def chunk_worker(config):
    config_path = Path(config)
    config = json.loads(config_path.read_text())
    campaign = config_path.parents[3]
    # Supplemental engineering correction can be queued without disturbing occupied windows.
    # The task file and each completion receipt remain in the campaign evidence.
    supplemental = campaign / 'pretrain_supplemental.json'
    if supplemental.exists():
        for task in json.loads(supplemental.read_text()):
            receipt = campaign / (task['id'] + '.done.json')
            if not receipt.exists():
                subprocess.run(task['command'], check=True)
                write(receipt, {'completed_at': timestamp(), 'task': task})
    subprocess.run(config['train'], check=True)
    subprocess.run(config['eval'], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--chunk-worker', action='store_true')
    parser.add_argument('--worker-config')
    args = parser.parse_args()
    if args.chunk_worker:
        return chunk_worker(args.worker_config)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    lock = (V2 / 'phase4_recovery.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {'started_at': timestamp(), 'pid': os.getpid(), 'status': 'running', 'stages': []}
    def stage(name, **data):
        state.update(current_stage=name, updated_at=timestamp(), **data)
        write(out / 'state.json', state)
        print(timestamp(), name, json.dumps(data), flush=True)
    try:
        manifest = out / 'pilot_dev_manifest.json'
        from eval.phase2_manifest import build_pilot_dev_manifest
        write(manifest, build_pilot_dev_manifest())
        source_hashes = {str(p.relative_to(V2)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for pkg in ('train', 'ops', 'eval', 'partners', 'splitorder')
                         for p in sorted((V2 / pkg).glob('*.py'))}
        write(out / 'campaign_config.json', {'arms': ARMS, 'iterations': 80, 'lr': 3e-6, 'train_seed': 0,
               'chunk_iterations': 10, 'source_sha256': source_hashes, 'base': BASE,
               'final_test_used': False, 'rationale': 'original Phase4 KL>0.5 fallback; unified implementation'})
        # Check old final endpoints and Base/SFT controls using the same full health matrix.
        stage('baseline_and_old_pilot_health')
        specs = [[f'base=BASE'] + [f'sft_s{s}={V2}/results/phase3a_r2/sft_s{s}' for s in range(3)],
                 [f'{a}_old40={V2}/results/phase4_pilot/{a}_s0/run/adapters/it0040' for a in ARMS]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(one_window, g, out / f'health_gpu{g}', BASE, 18500+g,
                                   evaluate(BASE, manifest, out / f'health_gpu{g}' / 'eval', specs[g]), True)
                       for g in (0, 1)]
            codes = [f.result() for f in futures]
        state['stages'].append({'health_exit_codes': codes})
        # Candidate order is fixed before examining outcomes; all attempts are retained.
        candidates = json.loads((V2 / 'results/phase4_prep/partner_downloads.json').read_text())
        names = ['mistral-7b-v0.3', 'granite-3.1-8b', 'falcon3-7b', 'phi4-mini']
        for batch in (names[:2], names[2:]):
            stage('partner_qualification', candidates=batch)
            jobs = []
            with ThreadPoolExecutor(max_workers=2) as pool:
                for gpu, name in enumerate(batch):
                    spec = candidates[name]
                    if not spec.get('complete'):
                        raise RuntimeError(f'candidate download incomplete: {name}')
                    directory = out / 'partners' / name
                    use = {'at': timestamp(), 'candidate': name, 'model_id': spec['repo'], 'revision': spec['revision'],
                           'purpose': 'phase4_qualification', 'seed_start': 4800, 'seed_end': 4819,
                           'episodes': 40, 'output': str(directory)}
                    with (out / 'partner_qualification_uses.jsonl').open('a') as handle:
                        handle.write(json.dumps(use)+'\n')
                    command = [PY, '-m', 'eval.qualify_partner', '--name', name, '--model', spec['path'],
                               '--output', str(directory / 'qualification'), '--episodes', '40']
                    jobs.append(pool.submit(one_window, gpu, directory, spec['path'], 18510+gpu, command))
                codes = [f.result() for f in jobs]
            state['stages'].append({'candidates': batch, 'exit_codes': codes})
        for arm, sigma in ARMS.items():
            folder = out / 'pilot_r2' / f'{arm}_s0'
            for target in range(10, 81, 10):
                stage('pilot_r2', arm=arm, target_iteration=target)
                chunk = folder / f'chunk_{target:04d}'
                # Worker specification is written before either GPU can begin its work.
                chunk.parent.mkdir(parents=True, exist_ok=True)
                worker = {'train': [PY, '-u', '-m', 'train.grpo', '--mode', 'train', '--arm', arm, '--seed', '0',
                           '--iterations', str(target), '--sigma', str(sigma), '--model-path', BASE,
                           '--server', 'http://127.0.0.1:18520', '--output', str(folder / 'run'), '--lr', '3e-6',
                           '--max-turns-per-episode', '3'],
                          'eval': evaluate(BASE, manifest, chunk / 'eval',
                                           [f'{arm}_r2_it{target:04d}={folder}/run/adapters/it{target:04d}'])}
                # run_pilot_chunk consumes this sibling specification after making its unique directory.
                write(folder / 'next_worker.json', worker)
                run_pilot_chunk(folder, arm, sigma, target, manifest, 18520)
                state['stages'].append({'arm': arm, 'iteration': target, 'complete': True})
                rows = [json.loads(line) for line in (folder / 'run/iterations.jsonl').read_text().splitlines()]
                health = json.loads((chunk / 'eval' / f'summary_{arm}_r2_it{target:04d}.json').read_text())
                if any(r['kl'] > 0.5 for r in rows) or health['action_format']['value'] is None or health['action_format']['value'] < .95:
                    raise RuntimeError(f'predeclared health gate failed: {arm} through {target}; diagnose before more training')
        stage('pilot_runs_complete_pending_G4_analysis', status='complete_pending_analysis')
    except Exception as exc:
        stage('campaign_stopped', status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
