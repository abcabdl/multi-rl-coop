"""One already-authorized GPU window, always launched by gpu5_with_occupiers.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

WORKSPACE = Path('/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922')


def launch(args):
    prep = WORKSPACE / 'v2/results/phase2_prep'
    checked = json.loads((prep / 'model_check.json').read_text())[args.model]
    assert checked['verified']
    revision = checked['revision']
    model = WORKSPACE / ('models/qwen3-4b-original-1cfa9a7' if args.model == '4b'
                         else 'models/qwen3-8b-' + revision[:7])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               CC=str(WORKSPACE / 'v2/tools/compiler/bin/x86_64-conda-linux-gnu-cc'),
               CXX=str(WORKSPACE / 'v2/tools/compiler/bin/x86_64-conda-linux-gnu-c++'),
               TMPDIR=str(WORKSPACE / 'v2/cache/tmp'),
               HF_HOME=str(WORKSPACE / 'v2/cache/huggingface'),
               VLLM_CACHE_ROOT=str(WORKSPACE / 'v2/cache/vllm'),
               TORCHINDUCTOR_CACHE_DIR=str(WORKSPACE / 'v2/cache/inductor'),
               TRITON_CACHE_DIR=str(WORKSPACE / 'v2/cache/triton'),
               LOCAL_SERVER_API_KEY='local-only-no-auth', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
    server_python = str(WORKSPACE / '.venv-vllm/bin/python')
    configurations = [(4096, False)] if args.model == '4b' else [(4096, False), (3072, False), (3072, True)]
    server = None
    try:
        for attempt, (length, eager) in enumerate(configurations):
            command = [server_python, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model),
                       '--served-model-name', str(model), '--host', '127.0.0.1', '--port', str(args.port),
                       '--gpu-memory-utilization', '0.85', '--max-model-len', str(length),
                       '--max-num-seqs', '64', '--dtype', 'bfloat16', '--seed', '0']
            if eager:
                command.append('--enforce-eager')
            (output / f'server_command_{attempt}.json').write_text(json.dumps(command, indent=2))
            log_path = output / f'server_{attempt}.log'
            with log_path.open('x') as log:
                server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            ready = False
            deadline = time.monotonic() + 900
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/health', timeout=2) as response:
                        ready = response.status == 200
                    if ready:
                        break
                except Exception:
                    time.sleep(2)
            if ready:
                break
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=60)
            text = log_path.read_text(errors='replace').lower()
            if not any(marker in text for marker in ('out of memory', 'no available memory', 'not enough memory', 'insufficient memory')):
                raise RuntimeError('server failed for a non-OOM reason; no configuration retry')
        if not ready:
            raise RuntimeError('allowed server configurations exhausted')
        (output / 'server_launch.json').write_text(json.dumps({
            'pid': server.pid, 'command': command, 'revision': revision, 'model_path': str(model),
            'cuda_visible_devices': env.get('CUDA_VISIBLE_DEVICES'), 'max_model_len': length,
            'enforce_eager': eager}, indent=2))
        cap = args.max_tokens
        for attempt in range(2 if args.smoke else 1):
            run_dir = output / f'run_cap{cap}'
            command = [sys.executable, '-m', 'eval.run_eval', '--manifest', str(args.manifest),
                       '--output', str(run_dir), '--concurrency', '32', '--base-url', f'http://127.0.0.1:{args.port}/v1',
                       '--model', str(model), '--local-path', str(model), '--model-id', f'Qwen/Qwen3-{args.model.upper()}',
                       '--revision', revision, '--model-check', str(prep / 'model_check.json'), '--max-tokens', str(cap)]
            started = time.monotonic()
            with (output / f'runner_cap{cap}.log').open('x') as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            elapsed = time.monotonic() - started
            replies = []
            for p in run_dir.glob('*/trace.jsonl'):
                for line in p.read_text().splitlines():
                    row = json.loads(line)
                    if row.get('model_response'):
                        replies.append(row['model_response'])
            truncated = sum(r['finish_reason'] == 'length' for r in replies)
            measure = {'model': args.model, 'max_tokens': cap, 'elapsed_seconds': elapsed,
                       'generations': len(replies), 'truncated': truncated,
                       'truncation_rate': truncated / len(replies) if replies else None,
                       'estimated_7000_generations_seconds': elapsed * 7000 / len(replies) if replies else None}
            (output / f'measure_cap{cap}.json').write_text(json.dumps(measure, indent=2))
            print(json.dumps(measure), flush=True)
            if args.smoke and measure['truncation_rate'] is not None and measure['truncation_rate'] > .02 and cap == 256:
                cap = 512
                continue
            if not args.smoke:
                subprocess.run([sys.executable, '-m', 'eval.phase2_gate', str(run_dir)], env=env, check=True)
            break
    finally:
        if server and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('4b', '8b'), required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--smoke', action='store_true')
    launch(parser.parse_args())
