"""Diagnostic GPU window (vLLM server + eval module); launched by gpu5_with_occupiers.py."""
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
               VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
    command = [str(WORKSPACE / '.venv-vllm/bin/python'), '-m', 'vllm.entrypoints.openai.api_server',
               '--model', str(model), '--served-model-name', str(model), '--host', '127.0.0.1',
               '--port', str(args.port), '--gpu-memory-utilization', '0.85',
               '--max-model-len', str(args.max_model_len), '--max-num-seqs', '64',
               '--dtype', 'bfloat16', '--seed', '0']
    (output / 'server_command.json').write_text(json.dumps(command, indent=2))
    server = None
    try:
        with (output / 'server.log').open('x') as log:
            server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline, ready = time.monotonic() + 900, False
        while server.poll() is None and time.monotonic() < deadline and not ready:
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/health', timeout=2) as response:
                    ready = response.status == 200
            except Exception:
                time.sleep(2)
        if not ready:
            raise RuntimeError('server not ready')
        run = [sys.executable, '-m', 'eval.' + args.module, '--v2-manifest', str(args.manifest),
               '--base-url', f'http://127.0.0.1:{args.port}/v1', '--model', str(model),
               '--output', str(output / 'run'), '--max-tokens', str(args.max_tokens)] + args.extra
        started = time.monotonic()
        with (output / 'runner.log').open('x') as log:
            subprocess.run(run, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        (output / 'timing.json').write_text(json.dumps({'runner_seconds': time.monotonic() - started,
                                                        'revision': revision, 'model': str(model)}))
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
    parser.add_argument('--module', default='diag_thinking')
    parser.add_argument('--max-tokens', type=int, default=2400)
    parser.add_argument('--max-model-len', type=int, default=4608)
    parser.add_argument('extra', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.extra = args.extra[1:] if args.extra[:1] == ['--'] else args.extra
    launch(args)
