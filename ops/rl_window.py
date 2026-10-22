"""RL GPU windows (PHASE3_6 §3B/3C, mode S). Always launched through gpu5_with_occupiers.py.

role=serve   start vLLM for --model (optionally with runtime LoRA), then either run the command after
             `--` with SERVER=http://127.0.0.1:<port> (single-GPU jobs, e.g. G3 audit / evaluation), or,
             with --until FILE, keep serving until FILE exists (paired with a role=client window).
role=client  wait for the server's /health, run the command after `--` on this GPU, then touch --done.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

# GPU5 default; other hosts (ops/h200/env.sh) set COOP_WORKSPACE and COOP_VLLM_PY.
WORKSPACE = Path(os.environ.get('COOP_WORKSPACE', '/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922'))
V2 = Path(os.environ.get('COOP_V2', WORKSPACE / 'v2'))              # code checkout (cwd of jobs)
CACHE = Path(os.environ.get('COOP_CACHE', V2 / 'cache'))            # tmp / HF / vLLM / compiler caches


def healthy(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def base_env():
    compiler = V2 / 'tools/compiler/bin'  # GPU5 only; elsewhere the system compiler is used
    tools = dict(CC=str(compiler / 'x86_64-conda-linux-gnu-cc'),
                 CXX=str(compiler / 'x86_64-conda-linux-gnu-c++')) if compiler.exists() else {}
    return dict(os.environ, **tools, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                TMPDIR=str(CACHE / 'tmp'), HF_HOME=str(CACHE / 'huggingface'),
                VLLM_CACHE_ROOT=str(CACHE / 'vllm'),
                TORCHINDUCTOR_CACHE_DIR=str(CACHE / 'inductor'),
                TRITON_CACHE_DIR=str(CACHE / 'triton'),
                VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', VLLM_ALLOW_RUNTIME_LORA_UPDATING='True',
                LOCAL_SERVER_API_KEY='local-only-no-auth',
                SPLITORDER_DISPLAY='v3')


def serve(args, command):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    env = base_env()
    server_cmd = [os.environ.get('COOP_VLLM_PY', str(WORKSPACE / '.venv-vllm/bin/python')),
                  '-m', 'vllm.entrypoints.openai.api_server',
                  '--model', args.model, '--served-model-name', args.served_name or args.model, '--host', '127.0.0.1',
                  '--port', str(args.port), '--gpu-memory-utilization', str(args.gpu_util),
                  '--max-model-len', str(args.max_model_len), '--max-num-seqs', '64', '--dtype', 'bfloat16',
                  '--seed', '0']
    if args.tp > 1:
        server_cmd += ['--tensor-parallel-size', str(args.tp)]
    if args.lora:
        server_cmd += ['--enable-lora', '--max-lora-rank', '16', '--max-loras', '4']
    if args.conservative:
        server_cmd += ['--no-enable-prefix-caching', '--enforce-eager']
    (output / 'server_command.json').write_text(json.dumps(server_cmd, indent=2))
    server = None
    try:
        with (output / 'server.log').open('x') as log:
            server = subprocess.Popen(server_cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while server.poll() is None and time.monotonic() < deadline and not healthy(args.port):
            time.sleep(2)
        if not healthy(args.port):
            raise RuntimeError('server not ready')
        (output / 'server_ready').write_text(str(time.time()))
        if args.until:
            until = Path(args.until)
            while not until.exists():
                if server.poll() is not None:
                    raise RuntimeError('server exited while serving')
                time.sleep(5)
        else:
            run_env = dict(env, SERVER=f'http://127.0.0.1:{args.port}')
            with (output / 'job.log').open('x') as log:
                subprocess.run(command, env=run_env, cwd=V2, stdout=log, stderr=subprocess.STDOUT,
                               check=True)
    finally:
        if server and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=30)


def client(args, command):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        deadline = time.monotonic() + 1200
        while not healthy(args.port):
            if time.monotonic() > deadline:
                raise RuntimeError('server never became healthy')
            time.sleep(5)
        with (output / 'job.log').open('x') as log:
            subprocess.run(command, env=dict(base_env(), SERVER=f'http://127.0.0.1:{args.port}'),
                           cwd=V2, stdout=log, stderr=subprocess.STDOUT, check=True)
    finally:
        if args.done:
            Path(args.done).write_text(str(time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=('serve', 'client'), required=True)
    parser.add_argument('--model')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--conservative', action='store_true', help='disable prefix caching and CUDA graphs')
    parser.add_argument('--gpu-util', type=float, default=0.85)
    parser.add_argument('--tp', type=int, default=1, help='vLLM tensor parallel size (32B on 80 GB cards: 2)')
    parser.add_argument('--served-name', help='served model name (default: --model); used for full-weight endpoints')
    parser.add_argument('--max-model-len', type=int, default=4096)
    parser.add_argument('--until')
    parser.add_argument('--done')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    (serve if args.role == 'serve' else client)(args, command)
