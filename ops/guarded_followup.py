"""Explicit follow-up stages for guarded RL; no stage launches the next one automatically."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from ops.phase4_recovery import BASE, PY, V2, launch, restored, serving, timestamp, wrapper, write

ROOT = V2/'results/guarded_sampling_validation_20261004'
READOUT = V2/'results/guarded_sampling_readout_20261004'
LEARNING = V2/'results/guarded_sampling_learning_20261004'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require_stage(path, status):
    state = json.loads((path/'state.json').read_text())
    assert state['status'] == status and state.get('analysis_completed'), state
    return state


def conservative_window(gpu, folder, port, command):
    folder.mkdir(exist_ok=False)
    args = serving(BASE, port, folder/'serve', command=command, lora=True)
    args.insert(args.index('--'), '--conservative')
    proc = launch(wrapper(gpu, folder/'handoff', args), folder/'controller.log')
    code = proc.wait()
    receipt = restored(folder/'handoff', gpu)
    write(folder/'stage_result.json', dict(exit=code, gpu_receipt=receipt, ended_at=timestamp()))
    if code or receipt['job_exit_code']:
        raise RuntimeError(f'guarded evaluation window failed: GPU{gpu}')
    lines = (folder/'serve/server.log').read_text(errors='replace').splitlines()
    evidence = [s for s in lines if 'enforce_eager=True' in s and 'enable_prefix_caching=False' in s]
    assert evidence, 'conservative evaluation configuration not attested'
    write(folder/'backend_verification.json', dict(conservative=True, excerpts=evidence[:2]))
    return code


def extend(out, state):
    require_stage(V2/'results/guarded_restart_controller_20261004', 'completed_health_pass')
    prior = json.loads((ROOT/'state.json').read_text())
    assert prior['status'] == 'completed_health_pass' and prior['target'] == 2 and prior['conservative_server']
    assert json.loads((ROOT/'sampling_verification.json').read_text())['all_probability_gates_passed']
    assert json.loads((ROOT/'replay/verification.json').read_text())['llm_episodes_missing_partner_trace'] == 0
    preserved = {}
    for arm in ('own_c0_s1', 'team_c0_s1'):
        folder = ROOT/arm
        contract = json.loads((folder/'run/training_contract.json').read_text())
        assert all(digest(V2/n) == h for n,h in contract['source_sha256'].items())
        assert (folder/'run/adapters/it0002/optimizer.pt').is_file()
        for p in (folder/'checkpoints/it0002').iterdir():
            preserved[str(p)] = digest(p)
        for gpu, name in ((0, 'server_handoff'), (1, 'train_handoff')):
            restored(folder/f'chunk_0002/{name}', gpu)
    write(out/'preserved_it0002_sha256.json', preserved)
    for name in ('state.json', 'sampling_verification.json', 'SAMPLING_REPORT.md'):
        shutil.copy2(ROOT/name, out/('before_'+name))
    state.update(status='training_to_10', gpu_started_at=timestamp())
    write(out/'state.json', state)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', SPLITORDER_DISPLAY='v3')
    with (out/'training.log').open('x') as log:
        subprocess.run([PY, '-u', '-m', 'ops.short_rl_validation', '--output', str(ROOT),
                        '--target', '10', '--conservative-server'], cwd=V2, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    state.update(status='auditing', updated_at=timestamp())
    write(out/'state.json', state)
    with (out/'analysis.log').open('x') as log:
        for command in (
            [PY, '-m', 'analysis.short_rl_validation', str(ROOT)],
            [PY, '-m', 'analysis.replay_short_rl', str(ROOT), '--output', str(ROOT/'replay_it0010')],
            [PY, '-m', 'analysis.full_sampling_validation', str(ROOT)],
            [PY, '-m', 'analysis.full_sampling_skills', str(ROOT), '--output', str(ROOT/'skills_it0010')],
        ):
            subprocess.run(command, cwd=V2, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert all(digest(Path(p)) == h for p,h in preserved.items())
    assert json.loads((ROOT/'sampling_verification.json').read_text())['all_probability_gates_passed']
    assert json.loads((ROOT/'replay_it0010/verification.json').read_text())['llm_episodes_missing_partner_trace'] == 0
    for arm in ('own_c0_s1', 'team_c0_s1'):
        for gpu, name in ((0, 'server_handoff'), (1, 'train_handoff')):
            restored(ROOT/arm/f'chunk_0010/{name}', gpu)
        assert json.loads((ROOT/arm/'chunk_0010/backend_verification.json').read_text())['conservative']
    for name in ('sampling_verification.json', 'SAMPLING_REPORT.md'):
        shutil.copy2(ROOT/name, ROOT/'analysis_it0010'/name)
    state.update(status=json.loads((ROOT/'state.json').read_text())['status'],
                 analysis_completed=True, preserved_it0002_verified=True)


def readout(out, state):
    from ops.full_sampling_readout import build_manifest
    from analysis.full_sampling_readout import analyze
    require_stage(ROOT/'extension10_controller', 'completed_health_pass')
    manifest = build_manifest()
    manifest.update(protocol='P4_GUARDED_10_READOUT_20261004')
    write(out/'manifest.json', manifest)
    specs = [['base_full=BASE', f'own_full10={ROOT}/own_c0_s1/checkpoints/it0010'],
             [f'team_full10={ROOT}/team_c0_s1/checkpoints/it0010']]
    state.update(status='running', tasks=432, endpoint_specs=specs, manifest_sha256=digest(out/'manifest.json'))
    write(out/'state.json', state)
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(conservative_window, gpu, out/f'gpu{gpu}', 19850+gpu,
                [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest', str(out/'manifest.json'),
                 '--output', str(out/f'gpu{gpu}/eval'), '--concurrency', '1', *specs[gpu]]) for gpu in (0, 1)]
            codes = [j.result() for j in jobs]
    state.update(status='completed', exit_codes=codes)
    write(out/'state.json', state)
    result = analyze(out, ROOT, V2)
    state.update(analysis_completed=True, base_repeat_flag=result['base_repeat']['engineering_flag'])


def learning(out, state):
    from analysis.matched_learning_check import analyze
    prior = require_stage(READOUT, 'completed')
    assert not prior['base_repeat_flag']
    require_stage(ROOT/'extension10_controller', 'completed_health_pass')
    for gpu in (0, 1):
        restored(READOUT/f'gpu{gpu}/handoff', gpu)
    state.update(status='running', episodes=576)
    write(out/'state.json', state)
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        conservative_window(0, out/'window', 19852, [PY, '-m', 'eval.matched_learning_check',
            '--base', BASE, '--training', str(ROOT), '--output', str(out/'eval')])
    analyze(out)
    state.update(status='completed', analysis_completed=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('extend10', 'readout', 'learning'), required=True)
    args = p.parse_args()
    out = {'extend10': ROOT/'extension10_controller', 'readout': READOUT, 'learning': LEARNING}[args.stage]
    # A written decision must exist before any stage creates results or uses a GPU.
    protocol = V2/'reports/P4_GUARDED_EXTEND10_20261004.md'
    protocol_hash = digest(protocol)
    out.mkdir(exist_ok=False)
    state = dict(status='checking_prerequisites', started_at=timestamp(), pid=os.getpid(), stage=args.stage,
                 training_root=str(ROOT), source_sha256=digest(Path(__file__)), protocol_sha256=protocol_hash,
                 conservative_server=True, final_test_used=False)
    write(out/'registration.json', state)
    write(out/'state.json', state)
    try:
        {'extend10': extend, 'readout': readout, 'learning': learning}[args.stage](out, state)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['updated_at'] = timestamp()
        write(out/'state.json', state)


if __name__ == '__main__':
    main()
