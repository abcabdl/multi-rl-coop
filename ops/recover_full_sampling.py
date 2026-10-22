"""Finish the fixed two-round experiment after an occupier-only failure; retain the failure record."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import ARMS, BASE, PY, V2, one_window, restored, timestamp, write
from ops.short_rl_validation import health_gate
from ops.short_rl_window import run_pilot_chunk


def snapshot(folder):
    target = folder/'checkpoints/it0002'
    target.mkdir(parents=True, exist_ok=False)
    for p in (folder/'run/adapters/it0002').iterdir():
        if p.name != 'optimizer.pt':
            shutil.copy2(p, target/p.name)
    return target


def main():
    out = V2/'results/full_sampling_validation_20261003'
    recovery = out/'recovery'
    recovery.mkdir(exist_ok=False)
    incident = V2/'results/occupier_recovery_20261003'
    smoke = json.loads((incident/'smoke_results.json').read_text())
    assert len(smoke) == 2 and all(r['exit'] == 0 and r['receipt']['restored'] for r in smoke)
    state = json.loads((out/'state.json').read_text())
    assert state['status'] == 'failed' and state['current_arm'] == 'own_c0' and state['target'] == 2
    write(recovery/'original_failed_state.json', state)
    own = out/'own_c0_s1'
    rows = [json.loads(s) for s in (own/'run/iterations.jsonl').read_text().splitlines()]
    assert [r['iteration'] for r in rows] == [1, 2]
    contract = json.loads((own/'run/training_contract.json').read_text())
    assert all(hashlib.sha256((V2/name).read_bytes()).hexdigest() == digest
               for name, digest in contract['source_sha256'].items())
    control = dict(status='running', started_at=timestamp(), pid=os.getpid(),
        original_training_repeated=False, original_failure_preserved=True,
        source_sha256={name: hashlib.sha256((V2/name).read_bytes()).hexdigest()
                       for name in ('ops/recover_full_sampling.py', 'ops/gpu5_with_occupiers.py')})
    write(recovery/'registration.json', control)
    write(recovery/'state.json', control)
    with (V2/'phase4_recovery.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            state.update(status='running_recovery', recovery=str(recovery), updated_at=timestamp())
            write(out/'state.json', state)
            adapter = snapshot(own)
            own_name = 'own_c0_s1_it0002'
            eval_out = own/'chunk_0002/eval'
            assert not eval_out.exists()
            code = one_window(0, recovery/'own_health', BASE, 19100,
                [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest', str(out/'health_manifest.json'),
                 '--output', str(eval_out), '--concurrency', '1', 'base=BASE', f'{own_name}={adapter}'], True)
            if code:
                raise RuntimeError('recovered Own/Base health evaluation failed')
            baseline = json.loads((eval_out/'summary_base.json').read_text())
            health = json.loads((eval_out/f'summary_{own_name}.json').read_text())
            gate = health_gate(rows, health, baseline)
            write(own/'chunk_0002/health_gate.json', gate)
            state['stages'].append(dict(arm='own_c0', target=2, gate=gate, ended_at=timestamp(),
                                       recovered_health_window=str(recovery/'own_health')))
            state.update(current_arm='team_c0', updated_at=timestamp())
            write(out/'state.json', state)

            team = out/'team_c0_s1'
            team.mkdir(exist_ok=False)
            train = [PY, '-u', '-m', 'train.grpo', '--mode', 'train', '--arm', 'team_c0', '--seed', '1',
                     '--iterations', '2', '--sigma', str(ARMS['team_c0']), '--model-path', BASE,
                     '--server', 'http://127.0.0.1:19100', '--output', str(team/'run'), '--lr', '3e-6',
                     '--max-turns-per-episode', '3']
            endpoint = 'team_c0_s1_it0002'
            evaluation = [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest', str(out/'health_manifest.json'),
                '--output', str(team/'chunk_0002/eval'), '--concurrency', '1',
                f'{endpoint}={team}/run/adapters/it0002']
            write(team/'next_worker.json', {'train': train, 'eval': evaluation})
            run_pilot_chunk(team, 'team_c0', ARMS['team_c0'], 2, out/'health_manifest.json', 19100)
            snapshot(team)
            team_contract = json.loads((team/'run/training_contract.json').read_text())
            assert team_contract['source_sha256'] == contract['source_sha256']
            rows = [json.loads(s) for s in (team/'run/iterations.jsonl').read_text().splitlines()]
            health = json.loads((team/f'chunk_0002/eval/summary_{endpoint}.json').read_text())
            gate = health_gate(rows, health, baseline)
            write(team/'chunk_0002/health_gate.json', gate)
            state['stages'].append(dict(arm='team_c0', target=2, gate=gate, ended_at=timestamp()))
            state.update(status='completed_health_pass' if all(s['gate']['passed'] for s in state['stages'])
                         else 'completed_health_flag', ended_at=timestamp())
            write(out/'state.json', state)
            with (recovery/'analysis.log').open('x') as log:
                for command in (
                    [PY, '-m', 'analysis.short_rl_validation', str(out)],
                    [PY, '-m', 'analysis.replay_short_rl', str(out), '--output', str(out/'replay')],
                    [PY, '-m', 'analysis.full_sampling_validation', str(out)],
                ):
                    subprocess.run(command, cwd=V2, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            replay = json.loads((out/'replay/verification.json').read_text())
            assert replay['llm_episodes_missing_partner_trace'] == 0
            for g, folder in ((0, 'server_handoff'), (1, 'train_handoff')):
                restored(team/f'chunk_0002/{folder}', g)
            control.update(status=state['status'], analysis_completed=True, all_partner_traces_replayed=True)
        except Exception as exc:
            control.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            state.update(status='failed_recovery', error=control['error'])
            write(out/'state.json', state)
            raise
        finally:
            control['updated_at'] = timestamp()
            write(recovery/'state.json', control)


if __name__ == '__main__':
    main()
