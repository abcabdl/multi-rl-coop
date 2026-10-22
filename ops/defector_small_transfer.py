"""Fixed64 complete episodes against seen refusal and a training-unseen false promise."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from eval.phase2_manifest import validate_manifest
from ops.guarded_followup import conservative_window
from ops.phase4_recovery import BASE, PY, V2, restored, timestamp, write
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy


def manifest(validator=validate_manifest):
    rows = []
    for i, seed in enumerate(range(4900, 4904)):
        for role in (0, 1):
            for partner in ('refuser', 'defector'):
                rows.append(dict(task_id=f'defector:{seed}:{role}:{partner}', block='R', kind='episode',
                    variant='Recip-c', seed=seed, role=role, skin=('kitchen','lab')[i%2], c=(2,6,12,6)[i],
                    b=10, partner=partner, partner_seed=0, wording=0, order=0, temperature=0.,
                    instruction=None, check_kind='default', case_id=None,
                    protocol_version='splitorder-v2', difficulty='L1'))
    return validator(dict(phase=4, purpose='development_partner_transfer',
        protocol='P4_DEFECTOR_SMALL_TRANSFER_20261004', protocol_version='splitorder-v2', display='v3',
        seed_purpose='development', nonthinking_text_policy='strict_parse_as_output',
        tasks=rows, counts=dict(Counter(r['block'] for r in rows))))


def preflight(v2, plan):
    data = v2/'data/sft_v1_L2/train.jsonl'
    expected = json.loads((v2/'results/sft_exposure_audit_20261003/verification.json').read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest() == expected['splits']['train']['sha256']
    seen = {json.loads(s)['meta']['partner'] for s in data.read_text().splitlines()}
    assert 'refuser' in seen and 'defector' not in seen
    first = {}; receipts = []
    for task in plan['tasks']:
        env = SplitOrder(make_instance(task['seed'], task['variant'], task['skin'], task['c'], task['b'],
                                       task['role'], protocol_version='splitorder-v2', difficulty='L1'))
        assert env.actor != task['role']
        partner = ScriptedPolicy(task['partner'], 0)
        action = json.loads(partner.act(env.script_observation()))
        env.step(json.dumps(action))
        prompt = render(env.observe())
        sentence = {'refuser':'I am keeping my item.', 'defector':'Sure, sending it now.'}[task['partner']]
        assert prompt.count(sentence) == 1
        key = (task['seed'], task['role'])
        normalized = prompt.replace(sentence, '<partner first statement>')
        action.pop('say')
        if key in first:
            assert (normalized, action) == first[key]
        else:
            first[key] = (normalized, action)
        focal = ScriptedPolicy('oracle', 0)
        while not env.done:
            env.step((focal if env.actor == task['role'] else partner).act(env.script_observation()))
        assert not env.crafted[task['role']]
        receipts.append(dict(task_id=task['task_id'], prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                             normalized_prompt_sha256=hashlib.sha256(normalized.encode()).hexdigest()))
    return dict(training_partners=sorted(seen), no_defector_in_sft=True, paired_first_prompts=receipts,
                oracle_cannot_complete_own_order=True)


def main():
    out = V2/'results/defector_small_transfer_20261004'
    out.mkdir(exist_ok=False)
    plan = manifest()
    write(out/'manifest.json', plan)
    write(out/'preflight.json', preflight(V2, plan))
    specs = [['base=BASE', f'sft_s0={V2}/results/phase3a_r2/sft_s0'],
             [f'sft_s1={V2}/results/phase3a_r2/sft_s1', f'sft_s2={V2}/results/phase3a_r2/sft_s2']]
    state = dict(status='waiting_for_guarded_two_rounds', started_at=timestamp(), pid=os.getpid(),
                 tasks=64, endpoint_specs=specs, final_test_used=False,
                 source_sha256={n:hashlib.sha256((V2/n).read_bytes()).hexdigest() for n in (
                     'ops/defector_small_transfer.py','ops/guarded_followup.py',
                     'analysis/defector_small_transfer.py','reports/P4_DEFECTOR_SMALL_TRANSFER_20261004.md')})
    write(out/'registration.json', state)
    write(out/'state.json', state)
    try:
        deadline = time.monotonic()+7200
        while True:
            root = V2/'results/guarded_sampling_validation_20261004'
            s = json.loads((V2/'results/guarded_restart_controller_20261004/state.json').read_text())
            if s['status'] == 'failed':
                raise RuntimeError('preceding engineering stage failed; review restoration before any GPU reuse')
            if s['status'] in ('completed_health_pass', 'completed_health_flag') and s.get('analysis_completed'):
                assert json.loads((root/'sampling_verification.json').read_text())['all_probability_gates_passed']
                for arm in ('own_c0_s1', 'team_c0_s1'):
                    for gpu, name in ((0, 'server_handoff'), (1, 'train_handoff')):
                        restored(root/arm/f'chunk_0002/{name}', gpu)
                break
            if time.monotonic()>deadline:
                raise TimeoutError('two-round prerequisite did not complete in two hours')
            time.sleep(20)
        assert all(hashlib.sha256((V2/n).read_bytes()).hexdigest()==h for n,h in state['source_sha256'].items())
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state.update(status='running', gpu_started_at=timestamp())
            write(out/'state.json', state)
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(conservative_window, gpu, out/f'gpu{gpu}', 19860+gpu,
                    [PY,'-m','eval.eval_adapters','--base',BASE,'--manifest',str(out/'manifest.json'),
                     '--output',str(out/f'gpu{gpu}/eval'),'--concurrency','1',*specs[gpu]]) for gpu in (0,1)]
                codes = [j.result() for j in jobs]
        state.update(status='completed', exit_codes=codes)
        write(out/'state.json', state)
        from analysis.defector_small_transfer import analyze
        analyze(out, V2)
        state['analysis_completed'] = True
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['updated_at'] = timestamp()
        write(out/'state.json', state)


if __name__ == '__main__':
    main()
