"""One registered larger partner; wait for the repaired two-round campaign and verified download."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import PY, V2, one_window, restored, timestamp, write


def main():
    out = V2/'results/partner_phi4_awq_20261003'
    out.mkdir(exist_ok=False)
    prep = V2/'results/phi4_awq_preparation_20261003'
    preceding = V2/'results/full_sampling_validation_20261003'
    manifest = json.loads((prep/'download_manifest.json').read_text())
    policy = V2/'eval/qualify_large_partner.py'
    policy_hash = hashlib.sha256(policy.read_bytes()).hexdigest()
    oracle = json.loads((prep/'oracle_preflight.json').read_text())
    assert oracle['source_sha256'] == policy_hash and oracle['oracle_both_completed'] == 40
    state = dict(status='waiting_for_training_and_download', started_at=timestamp(),
        name='phi-4-14b-awq-075b93f', repo=manifest['repo'], revision=manifest['revision'],
        episodes=40, seed_start=4840, seed_end=4859, unassisted=True,
        scope='one larger 14B community AWQ candidate; not size-matched to previous 7-9B scope',
        policy_source_sha256=policy_hash,
        protocol_sha256=hashlib.sha256((V2/'reports/P4_LARGER_PARTNER_PRECHECK_20261003.md').read_bytes()).hexdigest())
    write(out/'registration.json', state)
    write(out/'state.json', state)
    try:
        deadline = time.monotonic()+4*3600
        receipt_path = prep/'download_receipt.json'
        while True:
            previous = json.loads((preceding/'recovery/state.json').read_text())
            if previous['status'] == 'failed':
                raise RuntimeError('preceding recovery failed; inspect before reserving GPU')
            if previous['status'].startswith('completed_health_') and previous.get('analysis_completed') and receipt_path.exists():
                for g, folder in ((0, 'server_handoff'), (1, 'train_handoff')):
                    restored(preceding/f'team_c0_s1/chunk_0002/{folder}', g)
                break
            if time.monotonic() > deadline:
                raise TimeoutError('prerequisites exceeded four hours')
            time.sleep(20)
        download = json.loads(receipt_path.read_text())
        assert download['complete'] and download['repo'] == state['repo'] and download['revision'] == state['revision']
        assert download['manifest_sha256'] == hashlib.sha256((prep/'download_manifest.json').read_bytes()).hexdigest()
        assert hashlib.sha256(policy.read_bytes()).hexdigest() == policy_hash
        state.update(status='running', gpu_started_at=timestamp(),
                     download_receipt_sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest())
        write(out/'state.json', state)
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            code = one_window(0, out/'window', download['model'], 19800,
                [PY, '-m', 'eval.qualify_large_partner', '--model', download['model'],
                 '--output', str(out/'qualification')])
        if code:
            raise RuntimeError(f'qualification window failed with exit {code}')
        q = json.loads((out/'qualification/qualification.json').read_text())
        assert q['episodes'] == 40
        server_log = out/'window/serve/server.log'
        evidence = [line.strip() for line in server_log.read_text(errors='replace').splitlines()
                    if 'awq_marlin' in line and 'prompt:' not in line]
        write(out/'backend_verification.json', dict(awq_marlin_logged=bool(evidence), excerpts=evidence[:10]))
        if not evidence:
            raise RuntimeError('AWQ Marlin backend not attested by server log')
        state.update(status='completed', qualification=q, exit_code=code)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['ended_at'] = timestamp()
        write(out/'state.json', state)
        rows = out/'qualification/episodes.jsonl'
        if rows.exists():
            count = sum(1 for _ in rows.open())
            log = V2/'results/partner_qualification_uses.jsonl'
            entry = dict(at=timestamp(), candidate=state['name'], model_id=state['repo'],
                revision=state['revision'], purpose='larger_unassisted_phase4_qualification',
                episodes=count, planned_episodes=40, seed_start=4840, seed_end=4859,
                output=str(out), registration_source=str(out/'registration.json'),
                status=state['status'], qualification=state.get('qualification'))
            with log.open('a') as handle:
                handle.write(json.dumps(entry)+'\n')


if __name__ == '__main__':
    main()
