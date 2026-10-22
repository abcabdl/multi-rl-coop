"""Deploy the small development-purpose validator only after active training has fully ended."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from ops.phase4_recovery import PY, V2, restored, timestamp, write


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    out=V2/'results/development_partner_deployment_20261004'
    out.mkdir(exist_ok=False)
    staging=V2/'results/development_partner_manifest_revision_20261004'
    state=dict(status='waiting_for_training',pid=os.getpid(),started_at=timestamp(),
               controller_sha256=digest(Path(__file__)),
               protocol_sha256=digest(V2/'reports/P4_DEFECTOR_SMALL_TRANSFER_20261004.md'))
    write(out/'registration.json',state);write(out/'state.json',state)
    try:
        deadline=time.monotonic()+7200
        while True:
            prior=json.loads((V2/'results/guarded_restart_controller_20261004/state.json').read_text())
            if prior['status']=='failed':raise RuntimeError('training infrastructure failure; no deployment')
            if prior['status'] in ('completed_health_pass','completed_health_flag') and prior.get('analysis_completed'):
                for arm in ('own_c0_s1','team_c0_s1'):
                    for gpu,name in ((0,'server_handoff'),(1,'train_handoff')):
                        restored(V2/f'results/guarded_sampling_validation_20261004/{arm}/chunk_0002/{name}',gpu)
                break
            if time.monotonic()>deadline:raise TimeoutError('active stage exceeded two-hour wait')
            time.sleep(20)
        meta=json.loads((staging/'registration.json').read_text())
        tests=json.loads((staging/'test_receipt.json').read_text())
        assert tests['count']==6 and tests['failed']==tests['skipped']==0
        live=V2/'eval/phase2_manifest.py';pending=staging/'phase2_manifest.py.pending'
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert digest(live)==meta['before_sha256'] and digest(pending)==meta['after_sha256']
            (out/'phase2_manifest.before.py').write_bytes(live.read_bytes())
            temporary=live.with_suffix('.dev_transfer_tmp');temporary.write_bytes(pending.read_bytes());temporary.replace(live)
            assert digest(live)==meta['after_sha256']
            write(out/'deployment.json',dict(meta,at=timestamp(),live=str(live),status='deployed'))
        state.update(status='running_small_transfer',deployed_at=timestamp());write(out/'state.json',state)
        with (out/'transfer.log').open('x') as log:
            subprocess.run([PY,'-u','-m','ops.defector_small_transfer'],cwd=V2,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',SPLITORDER_DISPLAY='v3'),
                stdout=log,stderr=subprocess.STDOUT,check=True)
        final=json.loads((V2/'results/defector_small_transfer_20261004/state.json').read_text())
        assert final['status']=='completed' and final['analysis_completed']
        state.update(status='completed',analysis_completed=True)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_at']=timestamp();write(out/'state.json',state)


if __name__=='__main__':main()
