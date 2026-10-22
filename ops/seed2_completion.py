"""After the fixed seed2 pipeline completes, create the two-seed report on CPU only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from ops.phase4_recovery import PY,V2,timestamp,write


def main():
    root=V2/'results/guarded_seed2_replication_20261004'
    out=root/'completion_controller';out.mkdir(exist_ok=False)
    source=V2/'analysis/seed_replication_comparison.py'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    state=dict(status='waiting',started_at=timestamp(),pid=os.getpid(),no_gpu_calls=True,
               analysis_sha256=digest,deadline_hours=7)
    write(out/'registration.json',state);write(out/'state.json',state)
    try:
        deadline=time.monotonic()+7*3600
        while True:
            prior=json.loads((root/'state.json').read_text())
            if prior['status']=='failed':
                raise RuntimeError('preceding pipeline failed; no rerun or further model work launched')
            if prior['status']=='completed' and prior.get('analysis_completed'):break
            if time.monotonic()>deadline:raise TimeoutError('pipeline has not completed; observer does not interrupt it')
            time.sleep(30)
        assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
        state.update(status='analyzing',updated_at=timestamp());write(out/'state.json',state)
        with (out/'analysis.log').open('x') as log:
            subprocess.run([PY,'-m','analysis.seed_replication_comparison'],cwd=V2,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',SPLITORDER_DISPLAY='v3'),
                stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(status='completed',report='results/guarded_seed2_replication_20261004/comparison/REPORT.md')
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_at']=timestamp();write(out/'state.json',state)


if __name__=='__main__':main()
