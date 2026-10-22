"""Queue the predeclared small learning check after the fixed behavior readout restores GPUs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import BASE,PY,V2,one_window,restored,timestamp,write


def main():
    root=V2/'results/full_sampling_validation_20261003'
    prior=V2/'results/full_sampling_readout_20261003'
    out=V2/'results/full_sampling_learning_check_20261004';out.mkdir(exist_ok=False)
    state=dict(status='waiting_for_readout',pid=os.getpid(),started_at=timestamp(),episodes=576,
        policy='fixed10 checkpoints; no additional training; seen partners only',
        source_sha256={n:hashlib.sha256((V2/n).read_bytes()).hexdigest() for n in (
            'eval/matched_learning_check.py','ops/matched_learning_window.py','analysis/matched_learning_check.py',
            'reports/P4_MATCHED_LEARNING_CHECK_20261004.md')})
    write(out/'registration.json',state);write(out/'state.json',state)
    try:
        deadline=time.monotonic()+5*3600
        while True:
            s=json.loads((prior/'state.json').read_text())
            if s['status']=='failed':raise RuntimeError('preceding readout failed')
            if s['status']=='completed' and s.get('analysis_completed'):
                assert not s['base_repeat_flag']
                for g in (0,1):restored(prior/f'gpu{g}/handoff',g)
                assert json.loads((root/'state.json').read_text())['status']=='completed_health_pass'
                break
            if time.monotonic()>deadline:raise TimeoutError('preceding fixed readout exceeded five hours')
            time.sleep(20)
        assert all(hashlib.sha256((V2/n).read_bytes()).hexdigest()==h for n,h in state['source_sha256'].items())
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            state.update(status='running',gpu_started_at=timestamp());write(out/'state.json',state)
            code=one_window(0,out/'window',BASE,19820,[PY,'-m','eval.matched_learning_check',
                '--base',BASE,'--training',str(root),'--output',str(out/'eval')],True)
        if code:raise RuntimeError(f'learning check window failed: {code}')
        from analysis.matched_learning_check import analyze
        analyze(out)
        state.update(status='completed',analysis_completed=True,exit_code=code)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_at']=timestamp();write(out/'state.json',state)


if __name__=='__main__':main()
