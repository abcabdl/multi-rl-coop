"""Run only the fixed10 extension and registered readouts after the fixed64 window ends."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from ops.phase4_recovery import PY, V2, restored, timestamp, write


def main():
    root=V2/'results/guarded_sampling_validation_20261004'
    out=root/'queued_followup_pipeline'
    out.mkdir(exist_ok=False)
    source=['ops/guarded_followup.py','ops/queued_guarded_followup.py',
            'reports/P4_GUARDED_EXTEND10_20261004.md',
            'analysis/full_sampling_readout.py','analysis/matched_learning_check.py',
            'eval/matched_learning_check.py']
    state=dict(status='waiting_for_fixed64',started_at=timestamp(),pid=os.getpid(),
               fixed_target=10,stages=[],no_automatic_extension_beyond10=True,
               source_sha256={n:hashlib.sha256((V2/n).read_bytes()).hexdigest() for n in source})
    write(out/'registration.json',state);write(out/'state.json',state)
    try:
        deadline=time.monotonic()+7200
        while True:
            prior=V2/'results/defector_small_transfer_20261004'
            s=json.loads((prior/'state.json').read_text())
            if s['status']=='failed':raise RuntimeError('fixed64 infrastructure/audit failure; review before extension')
            if s['status']=='completed' and s.get('analysis_completed'):
                for gpu in (0,1):restored(prior/f'gpu{gpu}/handoff',gpu)
                break
            if time.monotonic()>deadline:raise TimeoutError('fixed64 did not complete within two hours')
            time.sleep(20)
        for stage in ('extend10','readout','learning'):
            assert all(hashlib.sha256((V2/n).read_bytes()).hexdigest()==h for n,h in state['source_sha256'].items())
            state.update(status='running',current_stage=stage,updated_at=timestamp());write(out/'state.json',state)
            with (out/f'{stage}.log').open('x') as log:
                subprocess.run([PY,'-u','-m','ops.guarded_followup','--stage',stage],cwd=V2,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',SPLITORDER_DISPLAY='v3'),
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            path={'extend10':root/'extension10_controller',
                  'readout':V2/'results/guarded_sampling_readout_20261004',
                  'learning':V2/'results/guarded_sampling_learning_20261004'}[stage]
            result=json.loads((path/'state.json').read_text())
            assert result['analysis_completed']
            state['stages'].append(dict(stage=stage,status=result['status'],completed_at=timestamp()))
            write(out/'state.json',state)
            if stage=='extend10' and result['status']!='completed_health_pass':
                raise RuntimeError('ten-round health gate failed; no scientific readouts launched')
            if stage=='readout':
                with (path/'REPORT.md').open('a') as f:
                    f.write('\n本次推理采用保守后端。历史Base比较来自原后端，是跨后端兼容性检查，不是同配置重复误差；同批Base用于主要效应比较。\n')
                if result['base_repeat_flag']:
                    raise RuntimeError('cross-backend Base compatibility flagged; matched learning deferred for diagnosis')
        state.update(status='completed',analysis_completed=True)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['updated_at']=timestamp();write(out/'state.json',state)


if __name__=='__main__':main()
