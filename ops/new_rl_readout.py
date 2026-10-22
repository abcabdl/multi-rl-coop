"""Queue one fixed 480-decision readout after both ten-step windows and raw audits finish."""
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import BASE,PY,V2,one_window,write,timestamp


def main():
    out=V2/'results/new_rl_readout_20261003';out.mkdir(exist_ok=False)
    training=V2/'results/short_rl_validation_20261003'
    previous=V2/'results/serial_small_validation_20261003'
    m=json.loads((previous/'seen_manifest.json').read_text())
    m.update(purpose='fixed_new_rl_2_10_readout',protocol='P4_NEW_RL_READOUT_20261003',no_help_based_selection=True)
    write(out/'manifest.json',m)
    state={'status':'waiting_for_it10_followup','started_at':timestamp(),'tasks':480,'seed':1,'lr':3e-6,
           'fixed_checkpoints':[2,10],'manifest_sha256':hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest()}
    write(out/'state.json',state)
    while True:
        progress=json.loads((training/'followup_state.json').read_text())
        if progress['status']=='completed_it10_pending_analysis':break
        if progress['status'] in ('failed','stopped_for_health_diagnosis'):
            state.update(status='blocked_prerequisite',prerequisite=progress,ended_at=timestamp())
            write(out/'state.json',state);return
        time.sleep(20)
    specs=['base_new=BASE']+[f'{a}_c0_s1_it{it:04d}={training}/{a}_c0_s1/checkpoints/it{it:04d}'
                            for it in (2,10) for a in ('own','team')]
    state.update(status='running',endpoint_specs=specs,gpu_started_at=timestamp());write(out/'state.json',state)
    try:
        code=one_window(1,out/'gpu1',BASE,19500,[PY,'-m','eval.eval_adapters','--base',BASE,
            '--manifest',str(out/'manifest.json'),'--output',str(out/'gpu1/eval'),'--concurrency','1',*specs],True)
        state.update(status='completed' if code==0 else 'failed',exit_code=code)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['ended_at']=timestamp();write(out/'state.json',state)
    from analysis.new_rl_readout import analyze
    result=analyze(out,previous,training)
    if result['base_repeat']['engineering_flag']:
        raise RuntimeError('Base repeatability gate failed; diagnose before further interpretation')


if __name__=='__main__':main()
