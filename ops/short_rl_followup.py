"""Audit the two-step stage, qualify one downloaded candidate, then extend healthy arms to 10."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import PY, V2, write, timestamp


def main():
    root = V2/'results/short_rl_validation_20261003'
    status_path = root/'followup_state.json'
    if status_path.exists():
        raise RuntimeError('followup already registered')
    status = {'status': 'waiting_for_two_step_stage', 'started_at': timestamp(),
              'planned_extension': 10, 'automatic_beyond_10': False}
    write(status_path, status)
    def phase(name, **extra):
        status.update(status=name, updated_at=timestamp(), **extra)
        write(status_path, status)
    def run(command, logname):
        with (root/logname).open('x') as log:
            subprocess.run(command, cwd=V2, stdout=log, stderr=subprocess.STDOUT, check=True)
    try:
        while True:
            state = json.loads((root/'state.json').read_text())
            if state['status'] != 'running':
                break
            time.sleep(15)
        if not state['status'].startswith('completed_health_'):
            raise RuntimeError('short stage failed before completion')
        phase('raw_trajectory_audit_it2')
        run([PY, '-m', 'analysis.short_rl_validation', str(root)], 'analysis_it2.log')
        receipt = V2/'results/partner_olmo2_prep_20261003/download_receipt.json'
        phase('qualification_and_old_checkpoint_curve')
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run, [PY, '-u', 'ops/old_rl_curve_fill.py'], 'old_curve_fill.log')]
            if receipt.exists():
                jobs.append(pool.submit(run, [PY, '-u', 'ops/qualify_pinned_partner.py', '--receipt', str(receipt),
                     '--rl-prerequisite', str(root/'state.json'), '--output',
                     str(V2/'results/partner_olmo2_qualification_20261003')], 'olmo2_qualification.log'))
            for job in jobs:
                job.result()
        if state['status'] != 'completed_health_pass':
            phase('stopped_for_health_diagnosis')
            return
        phase('extending_both_arms_to_10')
        run([PY, '-u', 'ops/short_rl_validation.py', '--output', str(root), '--target', '10'], 'extension_it10.log')
        phase('raw_trajectory_audit_it10')
        run([PY, '-m', 'analysis.short_rl_validation', str(root)], 'analysis_it10.log')
        phase('completed_it10_pending_analysis')
    except Exception as exc:
        phase('failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    main()
