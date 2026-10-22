"""Mirror completed small-validation evidence from GPU5, without launching any jobs."""
import json
from pathlib import Path
import subprocess

NAMES = ['new_rl_readout_20261003', 'partner_assisted_granite_20261003',
         'serial_episode_check_20261003', 'zero_adapter_check_20261003',
         'short_rl_replay_20261003_snapshot1', 'short_rl_replay_20261003_it0010',
         'full_sampling_validation_20261003', 'full_sampling_revision_controller_20261003',
         'occupier_recovery_20261003', 'phi4_awq_preparation_20261003', 'partner_phi4_awq_20261003',
         'full_sampling_readout_20261003', 'full_sampling_learning_check_20261004',
         'sampler_parity_probe_20261004', 'guarded_restart_controller_20261004',
         'guarded_sampling_validation_20261004', 'development_partner_deployment_20261004',
         'defector_small_transfer_20261004', 'guarded_sampling_readout_20261004',
         'guarded_sampling_learning_20261004', 'guarded_small_transfer_20261004',
         'guarded_small_transfer_preflight_20261004', 'guarded_learning_decomposition_20261004',
         'guarded_seed2_replication_20261004', 'seed2_replication_preflight_20261004']


def main():
    script = '''from pathlib import Path
import hashlib,json
r=Path('/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2/results')
names=NAMES_PLACEHOLDER
keep={'state.json','manifest.json','run_status.json','lora_attestation.json','gpu_after.json',
      'stage_result.json','qualification.json','readout_summary.json','episode_summary.json',
      'verification.json','zero_summary.json','zero_weight_check.json','queued_registration.json','REPORT.md',
      'initial_protocol.json','training_contract.json','iterations.jsonl','health_gate.json',
      'sampling_verification.json','SAMPLING_REPORT.md','registration.json','deployment.json',
      'smoke_results.json','manual_restoration_verified.json','original_failed_state.json',
      'oracle_preflight.json','download_receipt.json','backend_verification.json','diagnosis.json',
      'extension_0010.json','preserved_it0002_sha256.json','stop_registration.json',
      'learning_summary.json','cases.json','preflight.json'}
out={};progress={}
for name in names:
 root=r/name
 for p in root.rglob('*'):
  if not p.is_file():continue
  take=p.name in keep or p.name.startswith(('summary_', 'independent_seed_it'))
  if p.name=='episodes.jsonl':progress[str(p.parent.relative_to(r))]=sum(1 for _ in p.open())
  if p.name in ('episodes.jsonl','trace.jsonl'):
   if name.startswith('partner_'):
    take=(root/'qualification/qualification.json').exists()
   else:
    status=p.parent.parent/'run_status.json'
    take=status.exists() and json.loads(status.read_text())['not_completed']==0
  if take:
   data=p.read_bytes();out[str(p.relative_to(r))]={'text':data.decode(),'sha256':hashlib.sha256(data).hexdigest()}
print('MULTIRL_JSON='+json.dumps({'files':out,'progress':progress}))
'''.replace('NAMES_PLACEHOLDER', repr(NAMES))
    response = subprocess.run(['ssh', 'gpu5', 'python3', '-'], input=script, text=True,
                              capture_output=True, check=True, timeout=90)
    value = json.loads(response.stdout.split('MULTIRL_JSON=', 1)[1])
    import hashlib
    root = Path(__file__).resolve().parents[1]/'results'
    for name, data in value['files'].items():
        raw = data['text'].encode()
        assert hashlib.sha256(raw).hexdigest() == data['sha256']
        p = root/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    for name in NAMES:
        p = root/name/'state.json'
        if p.exists():
            print(name, json.loads(p.read_text())['status'])
    print('completed evidence files mirrored:', len(value['files']))
    print('episode/decision counts:', json.dumps(value['progress']))


if __name__ == '__main__':
    main()
