from common import *
import importlib.util

if (RUN/'jobs.json').exists():raise RuntimeError('P8 already prepared')
os.environ.update(HOST_PROFILE='h100',H200_ROOT=str(DATA),H200_GPUS='0,1,2,3')
spec=importlib.util.spec_from_file_location('p23',CODE/'ops/h200/plan_jobs_p23.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
jobs=module.p3()+module.p2()
adapters={10:DATA/'qwen8b/runs/team_c0_s10/checkpoints/it0020',
 11:DATA/'qwen8b/runs/bounded_team_c0_s11_20261022/checkpoints/it0020',
 12:DATA/'qwen8b/runs/bounded_team_c0_s12_20261022/checkpoints/it0020'}
for p in adapters.values():
 if not (p/'adapter_model.safetensors').is_file():raise RuntimeError('Missing existing H100 adapter')
for j in jobs:
 for seed,actual in adapters.items():j['cmd']=j['cmd'].replace(str(DATA/f'qwen8b/runs/team_c0_s{seed}/checkpoints/it0020'),str(actual))
 if j['name']=='p23_precheck':
  paths=[p/'adapter_model.safetensors' for p in adapters.values()]+[DATA/'qwen32b/audit/sigma.json']
  j['cmd']=' && '.join('test -f '+str(p) for p in paths)
 if j['name']=='p2_smoke':
  j['after'].append('p3_readout')
  j['cmd']+=' && '+PY+' '+str(HELPER/'check_32b_smoke.py')
for j in jobs:check(['bash','-n'],input=j['cmd'],text=True)
names={j['name'] for j in jobs}
assert len(jobs)==21 and len(names)==21
assert all(set(j['after'])<=names for j in jobs)
for relative in ['fullft/team_c0_s10_lr5e-6','fullft/ladder.json','fullft/gate_dev','fullft/dev','fullft/confirm',
 'qwen32b/runs','qwen32b/dev','qwen32b/confirm_A','qwen32b/confirm_B']:
 if (DATA/relative).exists():raise RuntimeError('Refuse existing P8 output: '+relative)
dump(RUN/'jobs.json',jobs)
dump(RUN/'execution_adaptations.json',dict(gpus=[0,1,2,3],
 gpu_reason='Latest user assignment; stopclock queues finished, 4-7 occupied by perssyco',
 adapter_paths={str(k):str(v) for k,v in adapters.items()},
 adapter_sha256={str(k):{p.name:sha(p) for p in v.iterdir() if p.name in ['adapter_model.safetensors','adapter_config.json']} for k,v in adapters.items()},
 p2_smoke_explicit_gate='All P8 smoke thresholds plus actual two-device parameter placement',
 p2_after='p3_readout',training_contracts_changed=False,extra_research_runs=0,
 permutation='Descriptive exact rank-sum over all 20 assignments of three full vs three LoRA seeds. Both predeclared one-sided tails reported for each main metric; no direction selected after results.'))
(RUN/'local_adaptations.patch').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=CODE))
print('Prepared 21 syntax-checked jobs; GPU pool 0,1,2,3; no training started')
