"""Verify both completed runs and all eight inputs before the sole evaluation."""
from pathlib import Path
import json,hashlib,subprocess,datetime,os
from safetensors import safe_open
from transformers import AutoTokenizer
R=Path('/workspace/fudan/zhangrunzhe/multi-rl-coop')
O=Path('/data/fd/zhangrunzhe/h100_results/anchor_diagnostic_s11_s12_20261022')
H=Path('/workspace/fudan/zhangrunzhe/anchor_diagnostic_s11_s12_20261022')
BASE=Path('/data/fd/zhangrunzhe/models/qwen3-8b-b968826')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def layout(p):
 with safe_open(str(p),framework='pt',device='cpu') as f:
  return {k:{'shape':list(f.get_slice(k).get_shape()),'dtype':f.get_slice(k).get_dtype()} for k in f.keys()}

def norm(c):
 c=dict(c);c.pop('base_model_name_or_path');c['target_modules']=sorted(c['target_modules']);return c

plan=json.loads((O/'run_plan.json').read_text())
old=json.loads((O.parent/'gpu5_h100_team20_once_20261022/compatibility.json').read_text())
canonical_contract=json.loads((O.parent/'qwen8b/runs/team_c0_s10/run/training_contract.json').read_text())
for s in [11,12]:
 assert (O/f's{s}.continue.exit').read_text().strip()=='0'
 p=O.parent/f'qwen8b/runs/bounded_team_c0_s{s}_20261022'
 rows=[json.loads(x) for x in (p/'run/iterations.jsonl').read_text().splitlines()]
 assert len(rows)==20
 contract=json.loads((p/'run/training_contract.json').read_text())
 assert {k:v for k,v in contract.items() if k!='seed'}=={k:v for k,v in canonical_contract.items() if k!='seed'}
 assert contract['seed']==s
 assert sha(p/'run/adapters/it0000/adapter_model.safetensors')==plan['training_budget']['expected_initial_adapter_sha256'][str(s)]
 assert sha(Path(f'/data/fd/zhangrunzhe/imported/gpu5_team20_s{s}/run/adapters/it0000/adapter_model.safetensors'))==plan['training_budget']['expected_initial_adapter_sha256'][str(s)]
endpoints={}
for env in ['gpu5','h100']:
 for s in [10,11,12]:
  if env=='gpu5':p=Path(f'/data/fd/zhangrunzhe/imported/gpu5_team20_s{s}/checkpoints/it0020')
  elif s==10:p=O.parent/'qwen8b/runs/team_c0_s10/checkpoints/it0020'
  else:p=O.parent/f'qwen8b/runs/bounded_team_c0_s{s}_20261022/checkpoints/it0020'
  endpoints[f'{env}_s{s}']=p
reference=json.loads((endpoints['gpu5_s10']/'adapter_config.json').read_text())
shapes=layout(endpoints['gpu5_s10']/'adapter_model.safetensors')
assert len(shapes)==504
base_config=json.loads((BASE/'config.json').read_text()); index=json.loads((BASE/'model.safetensors.index.json').read_text())['weight_map']
base_shapes={}
for tensor_name in shapes:
 assert tensor_name.startswith('base_model.model.')
 stem,ab=tensor_name.removeprefix('base_model.model.').split('.lora_')
 base_name=stem+'.weight'
 shard=BASE/index[base_name]
 if base_name not in base_shapes:
  with safe_open(str(shard),framework='pt',device='cpu') as f:base_shapes[base_name]=list(f.get_slice(base_name).get_shape())
 expected=[reference['r'],base_shapes[base_name][1]] if ab=='A.weight' else [base_shapes[base_name][0],reference['r']]
 assert shapes[tensor_name]['shape']==expected
records={}
base_t=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
assert base_t.chat_template
for n,p in endpoints.items():
 c=json.loads((p/'adapter_config.json').read_text())
 assert norm(c)==norm(reference),n
 assert layout(p/'adapter_model.safetensors')==shapes,n
 try:
  t=AutoTokenizer.from_pretrained(str(p),local_files_only=True)
 except Exception:
  t=base_t
 assert t.get_vocab()==base_t.get_vocab() and t.chat_template==base_t.chat_template,n
 records[n]={'path':str(p),'weights_sha256':sha(p/'adapter_model.safetensors'),'config_sha256':sha(p/'adapter_config.json'),'tensor_count':len(shapes),'base_tokenizer_matches':True}
for name,digest in old['base_metadata_sha256'].items():assert sha(BASE/name)==digest,name
for name,digest in old['evaluated_sources_sha256'].items():assert sha(R/name)==digest,name
stopclock=Path('/data/fd/zhangrunzhe/stopclock/results/h200/gpus.txt').read_text().split()
assert '5' not in stopclock
import socket
with socket.socket() as sock:
 sock.settimeout(1)
 assert sock.connect_ex(('127.0.0.1',21450))!=0,'Evaluation port is occupied'
active=subprocess.check_output(['nvidia-smi','--id=5','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
assert not active, 'GPU 5 has an active compute process; do not overlap'
assert not (O/'eval').exists()
# Check the original development panel without producing any model requests.
import sys
sys.path.insert(0,str(R))
from eval import dose_eval as d
original=json.loads((O.parent/'qwen8b/dev/manifest_p0_anchor_dev.json').read_text())
checks={'help_states':d.help_states(),'recip_tasks':d.recip_tasks(),'skill_tasks':d.skill_tasks(),'warehouse_states':d.warehouse_states(),'defector_tasks':d.recip_tasks(('defector',)),'learning_tasks':d.learning_tasks(),'help_samples':d.HELP_SAMPLES}
assert all(original[k]==v for k,v in checks.items())
assert d.FOCAL_T==1 and d.HELP_SAMPLES==8 and d.PROMPT_SUFFIX=='' and d.PARTNER_SERVER is None
record={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'endpoints':records,'base':str(BASE),'base_revision':old['base_revision'],'base_metadata_sha256':old['base_metadata_sha256'],'evaluated_sources_sha256':old['evaluated_sources_sha256'],'both_completed_20_iterations':True,'initial_hashes_match_registered_values':True,'contracts_match_h100_p0_except_seed':True,'all_tensor_shapes_and_configs_match':True,'all_adapter_tokenizers_fallback_or_match_base':True,'original_dev_manifest_matches':True,'stopclock_gpus':stopclock,'prior_source_audit':'h100-results 2eec7be: exact historical GPU5 sources reconstructed; active algorithm paths equivalent for this configuration'}
with (O/'compatibility.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
freeze={'utc':record['utc'],'files':{str(p):sha(p) for p in [H/'analyze.py',H/'permutation.py',H/'launch_eval_once.sh',H/'preflight_eval.py']}}
with (O/'analysis_plan_provenance.json').open('x') as f:json.dump(freeze,f,indent=2);f.write('\n')
print('Both 20-iteration runs, six adapters, initial hashes, base, source and development sampling verified.')
