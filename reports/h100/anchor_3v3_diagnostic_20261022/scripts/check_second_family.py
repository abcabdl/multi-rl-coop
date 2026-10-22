"""Access checks only: no model weights, no GPU jobs, no credential persistence."""
from pathlib import Path
import json,datetime,requests,hashlib,importlib.metadata
from huggingface_hub import get_token
root=Path('/data/fd/zhangrunzhe/h100_results/anchor_diagnostic_s11_s12_20261022')
token=get_token()
s=requests.Session()
if token:s.headers['Authorization']='Bearer '+token
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hf_credential_available':bool(token),'checks':{},'weights_downloaded':False,'p1_started':False}
for repo in ['meta-llama/Llama-3.1-8B-Instruct','google/gemma-2-9b-it']:
 row={}
 try:
  r=s.get(f'https://huggingface.co/api/models/{repo}',timeout=30)
  row['metadata_http_status']=r.status_code
  data=r.json() if r.status_code==200 else {}
  row['revision']=data.get('sha'); row['gated']=data.get('gated')
  rev=row['revision'] or 'main'
  files=['config.json']
  weights=[x['rfilename'] for x in data.get('siblings',[]) if x['rfilename'].endswith('.safetensors')]
  if weights:files.append(sorted(weights)[0])
  row['files']={}
  for file in files:
   response=s.head(f'https://huggingface.co/{repo}/resolve/{rev}/{file}',allow_redirects=True,timeout=30)
   row['files'][file]={'http_status':response.status_code,'error_code':response.headers.get('X-Error-Code')}
  row['download_accessible']=bool(weights) and all(x['http_status']==200 for x in row['files'].values())
 except Exception as e:row['exception_type']=type(e).__name__
 out['checks'][repo]=row
p=Path('/data/fd/zhangrunzhe/.venv-vllm/lib/python3.11/site-packages/vllm/model_executor/models/gemma2.py')
text=p.read_text()
out['gemma_vllm_static']={'vllm':importlib.metadata.version('vllm'),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'supports_lora_declared':'SupportsLoRA' in text,'runtime_validated':False}
with (root/'second_family_access.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out,indent=2))
