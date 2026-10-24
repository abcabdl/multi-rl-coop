from pathlib import Path
import datetime,hashlib,json,os,re,subprocess,time
from urllib.parse import unquote,urlsplit

ROOT=Path('/workspace/fudan/zhangrunzhe')
CODE=ROOT/'multi-rl-coop'
WT=ROOT/'multi-rl-coop-h100-results'
DATA=Path('/data/fd/H100_2_zhangrunzhe/h100_results')
RUN=Path(os.environ.get('P8_RUN',str(DATA/'p8_20261023'))).resolve()
HELPER=ROOT/'p8_20261023'
PY='/data/fd/H100_2_zhangrunzhe/.venv/bin/python'
GIT=['git','-c','credential.helper=','-c','credential.helper=store --file=/workspace/fudan/zhangrunzhe/.git-credentials']

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def check(args,**kwargs):return subprocess.run(args,check=True,**kwargs)
def output(args,**kwargs):return subprocess.check_output(args,text=True,**kwargs).strip()

def network(operation,args,**kwargs):
 for attempt in range(4):
  try:return operation(args,**kwargs)
  except subprocess.CalledProcessError:
   if attempt==3:raise
   print(now()+f' Git network operation failed; retry {attempt+1}/3',flush=True)
   time.sleep(5*2**attempt)

def seal(folder):
 folder=Path(folder)
 known=[v.encode() for v in re.findall(r'hf_[A-Za-z0-9]+',(ROOT/'.secrets/huggingface_key').read_text())]
 for line in (ROOT/'.git-credentials').read_text().splitlines():
  password=urlsplit(line).password
  if password and len(password)>8:known.append(unquote(password).encode())
 for key,value in os.environ.items():
  if re.search(r'(TOKEN|SECRET|API_KEY|PASSWORD)',key) and len(value)>12:known.append(value.encode())
 patterns={
  'hf_token':rb'hf_[A-Za-z0-9]{16,}',
  'github_token':rb'(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})',
  'private_key':rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
  'credential_url':rb'https?://[^\s/@:]+:[^\s/@]+@'}
 findings=[];scanned=[]
 for path in sorted(folder.rglob('*')):
  if not path.is_file():continue
  raw=path.read_bytes();name=str(path.relative_to(folder));scanned.append(name)
  if any(value in raw for value in known):findings.append({'file':name,'type':'known_secret'})
  for key,pattern in patterns.items():
   if re.search(pattern,raw):findings.append({'file':name,'type':key})
 dump(folder/'SECRET_SCAN.json',dict(passed=not findings,files=scanned,findings=findings,known_secret_values_printed=False))
 if findings:raise RuntimeError('Secret scan failed; no publication')
 paths=[p for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='SHA256SUMS']
 (folder/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(folder))+'\n' for p in paths))
 check(['sha256sum','-c','SHA256SUMS'],cwd=folder,stdout=subprocess.DEVNULL)

def sync_results():
 if output(['git','status','--porcelain'],cwd=WT):raise RuntimeError('Results worktree has pending changes')
 network(check,GIT+['fetch','origin','h100-results'],cwd=WT)
 check(['git','merge','--ff-only','origin/h100-results'],cwd=WT)

def publish(folder,message):
 folder=Path(folder);rel=str(folder.relative_to(WT))
 status=output(['git','status','--porcelain'],cwd=WT)
 if any(rel not in line for line in status.splitlines() if line):raise RuntimeError('Unrelated results worktree changes')
 check(['git','add','-f','--',rel],cwd=WT)
 check(['git','-c','user.name=Zhang Runzhe','-c','user.email=abcabdl@users.noreply.github.com','commit','-m',message],cwd=WT)
 network(check,GIT+['push','origin','h100-results'],cwd=WT)
 commit=output(['git','rev-parse','HEAD'],cwd=WT)
 remote=network(output,GIT+['ls-remote','origin','refs/heads/h100-results'],cwd=WT).split()[0]
 if remote!=commit:raise RuntimeError('Remote head differs from published commit')
 return dict(commit=commit,report=rel,verified_utc=now())
