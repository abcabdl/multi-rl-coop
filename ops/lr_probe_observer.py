"""Local five-minute monitoring and verified bounded mirroring for the fixed LR probe."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

V2=Path(__file__).resolve().parents[1]
NAME='guarded_lr_probe2_20261004'
PRE=V2/'results/lr_probe2_preflight_20261004'
REMOTE='/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2'


def remote(script):
    p=subprocess.run(['ssh','gpu5','python3','-'],input=script,text=True,capture_output=True,check=True,timeout=55)
    return json.loads(p.stdout)


def mirror():
    receipt=remote(f'''from pathlib import Path
import json,tarfile,hashlib,subprocess
v=Path({REMOTE!r});r=v/'results'/{NAME!r}
files=[p for p in r.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.gz','.md') and 'adapters' not in p.parts and p.name!='mirror_sha256.json']
h={{str(p.relative_to(v)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(r/'mirror_sha256.json').write_text(json.dumps(h,indent=2)+'\\n')
with tarfile.open('/tmp/multirl_lr_probe2_evidence.tar.gz','w:gz') as t:
 for p in files+[r/'mirror_sha256.json']:t.add(p,arcname=str(p.relative_to(v)))
gpu=subprocess.check_output(['nvidia-smi','-i','0,1','--query-gpu=index,memory.used','--format=csv,noheader'],text=True)
print(json.dumps(dict(files=len(files),gpu=gpu)))
''')
    archive=PRE/'completed_evidence.tar.gz'
    subprocess.run(['scp','gpu5:/tmp/multirl_lr_probe2_evidence.tar.gz',str(archive)],check=True,timeout=55)
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            assert m.isfile() and m.name.startswith(f'results/{NAME}/')
            assert (V2/m.name).resolve().is_relative_to(V2)
        t.extractall(V2)
    root=V2/'results'/NAME
    hashes=json.loads((root/'mirror_sha256.json').read_text())
    assert all(hashlib.sha256((V2/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    state=json.loads((root/'state.json').read_text())
    return dict(**receipt,verified_files=len(hashes),status=state['status'],ended_at=state.get('ended_at'))


def main():
    launch=json.loads((PRE/'launch.json').read_text())
    due=datetime.datetime.fromisoformat(launch['started_at']).timestamp()+300
    time.sleep(max(0,due-time.time()))
    while True:
        try:
            s=remote(f'''from pathlib import Path
import datetime,json,os
r=Path({REMOTE!r})/'results'/{NAME!r};s=json.loads((r/'state.json').read_text())
o=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status=s['status'],stage=s.get('current_stage'),arm=s.get('current_arm'),error=s.get('error'),training={{}},health={{}})
for arm in ('own_cost','team_cost'):
 p=r/f'{{arm}}_s1/run/iterations.jsonl'
 if p.exists():o['training'][arm]=[{{k:q.get(k) for k in ('iteration','kl','grad_norm','sampler_logprob_abs_mean')}} for q in map(json.loads,p.read_text().splitlines())]
 for p in (r/f'{{arm}}_s1/chunk_0002/eval').glob('run_*'):
  o['health'][p.name]=sum(sum(1 for _ in q.open()) for q in p.glob('*/episodes.jsonl'))
p=r/'eval/progress.json'
if p.exists():o['objective']=json.loads(p.read_text())
print(json.dumps(o))
''')
            with (PRE/'monitor.jsonl').open('a') as f:f.write(json.dumps(s)+'\n')
            print(json.dumps(s),flush=True)
            if s['status'] in ('completed','failed'):
                receipt=mirror();(PRE/'local_completion.json').write_text(json.dumps(receipt,indent=2)+'\n')
                print('Completion evidence mirrored: '+json.dumps(receipt),flush=True);return
        except Exception as exc:
            print(json.dumps(dict(observer_error=f'{type(exc).__name__}: {exc}')),flush=True)
        time.sleep(300)


if __name__=='__main__':main()
