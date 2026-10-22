"""Local five-minute observer: mirror completed/failed evidence, never launch GPU work."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

V2 = Path(__file__).resolve().parents[1]
NAME = 'guarded_cost_budget10_20261004'
PRE = V2/'results/cost_budget10_preflight_20261004'
REMOTE = '/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2'


def remote(script):
    p = subprocess.run(['ssh', 'gpu5', 'python3', '-'], input=script, text=True,
                       capture_output=True, check=True, timeout=55)
    return json.loads(p.stdout)


def mirror():
    value = remote(f'''from pathlib import Path
import json,tarfile,hashlib
v=Path({REMOTE!r});r=v/'results'/{NAME!r}
files=[p for p in r.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.gz','.md') and 'adapters' not in p.parts and p.name!='mirror_sha256.json']
h={{str(p.relative_to(v)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(r/'mirror_sha256.json').write_text(json.dumps(h,indent=2)+'\\n')
with tarfile.open('/tmp/multirl_cost10_evidence.tar.gz','w:gz') as t:
 for p in files+[r/'mirror_sha256.json']:t.add(p,arcname=str(p.relative_to(v)))
print(json.dumps(dict(files=len(files))))
''')
    archive = PRE/'completed_evidence.tar.gz'
    subprocess.run(['scp', 'gpu5:/tmp/multirl_cost10_evidence.tar.gz', str(archive)], check=True, timeout=55)
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            assert m.isfile() and m.name.startswith(f'results/{NAME}/')
            assert (V2/m.name).resolve().is_relative_to(V2)
        t.extractall(V2)
    root = V2/'results'/NAME
    hashes = json.loads((root/'mirror_sha256.json').read_text())
    assert all(hashlib.sha256((V2/n).read_bytes()).hexdigest() == h for n, h in hashes.items())
    s = json.loads((root/'state.json').read_text())
    continuation = V2/'results/continuation_state_20261004.json'
    state = json.loads(continuation.read_text())
    if state.get('active', {}).get('cost_budget10_pid') == s['pid']:
        state['active'] = {}
        state['pending'] = ['Read completed cost-budget report and choose the next bounded diagnostic; no GPU followup queued']
    state.setdefault('cost_budget10', {}).update(status=s['status'], analysis_completed=s.get('analysis_completed', False),
        local_mirror_complete=True, mirrored_files=len(hashes), ended_at=s.get('ended_at'))
    continuation.write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n')
    note = f"\n\n## 成本10轮自动完成记录\n\n远端结束时间：{s.get('ended_at')}；状态：{s['status']}。"
    note += f"本地已镜像并校验{len(hashes)}份证据。"
    if s['status'] == 'completed':
        note += f"结果见[成本10轮报告](../results/{NAME}/REPORT.md)。没有自动追加训练或种子。\n"
    else:
        note += f"错误：`{s.get('error')}`。保留现场，无自动重试。\n"
    with (V2/'reports/CURRENT_STATUS.md').open('a') as f: f.write(note)
    return dict(**value, verified_files=len(hashes), remote_status=s['status'])


def main():
    progress = PRE/'monitor.jsonl'
    if progress.exists() and progress.read_text().strip():
        at = json.loads(progress.read_text().splitlines()[-1])['at']
    else:
        at = json.loads((PRE/'launch.json').read_text())['started_at']
    due = datetime.datetime.fromisoformat(at).timestamp()+300
    time.sleep(max(0, due-time.time()))
    while True:
        try:
            s = remote(f'''from pathlib import Path
import json,datetime
r=Path({REMOTE!r})/'results'/{NAME!r};s=json.loads((r/'state.json').read_text())
o={{'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':s['status'],'arm':s.get('current_arm'),'stage':s.get('current_stage'),'error':s.get('error'),'training':{{}},'eval':{{}}}}
for arm in ('own_cost','team_cost'):
 p=r/f'{{arm}}_s1/run/iterations.jsonl'
 if p.exists():o['training'][arm]=[{{k:q.get(k) for k in ('iteration','kl','sampler_logprob_abs_mean')}} for q in map(json.loads,p.read_text().splitlines())]
 for p in (r/f'{{arm}}_s1/chunk_0010/eval').glob('run_*'):
  o['eval'][p.name]=sum(sum(1 for _ in q.open()) for q in p.glob('*/episodes.jsonl'))
print(json.dumps(o))
''')
            with progress.open('a') as f: f.write(json.dumps(s)+'\n')
            print(json.dumps(s), flush=True)
            if s['status'] in ('completed', 'failed'):
                receipt = mirror()
                (PRE/'local_completion.json').write_text(json.dumps(receipt, indent=2)+'\n')
                print('Completion evidence mirrored: '+json.dumps(receipt), flush=True)
                return
        except Exception as exc:
            print(json.dumps(dict(observer_error=f'{type(exc).__name__}: {exc}')), flush=True)
        time.sleep(300)


if __name__ == '__main__': main()
