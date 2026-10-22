"""Local five-minute observer and verified mirror for a single bounded evaluation."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

REMOTE = '/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2'
V2 = Path(__file__).resolve().parents[1]


def remote(script):
    result = subprocess.run(['ssh', 'gpu5', 'python3', '-'], input=script, text=True,
                            capture_output=True, check=True, timeout=55)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name'); parser.add_argument('--receipts', type=Path, required=True)
    args = parser.parse_args(); name = args.name
    assert name.isidentifier()
    pre = args.receipts; pre.mkdir(parents=True, exist_ok=True)
    launch = json.loads((pre/'launch.json').read_text())
    due = datetime.datetime.fromisoformat(launch['started_at']).timestamp()+300
    time.sleep(max(0, due-time.time()))
    while True:
        try:
            snapshot = remote(f'''from pathlib import Path
import json,datetime
r=Path({REMOTE!r})/'results'/{name!r}
s=json.loads((r/'state.json').read_text());p=r/'eval/progress.json'
print(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status=s['status'],error=s.get('error'),progress=json.loads(p.read_text()) if p.exists() else None)))
''')
            with (pre/'monitor.jsonl').open('a') as f: f.write(json.dumps(snapshot)+'\n')
            print(json.dumps(snapshot), flush=True)
            if snapshot['status'] in ('completed', 'failed'):
                remote(f'''from pathlib import Path
import json,tarfile,hashlib
v=Path({REMOTE!r});r=v/'results'/{name!r}
files=[p for p in r.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.gz','.md') and p.name!='mirror_sha256.json']
h={{str(p.relative_to(v)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(r/'mirror_sha256.json').write_text(json.dumps(h,indent=2)+'\\n')
with tarfile.open('/tmp/{name}_evidence.tar.gz','w:gz') as t:
 for p in files+[r/'mirror_sha256.json']:t.add(p,arcname=str(p.relative_to(v)))
print(json.dumps(dict(files=len(files))))
''')
                archive = pre/'completed_evidence.tar.gz'
                subprocess.run(['scp', f'gpu5:/tmp/{name}_evidence.tar.gz', str(archive)], check=True, timeout=55)
                with tarfile.open(archive) as t:
                    for m in t.getmembers():
                        assert m.isfile() and m.name.startswith(f'results/{name}/')
                        assert (V2/m.name).resolve().is_relative_to(V2)
                    t.extractall(V2)
                hashes = json.loads((V2/'results'/name/'mirror_sha256.json').read_text())
                assert all(hashlib.sha256((V2/n).read_bytes()).hexdigest() == h for n,h in hashes.items())
                receipt = dict(status=snapshot['status'], mirrored_sha256_verified=len(hashes))
                (pre/'local_completion.json').write_text(json.dumps(receipt, indent=2)+'\n')
                print('Mirrored: '+json.dumps(receipt), flush=True)
                return
        except Exception as exc:
            print(json.dumps(dict(observer_error=f'{type(exc).__name__}: {exc}')), flush=True)
        time.sleep(300)


if __name__ == '__main__': main()
