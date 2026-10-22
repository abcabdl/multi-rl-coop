"""Mirror final seed2 evidence into the shared workspace after the remote CPU report."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

from ops import monitor_small_validations as monitor

NAME='guarded_seed2_replication_20261004'
REMOTE='/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2'


def main():
    v2=Path(__file__).resolve().parents[1];root=v2/'results'/NAME
    out=root/'local_completion_mirror';out.mkdir(exist_ok=False)
    state=dict(status='waiting',started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),no_gpu_calls=True)
    def save():
        p=out/'state.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(state,indent=2));q.replace(p)
    save()
    script="from pathlib import Path\nimport json\nr=Path("+repr(REMOTE+'/results/'+NAME)+")\nprint(json.dumps([json.loads((r/'state.json').read_text())['status'],json.loads((r/'completion_controller/state.json').read_text())['status']]))\n"
    deadline=time.monotonic()+7*3600
    try:
        while time.monotonic()<deadline:
            response=subprocess.run(['ssh','gpu5','python3','-'],input=script,text=True,capture_output=True,timeout=50)
            if response.returncode==0:
                pipeline,completion=json.loads(response.stdout)
                if completion=='completed' or 'failed' in (pipeline,completion):break
            time.sleep(30)
        else:raise TimeoutError('remote pipeline has not finished; remote jobs remain untouched')
        state.update(status='mirroring',pipeline_status=pipeline,completion_status=completion);save()
        monitor.NAMES=[NAME,'seed2_replication_preflight_20261004']
        monitor.main()
        verification=root/'learning/eval/verification.json'
        if verification.exists():
            files=['gpu5:'+REMOTE+'/results/'+NAME+'/learning/eval/'+n+'.jsonl.gz' for n in ('base','own','team')]
            subprocess.run(['scp',*files,str(verification.parent)],check=True,timeout=180)
            for name,data in json.loads(verification.read_text())['endpoints'].items():
                p=verification.parent/(name+'.jsonl.gz')
                assert hashlib.sha256(p.read_bytes()).hexdigest()==data['archive_sha256']
        state.update(status='completed',ended_at=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');save();raise


if __name__=='__main__':main()
