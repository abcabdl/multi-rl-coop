"""Mirror light evidence from the short RL campaign; never launches model jobs."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

REMOTE = '/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2/results/short_rl_validation_20261003'


def mirror(local):
    script = f'''from pathlib import Path
from collections import Counter
import json
r=Path({REMOTE!r})
names={{'state.json','initial_protocol.json','health_manifest.json','training_contract.json',
       'iterations.jsonl','gpu_after.json','stage_result.json','health_gate.json','run_status.json',
       'manifest.json','lora_attestation.json','verification.json','REPORT.md','followup_state.json'}}
out={{str(p.relative_to(r)):p.read_text() for p in r.rglob('*') if p.is_file() and
     (p.name in names or p.name.startswith('summary_') or p.name.startswith('config_train_') or
      p.name.startswith('extension_'))}}
progress=Counter()
for p in r.glob('*/chunk_*/eval/run_*/*/episodes.jsonl'):
    progress[str(p.parent.parent.relative_to(r))] += sum(1 for _ in p.open())
out['_progress.json']=json.dumps(dict(progress))
print('MULTIRL_JSON='+json.dumps(out))
'''
    response = subprocess.run(['ssh', 'gpu5', 'python3', '-'], input=script, text=True,
                              capture_output=True, check=True, timeout=90)
    local.mkdir(parents=True, exist_ok=True)
    for name, content in json.loads(response.stdout.split('MULTIRL_JSON=', 1)[1]).items():
        p = local/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    state = json.loads((local/'state.json').read_text())
    lines = ['# 新种子RL短段进度', '',
        '同步时间：'+datetime.datetime.now(datetime.timezone.utc).isoformat(), '',
        f"状态：{state['status']}；当前目标{state['target']}轮；当前臂{state.get('current_arm')}。", '',
        '| 臂 | 完成迭代 | 最近自身奖励 | 最近团队奖励 | 最近KL | 最近训练解析率 |',
        '|---|---:|---:|---:|---:|---:|']
    followup = local/'followup_state.json'
    if followup.exists():
        lines.insert(5, '后续调度：'+json.loads(followup.read_text())['status']+'。\n')
    for arm in state['arms']:
        p = local/f'{arm}_s1/run/iterations.jsonl'
        rows = [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
        if rows:
            d = rows[-1]
            lines.append(f"| {arm} | {d['iteration']} | {d['own_mean']:.3f} | {d['team_mean']:.3f} | {d['kl']:.5g} | {d['format_rate']:.1%} |")
        else:
            lines.append(f'| {arm} | 0 | — | — | — | — |')
    lines += ['', '训练奖励来自当前随机采样任务，不能单凭这张表判断稳定效应。健康通过及后续预算以阶段记录为准；此处不是正式实验或假设结论。']
    progress = json.loads((local/'_progress.json').read_text())
    if progress:
        lines += ['', '健康任务进度：'] + [f'- {name}: {count}/66' for name, count in sorted(progress.items())]
    (local/'LIVE_REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('results/short_rl_validation_20261003'))
    mirror(p.parse_args().output)
