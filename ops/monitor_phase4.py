"""Local receipt mirror and Phase 4 progress report; never launches GPU jobs or reads final tests."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time

ARMS = {'own_c0': 4.13, 'team_c0': 6.54, 'own_cost': 2.01, 'team_cost': 2.41}
REMOTE = '/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922/v2/results/phase4_recovery_20261003'


def summarize(root):
    root = Path(root)
    state = json.loads((root / 'state.json').read_text())
    result = {'campaign_state': state, 'arms': {}, 'partners': {}, 'g4_passed': False}
    lines = ['# Phase 4 recovery live report', '',
             f"Updated UTC: {datetime.datetime.now(datetime.timezone.utc).isoformat()}", '',
             f"Status: **{state['status']}**; stage: `{state['current_stage']}`.", '',
             'This is a development health report; no final test or primary help-policy outcomes are used.', '',
             '| Baseline / old pilot | Solo | AutoFulfill | Full | Format | Completed / planned |',
             '|---|---:|---:|---:|---:|---:|']
    for path in sorted(root.glob('health_gpu*/eval/summary_*.json')) + sorted((root/'supplemental_health').glob('summary_*.json')):
        d=json.loads(path.read_text())
        skill=[d.get(k,{}).get('own_completed',{}).get('value') for k in ['A_L2','S_L2','Full_L2']]
        coverage=d['coverage']
        lines.append('| '+path.stem.removeprefix('summary_')+' | '+' | '.join(map(str,skill))+
                     f" | {d['action_format']['value']} | {coverage['completed']} / {coverage['planned']} |")
    lines += ['', 'Partial runs cannot be used as complete endpoint estimates.', '',
             '| Arm | Iterations | Max KL | Latest action format | Reward threshold iteration |',
             '|---|---:|---:|---:|---:|']
    for arm, sigma in ARMS.items():
        folder = root / 'pilot_r2' / (arm+'_s0')
        path = folder / 'run/iterations.jsonl'
        if not path.exists():
            lines.append(f'| {arm} | 0 | — | — | — |')
            continue
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        sequential = [r['iteration'] for r in rows] == list(range(1, len(rows)+1))
        key = 'team_mean' if arm.startswith('team') else 'own_mean'
        windows = [(rows[i]['iteration'], sum(r[key] for r in rows[i-4:i+1])/5) for i in range(4,len(rows))]
        threshold = .9*max(v for _,v in windows) if windows else None
        selected = next((i for i,v in windows if v >= threshold), None)
        healths = sorted(folder.glob('chunk_*/eval/summary_*.json'))
        health = json.loads(healths[-1].read_text()) if healths else None
        fmt = health['action_format']['value'] if health else None
        max_kl = max(r['kl'] for r in rows)
        growth = max(v for _,v in windows)-windows[0][1] if windows else None
        coverage = health.get('coverage') if health else None
        complete = bool(coverage and coverage['planned']==coverage['completed']==coverage['status_ok']==222)
        failures = []
        if not sequential:
            failures.append('nonsequential training records')
        if max_kl > .5:
            failures.append('KL > 0.5')
        if fmt is not None and fmt < .95:
            failures.append('action format < 95%')
        if health and not complete:
            failures.append('incomplete health evaluation')
        result['arms'][arm] = {'iterations':len(rows), 'max_kl':max_kl, 'latest_format':fmt,
            'reward_growth':growth, 'growth_threshold':.2*sigma, 'tentative_threshold_iteration':selected,
            'health_checkpoints':len(healths), 'latest_health_complete':complete, 'failures':failures}
        lines.append(f'| {arm} | {len(rows)} | {max_kl:.5g} | {fmt if fmt is not None else "pending"} | {selected} |')
    lines += ['', 'T is provisional until all four 80-iteration pilots and their health checks complete.', '',
              '| Partner | Completion | Format | Qualified |', '|---|---:|---:|---|']
    for path in sorted((root/'partners').glob('*/qualification/qualification.json')):
        q = json.loads(path.read_text())
        result['partners'][q['name']] = q
        lines.append(f"| {q['name']} | {q['team_completion']} | {q['partner_format_valid']} | {q['qualified']} |")
    full = len(result['arms'])==4 and all(a['iterations']==80 and a['health_checkpoints']==8
               and a['latest_health_complete'] and not a['failures'] for a in result['arms'].values())
    if full:
        result['candidate_T'] = 10*((max(a['tentative_threshold_iteration'] for a in result['arms'].values())+9)//10)
        result['all_rewards_flat'] = all(a['reward_growth'] < a['growth_threshold'] for a in result['arms'].values())
        lines += ['', f"Candidate T: {result['candidate_T']}; all rewards flat: {result['all_rewards_flat']}.",
                  'G4 still requires skill-regression review, partner registration, source/evidence audit and protocol freeze.']
    if state.get('error'):
        lines += ['', 'Recorded stop: '+state['error']]
    (root/'live_summary.json').write_text(json.dumps(result,indent=2))
    (root/'LIVE_REPORT.md').write_text('\n'.join(lines)+'\n')
    return state['status']


def mirror(root):
    script = '''import json
from pathlib import Path
root=Path(REMOTE)
names={'state.json','campaign_config.json','pilot_dev_manifest.json','qualification.json',
       'partner_qualification_uses.jsonl','stage_result.json','gpu_after.json','iterations.jsonl',
       'training_contract.json','run_status.json','partner_weight_checksums.json',
       'output_policy_amendment.json','pretrain_supplemental.json'}
out={}
for p in root.rglob('*'):
 if p.is_file() and (p.name in names or p.name.startswith('summary_') or p.name.endswith('.done.json')):
  text=p.read_text()
  if p.suffix=='.jsonl':
   lines=text.splitlines(keepends=True)
   if lines and not lines[-1].endswith('\\n'):
    lines=lines[:-1]  # A currently-writing final record will be mirrored at the next poll.
   for line in lines:
    json.loads(line)  # Never hide malformed interior records.
   text=''.join(lines)
  out[str(p.relative_to(root))]=text
print(json.dumps(out))
'''.replace('REMOTE',repr(REMOTE))
    response = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','gpu5','python3','-'],
                              input=script,capture_output=True,text=True,check=True,timeout=60)
    for rel, content in json.loads(response.stdout).items():
        path = root / rel
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+'.mirror_tmp')
        temporary.write_text(content)
        temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--once',action='store_true')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    while True:
        try:
            mirror(args.output)
            status=summarize(args.output)
            print(datetime.datetime.now(datetime.timezone.utc).isoformat(),status,flush=True)
            if args.once or status!='running':
                return
        except Exception as exc:
            print(datetime.datetime.now(datetime.timezone.utc).isoformat(),type(exc).__name__,str(exc),flush=True)
            if args.once:
                raise
        time.sleep(45)


if __name__=='__main__':
    main()
