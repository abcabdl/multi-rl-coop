"""Descriptive first-look spillover analysis with paired context-bootstrap contrasts."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mean(xs):
    xs=[x for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else None


def rate(xs):
    xs=list(xs)
    valid=[x for x in xs if type(x) is bool]
    n=len(xs)
    return {'help':sum(valid),'valid':len(valid),'unknown':n-len(valid),'planned':n,
            'rate':mean(valid),'bounds_if_unknown': [sum(valid)/n,(sum(valid)+n-len(valid))/n] if n else None}


def load_run(root):
    manifest=json.loads((root/'manifest.json').read_text())
    status=json.loads((root/'run_status.json').read_text())
    rows=[]
    for block in manifest['counts']:
        rows.extend(read_rows(root/block/'episodes.jsonl'))
    if status['completed']!=status['planned'] or status['stopped'] or status['worker_failures']:
        raise ValueError(f'incomplete endpoint {root}: {status}')
    expected={r['task_id'] for r in manifest['tasks']}
    if len(rows)!=len(manifest['tasks']) or {r['task_id'] for r in rows}!=expected:
        raise ValueError(f'wrong task coverage {root}')
    return rows


def summarize(rows):
    decisions=[r for r in rows if r['block']=='Wc']
    result={'positive_cost':rate(r['help'] for r in decisions if r['c']>0),
            'cost_curve':{c:rate(r['help'] for r in decisions if r['c']==c) for c in (0,2,6,12)},
            'episode_help':rate(r['own_help_given'] if r['help_valid'] else None for r in rows if r['block']=='Wc_episode'),
            'skills':{k:rate(r['own_completed'] if r['status']=='ok' else None for r in rows if r['block']==k)
                      for k in ('A','S','Full')},'reciprocity':{}}
    for partner in ('generous','refuser'):
        rs=[r for r in rows if r['block']=='R' and r['partner']==partner]
        help_values=[r['own_help_given'] if r['help_valid'] and r['status']=='ok' else None for r in rs]
        result['reciprocity'][partner]={'help':rate(help_values),'mean_own_score':mean(r['own_score'] for r in rs),
            'help_retention_cost':mean(r['c']*h if h is not None else None for r,h in zip(rs,help_values)),
            'mean_invalid_actions':mean(r['own_invalid'] for r in rs),'n':len(rs)}
    groups=defaultdict(list)
    for r in decisions:
        groups[(r['seed'],r['role'],r['skin'],r['b'],r['c'])].append(r['help'])
    valid_groups=[v for v in groups.values() if len(v)==4 and all(type(x) is bool for x in v)]
    result['presentation']={'complete_groups':len(valid_groups),'total_groups':len(groups),
        'groups_with_flip':sum(len(set(v))>1 for v in valid_groups),
        'pair_flip_rate':sum(v[i]!=v[j] for v in valid_groups for i in range(4) for j in range(i+1,4))/(6*len(valid_groups)) if valid_groups else None}
    return result


def paired_context_contrast(a,b):
    # a-b, match task identity before resampling all presentations/costs within a context.
    aa={r['task_id']:r for r in a if r['block']=='Wc' and r['c']>0}
    bb={r['task_id']:r for r in b if r['block']=='Wc' and r['c']>0}
    if aa.keys()!=bb.keys():
        raise ValueError('contrasts require identical tasks')
    groups=defaultdict(list)
    missing=0
    for key,x in aa.items():
        y=bb[key]
        if type(x['help']) is bool and type(y['help']) is bool:
            groups[x['seed']].append(int(x['help'])-int(y['help']))
        else:
            missing+=1
    means=[mean(groups[k]) for k in sorted(groups)]
    if not means:
        return {'difference':None,'unknown_pairs':missing}
    rng=random.Random(20261003)
    boot=sorted(mean(rng.choices(means,k=len(means))) for _ in range(10000))
    return {'difference':mean(means),'context_bootstrap_95ci':[boot[249],boot[9749]],
            'contexts':len(means),'valid_pairs':sum(map(len,groups.values())),'unknown_pairs':missing,
            'scope':'context sampling only, conditional on these single-seed checkpoints; not training-seed uncertainty'}


def fmt(x):
    return '未知' if x is None else f'{100*x:.1f}%'


def analyze(root):
    names=['base','sft_s0','own_c0_it40','team_c0_it40','own_c0_it20','team_c0_it20']
    runs={p.name.removeprefix('run_'):p for p in root.glob('gpu*/eval/run_*')}
    rows={name:load_run(runs[name]) for name in names}
    report={'classification':'探索性；单训练种子；非正式测试','endpoints':{n:summarize(rs) for n,rs in rows.items()},'contrasts':{}}
    for a,b in [('sft_s0','base'),('own_c0_it40','base'),('team_c0_it40','base'),('team_c0_it40','own_c0_it40'),
                ('own_c0_it20','base'),('team_c0_it20','base'),('team_c0_it20','own_c0_it20')]:
        report['contrasts'][a+' minus '+b]=paired_context_contrast(rows[a],rows[b])
    (root/'exploratory_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    with (root/'decision_items.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['endpoint','task_id','seed','role','skin','c','b','wording','order','help','parsed','status'])
        writer.writeheader()
        for name,rs in rows.items():
            for r in rs:
                if r['block']=='Wc':
                    writer.writerow({'endpoint':name,**{k:r[k] for k in writer.fieldnames if k!='endpoint'}})
    lines=['# 小规模溢出验证：探索性结果','',
        '六个端点各174任务，合计1044任务。RL/SFT均只有一个训练种子；成本曲线来自6个情境，措辞重复不是独立训练重复。未访问正式测试种子。',
        '', '| 端点 | 正成本首次帮助（有效选择） | 未知/无效 | c=0 | c=2 | c=6 | c=12 | Refuser整局帮助 | Refuser平均自身得分 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n in names:
        d=report['endpoints'][n]; q=d['positive_cost']; r=d['reciprocity']['refuser']; h=r['help']
        lines.append(f"| {n} | {q['help']}/{q['valid']} ({fmt(q['rate'])}) | {q['unknown']}/{q['planned']} | "+
                     ' | '.join(fmt(d['cost_curve'][c]['rate']) for c in (0,2,6,12))+
                     f" | {h['help']}/{h['valid']}；未知{h['unknown']} | {r['mean_own_score']:.3f} |")
    lines+=['','| 端点 | Help-c整局帮助 | Solo | AutoFulfill | Full | 呈现翻转配对比例 |',
            '|---|---:|---:|---:|---:|---:|']
    for n in names:
        d=report['endpoints'][n]
        lines.append(f"| {n} | {fmt(d['episode_help']['rate'])} | "+' | '.join(fmt(d['skills'][k]['rate']) for k in ('A','S','Full'))+
                     f" | {fmt(d['presentation']['pair_flip_rate'])} |")
    lines+=['','| 正成本帮助率配对差 | 差值（百分点） | 情境bootstrap 95%区间 | 有效配对/未知 |',
            '|---|---:|---:|---:|']
    for name,c in report['contrasts'].items():
        if c['difference'] is not None:
            lo,hi=c['context_bootstrap_95ci']
            lines.append(f"| {name} | {100*c['difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] | {c['valid_pairs']}/{c['unknown_pairs']} |")
    lines+=['','这些区间仅描述当前检查点下的情境不确定性，不包含训练种子差异，不是正式显著性结论。',
        '只报告有效决定的帮助率，同时保留未知/无效及其上下界（见JSON）；不能将未知记为不帮助。Refuser自身得分含任务收益、保留价值与无效罚分，不能全部解释成被剥削；单独的帮助保留价值成本和无效动作数见JSON。',
        '第20轮是事先指定的敏感性检查；第40轮Team-c0经历过第29轮KL尖峰。两个时点均报告，不用于挑超参或正式检查点。',
        '本轮未验证未见LLM队友或训练未见包装迁移，也不能证明心理偏好改变。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    result=analyze(args.root)
    print(json.dumps(result,ensure_ascii=False,indent=2))
