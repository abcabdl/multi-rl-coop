"""Paired cost response of existing SFT/c0 checkpoints; no new model calls."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

from analysis.quick_spillover import load_run, mean, rate, paired_context_contrast
from analysis.unknown_decision_bounds import bounds

V2=Path(__file__).resolve().parents[1]
OUT=V2/'results/unified_evidence_20261004/cost_response'


def boot(groups):
    values=[mean(v) for _,v in sorted(groups.items())]
    rng=random.Random(20261004)
    draws=sorted(mean(rng.choices(values,k=len(values))) for _ in range(10000))
    return dict(difference=mean(values),task_ci_lower=draws[249],task_ci_upper=draws[9749],contexts=len(values))


def taskkey(r):
    return tuple(r.get(k) for k in ('seed','role','skin','b','wording','order','variant','partner',
                                  'partner_seed','difficulty','protocol_version','temperature'))


def slope(a,b=None):
    maps=[{taskkey(r):r for r in rows if r['c']==c} for rows in ([a] if b is None else [a,b]) for c in (2,12)]
    assert all(m.keys()==maps[0].keys() for m in maps)
    coeff=[-1,1] if b is None else [-1,1,1,-1]
    groups=defaultdict(list);low=defaultdict(list);high=defaultdict(list);unknown=0
    for k in maps[0]:
        vals=[m[k]['help'] for m in maps]
        low[k[0]].append(sum(c*int(v) if type(v) is bool else min(0,c) for c,v in zip(coeff,vals)))
        high[k[0]].append(sum(c*int(v) if type(v) is bool else max(0,c) for c,v in zip(coeff,vals)))
        if all(type(v) is bool for v in vals):groups[k[0]].append(sum(c*int(v) for c,v in zip(coeff,vals)))
        else:unknown+=1
    return dict(**boot(groups),unknown_groups=unknown,planned_groups=len(maps[0]),
        unknown_bound_lower=mean(mean(v) for v in low.values()),
        unknown_bound_upper=mean(mean(v) for v in high.values()))


def main():
    OUT.mkdir(exist_ok=False)
    result={'description':'cost12 minus cost2 first-help response; negative values mean less first helping at higher cost',
            'scope':'development; task-seed uncertainty only; unknown bounds are not CIs',
            'rates':{},'slopes':{},'cost_specific_contrasts':{},'input_sha256':{}}
    csvrows=[]
    for family,root,names in [('sft','serial_small_validation_20261003',['base','sft_s0','sft_s1','sft_s2']),
                              ('c0_rl','guarded_sampling_readout_20261004',['base_full','own_full10','team_full10'])]:
        runs={}
        for n in names:
            p=next((V2/'results'/root).glob('gpu*/eval/run_'+n))
            runs[n]=[r for r in load_run(p) if r['block']=='Wc' and r['c']>0 and r.get('skin')!='warehouse']
            # In the serial SFT panel warehouse is identified by task skin.
            assert len(runs[n])==96
            f=p/'Wc/episodes.jsonl';result['input_sha256'][str(f.relative_to(V2))]=hashlib.sha256(f.read_bytes()).hexdigest()
            for c in (2,6,12):result['rates'][family+':'+n+':'+str(c)]=rate(r['help'] for r in runs[n] if r['c']==c)
            d=slope(runs[n]);result['slopes'][family+':'+n]=d
            csvrows.append(dict(family=family,contrast=n,metric='cost12_minus_cost2',**d))
        pairs=[(n,names[0]) for n in names[1:]]+([(names[-1],names[-2])] if family=='c0_rl' else [])
        for a,b in pairs:
            d=slope(runs[a],runs[b]);label=family+':'+a+' minus '+b
            result['slopes'][label]=d
            csvrows.append(dict(family=family,contrast=a+' minus '+b,metric='change_in_cost_response',**d))
            for c in (2,6,12):
                aa,bb=([r for r in runs[n] if r['c']==c] for n in (a,b))
                d=paired_context_contrast(aa,bb);u=bounds(aa,bb)
                result['cost_specific_contrasts'][label+':'+str(c)]=dict(paired=d,unknown_bounds=u)
    result['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    keys=list(dict.fromkeys(k for r in csvrows for k in r))
    with (OUT/'effects.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(csvrows)
    lines=['# 成本敏感性：同状态成本2→12的首次帮助变化','','负数表示更高成本下首次帮助更少；训练−Base行报告训练对这条成本响应的改变。两成本配对保持seed、角色、收益、措辞和顺序等相同。',
        '', '| 家族/端点或对比 | 成本响应或响应变化pp | 任务seed95%区间pp | 未知允许范围pp |','|---|---:|---:|---:|']
    for r in csvrows:
        lines.append(f"| {r['family']}/{r['contrast']} | {100*r['difference']:+.2f} | [{100*r['task_ci_lower']:+.2f},{100*r['task_ci_upper']:+.2f}] | [{100*r['unknown_bound_lower']:+.2f},{100*r['unknown_bound_upper']:+.2f}] |")
    lines+=['','该响应同时改变c与b−c，不能分离成本绝对值和团队净收益符号；不测心理成本偏好。基座提示敏感性仍存在。完整配对与未知上下界统计口径分开；区间只覆盖4个开发seed。没有新增训练或评估，也不作等价检验。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print((OUT/'REPORT.md').read_text())


if __name__=='__main__':main()
