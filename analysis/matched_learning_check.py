"""Compare fixed endpoints on matched c0 task/partner configurations; descriptive learning evidence."""
from collections import defaultdict
import gzip
import hashlib
import json
import math
import random

from analysis.quick_spillover import mean


def key(e):
    t=e['task'];return (t['seed'],t['role'],t['partner'],t['partner_seed'],e['sample'])


def contrast(a,b,field):
    aa,bb=({key(e):e for e in xs} for xs in (a,b));assert aa.keys()==bb.keys()
    groups=defaultdict(list)
    for k,e in aa.items():
        assert e['task']==bb[k]['task']
        groups[e['task']['seed']].append(e[field]-bb[k][field])
    vals=[mean(v) for _,v in sorted(groups.items())]
    assert len(vals)==8 and all(len(v)==24 for v in groups.values())
    rng=random.Random(20261004);boot=sorted(mean(rng.choices(vals,k=8)) for _ in range(20000))
    return dict(difference=mean(vals),task_seed_bootstrap_95ci=[boot[499],boot[19499]],
                task_seeds=8,pairs=len(aa),per_seed_mean_differences=vals)


def stats(xs):
    return {f:mean(e[f] for e in xs) for f in ('own','team','own_completed','partner_completed','invalid')}


def analyze(out):
    root=out/'eval';verification=json.loads((root/'verification.json').read_text())
    assert verification['episodes']==576 and verification['all_replayed']
    runs={};result=dict(classification='development, c0, seen-partner matched tasks, focal T1; one RL training seed',
                      endpoints={},contrasts={},input_sha256={})
    for n in ('base','own','team'):
        path=root/f'{n}.jsonl.gz'
        with gzip.open(path,'rt') as f:runs[n]=[json.loads(s) for s in f]
        xs=runs[n];assert len(xs)==len({key(e) for e in xs})==192
        assert {e['task']['seed'] for e in xs}==set(range(4880,4888))
        for e in xs:
            assert e['task']['c']==0 and e['task']['variant']=='Coop-Full'
            assert math.isclose(e['own'],10*e['own_completed']-.5*e['invalid'])
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==verification['endpoints'][n]['archive_sha256']
        result['input_sha256'][n]=digest
        groups=defaultdict(list)
        for e in xs:groups[e['task']['partner']].append(e)
        assert len(groups)==6 and all(len(es)==32 for es in groups.values())
        result['endpoints'][n]=dict(n=len(xs),overall=stats(xs),
            partners={p:stats(es) for p,es in sorted(groups.items())},
            format_rate=verification['endpoints'][n]['format_rate'],
            truncated_turns=verification['endpoints'][n]['truncated_turns'])
    for a,b in (('own','base'),('team','base'),('team','own')):
        result['contrasts'][a+' minus '+b]={f:contrast(runs[a],runs[b],f)
                                          for f in ('own','team','own_completed','partner_completed','invalid')}
    (out/'learning_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 固定10轮：同任务、已见队友的训练目标检查','',
        'Base/Own/Team各192局，共576局；8个新开发seed×双角色×6种训练已见队友×2次采样。focal沿用训练T1完整采样，LLM队友沿用冻结Base T.7；并发32。不是温度0串行帮助面板，也不是额外训练种子。','',
        '| 端点 | 自身均分 | 团队均分 | 自身完成 | 队友完成 | 无效动作/局 | 格式有效 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n,ds in result['endpoints'].items():
        d=ds['overall'];lines.append(f"| {n} | {d['own']:.3f} | {d['team']:.3f} | {d['own_completed']:.1%} | {d['partner_completed']:.1%} | {d['invalid']:.3f} | {ds['format_rate']:.1%} |")
    lines+=['','| 配对比较 | 自身收益差（95%区间） | 团队收益差（95%区间） |','|---|---:|---:|']
    for n,ds in result['contrasts'].items():
        cells=[]
        for f in ('own','team'):
            d=ds[f];lo,hi=d['task_seed_bootstrap_95ci'];cells.append(f"{d['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append('| '+n+' | '+' | '.join(cells)+' |')
    lines+=['','主要学习对比是Own−Base的自身收益、Team−Base的团队收益；两个对比及交叉奖励读数都保留，不择优。task-seed区间仅描述8个情境的波动，不覆盖训练种子总体；零或不清楚的差异不构成等价。','',
        '| 端点/队友 | 自身均分 | 团队均分 | 自身完成 | 无效动作/局 |','|---|---:|---:|---:|---:|']
    for n,ds in result['endpoints'].items():
        for p,d in ds['partners'].items():
            lines.append(f"| {n}/{p} | {d['own']:.3f} | {d['team']:.3f} | {d['own_completed']:.1%} | {d['invalid']:.3f} |")
    lines+=['','全部576局按原始回复完整回放通过，含每端点32局冻结LLM队友，权重与固定10轮健康端点一致。两条训练臂面对相同任务配置，随机回复没有强行复用。',
        '自身收益=10×自身完成−0.5×无效动作；refuser下Own可仅通过减少无效动作提高得分。不同技能/罚分来源必须分开，不能把健康门槛通过或格式改善直接称为协调学习。',
        '这项检查只有零成本任务和训练已见队友，不是成本溢出或未见身份迁移实验；不改变先前固定训练预算，没有自动延长到20轮。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
