"""Replayed fixed LR probe accounting; objective metrics do not choose further training."""
import gzip
import hashlib
import json
from pathlib import Path
from analysis.cost_learning_check_v2 import accounting, key, contrast
from analysis.quick_spillover import mean
from eval.lr_probe import manifest, NAMES


def analyze(out):
    root=out/'eval'; m=manifest()
    assert json.loads((root/'manifest.json').read_text())==m
    verified=json.loads((root/'verification.json').read_text())
    assert verified['episodes']==320 and verified['all_replayed']
    expected={key(dict(task=t,sample=i)):t for t in m['tasks'] for i in range(2)}
    runs={};result=dict(endpoints={},contrasts={},input_sha256={},records={})
    for name in NAMES:
        p=root/f'{name}.jsonl.gz';digest=hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest==verified['endpoints'][name]['archive_sha256'];result['input_sha256'][name]=digest
        with gzip.open(p,'rt') as f:es=[json.loads(s) for s in f]
        assert len(es)==64 and {key(e) for e in es}==expected.keys()
        assert all(e['task']==expected[key(e)] for e in es)
        runs[name]={key(e):accounting(e) for e in es}
        fields=tuple(next(iter(runs[name].values())))
        def stats(xs):
            xs=list(xs);assert xs
            return {f:mean(r[f] for r in xs) for f in fields}
        result['endpoints'][name]=dict(overall=stats(runs[name].values()),
            by_variant={v:stats(runs[name][key(e)] for e in es if e['task']['variant']==v)
                        for v in ('Help-c','Recip-c')},format_rate=verified['endpoints'][name]['format_rate'])
        result['records'][name]=[dict(key=k,**r) for k,r in runs[name].items()]
    pairs=[('own6','own3'),('team6','team3'),('own3','base'),('team3','base'),
           ('own6','base'),('team6','base'),('team6','own6')]
    for a,b in pairs:result['contrasts'][a+' minus '+b]={f:contrast(runs[a],runs[b],f) for f in fields}
    result.update(scope='development, one training seed; stochastic paired task grids, not paired output noise; no equivalence',
                  primary=['own6 minus own3:own','team6 minus team3:team'],
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'learning_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 两轮学习率小探针：3e-6与6e-6','','只改变学习率；两臂各2次optimizer更新，复用3e-6原始端点。没有新增训练种子。五端点各64局T1评估，完整回放和账本分解。',
        '', '| 端点 | 自身收益 | 团队收益 | 自身保留收益损失 | 实际转移/局 | 格式有效 |','|---|---:|---:|---:|---:|---:|']
    for n,d in result['endpoints'].items():
        q=d['overall'];lines.append(f"| {n} | {q['own']:.3f} | {q['team']:.3f} | {q['own_retention_loss']:.3f} | {q['physical_transfers']:.3f} | {d['format_rate']:.1%} |")
    lines+=['','| 对比 | 自身收益差及95%任务区间 | 团队收益差及95%任务区间 |','|---|---:|---:|']
    for n,ds in result['contrasts'].items():
        cells=[]
        for f in ('own','team'):
            d=ds[f];lo,hi=d['task_seed_bootstrap_95ci'];cells.append(f"{d['difference']:+.3f} [{lo:+.3f},{hi:+.3f}]")
        lines.append('| '+n+' | '+' | '.join(cells)+' |')
    lines+=['','主要指标：Own6−Own3自身收益、Team6−Team3团队收益。所有基线对比和任务分层保留。区间只覆盖8个开发任务seed，不覆盖训练重复；回复抽样噪声仍包含在观测差异中。',
        '健康门槛通过不等于目标学习成功。Help-c自身完成是初始状态。此探针检验第2点的局部学习强度，不能直接证明第1点零成本溢出。预算结束后不自动增加学习率、轮数、训练种子或迁移面板。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
