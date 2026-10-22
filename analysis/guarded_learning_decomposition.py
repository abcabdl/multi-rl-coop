"""Posthoc accounting decomposition of the fixed576 learning panel, no model calls."""
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

from analysis.matched_learning_check import key
from analysis.quick_spillover import mean


def main():
    v2 = Path(__file__).resolve().parents[1]
    source = v2/'results/guarded_sampling_learning_20261004'
    out = v2/'results/guarded_learning_decomposition_20261004'
    out.mkdir(exist_ok=False)
    verification = json.loads((source/'eval/verification.json').read_text())
    assert verification['all_replayed'] and verification['episodes'] == 576
    runs = {}
    result = dict(classification='posthoc accounting and leave-one-task-seed sensitivity; one RL seed',
                  input_sha256={}, contrasts={})
    for name in ('base', 'own', 'team'):
        path = source/'eval'/f'{name}.jsonl.gz'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == verification['endpoints'][name]['archive_sha256']
        result['input_sha256'][name] = digest
        with gzip.open(path, 'rt') as f:
            rows = [json.loads(line) for line in f]
        runs[name] = {}
        for e in rows:
            assert e['task']['c'] == 0
            own_completion = 10 * int(e['own_completed'])
            partner_completion = 10 * int(e['partner_completed'])
            own_penalty = -.5 * e['invalid']
            partner_penalty = e['partner_score'] - partner_completion
            assert partner_penalty <= 0 and math.isclose(2*partner_penalty, round(2*partner_penalty))
            assert math.isclose(e['own'], own_completion + own_penalty)
            assert math.isclose(e['team'], own_completion + partner_completion + own_penalty + partner_penalty)
            runs[name][key(e)] = dict(seed=e['task']['seed'], partner=e['task']['partner'],
                own_completion=own_completion, partner_completion=partner_completion,
                own_penalty=own_penalty, partner_penalty=partner_penalty, own=e['own'], team=e['team'])
        assert len(runs[name]) == 192
    fields = ('own_completion','partner_completion','own_penalty','partner_penalty','own','team')
    for name in ('own', 'team'):
        assert runs[name].keys() == runs['base'].keys()
        groups = defaultdict(list)
        seeds = defaultdict(list)
        for k, e in runs[name].items():
            delta = {f:e[f]-runs['base'][k][f] for f in fields}
            groups[e['partner']].append(delta)
            seeds[e['seed']].append(delta)
        rows = [d for values in groups.values() for d in values]
        primary = name
        per_seed = {s:mean(d[primary] for d in values) for s,values in seeds.items()}
        loo = {s:mean(v for t,v in per_seed.items() if t != s) for s in seeds}
        result['contrasts'][name] = dict(overall={f:mean(d[f] for d in rows) for f in fields},
            by_partner={p:{f:mean(d[f] for d in values) for f in fields} for p,values in sorted(groups.items())},
            primary_metric=primary, primary_per_task_seed=per_seed,
            leave_one_task_seed_out=loo, leave_one_task_seed_out_range=[min(loo.values()),max(loo.values())])
    result['analysis_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    lines = ['# 干净10轮收益提升的账本分解','',
        '事后CPU分析，复用576局已完整回放的原始结果，无新增模型调用。以下各项均为RL−Base的每局平均得分增量。完成贡献=10×完成率变化；罚分贡献为负罚分的变化，正值表示少扣分。','',
        '| 端点 | 自身完成贡献 | 自身罚分贡献 | 自身收益差 | 队友完成贡献 | 队友罚分贡献 | 团队收益差 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n, ds in result['contrasts'].items():
        d=ds['overall']
        lines.append('| '+n+' | '+' | '.join(f'{d[f]:+.4f}' for f in
            ('own_completion','own_penalty','own','partner_completion','partner_penalty','team'))+' |')
    lines += ['', '主要学习对比逐一去掉一个task seed后的点估计范围：']
    for n, d in result['contrasts'].items():
        lo,hi=d['leave_one_task_seed_out_range']
        lines.append(f'- {n}的{d["primary_metric"]}收益增量：[{lo:+.4f}, {hi:+.4f}]。')
    lines += ['', '| 端点/队友 | 自身收益差 | 团队收益差 | 自身完成贡献 | 自身罚分贡献 |',
              '|---|---:|---:|---:|---:|']
    for n,ds in result['contrasts'].items():
        for p,d in ds['by_partner'].items():
            lines.append('| '+n+'/'+p+' | '+' | '.join(f'{d[f]:+.4f}' for f in
                ('own','team','own_completion','own_penalty'))+' |')
    lines += ['', '两臂自身完成贡献均+0.8333分：总体自身收益提升主要来自完成更多任务，不能仅用少罚分解释。但队友分层并非全面提升：两臂在reciprocator下自身得分均下降，面对训练已见LLM时团队得分也均下降。',
        '这是奖励的会计恒等式分解，不是技能或心理机制的因果识别。逐一删除敏感性范围不是置信区间；8个任务seed不能替代多个训练seed。T1训练匹配面板的改善不保证T0技能面板或所有队友改善，不作为改选训练预算的依据。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print((out/'REPORT.md').read_text())


if __name__ == '__main__':
    main()
