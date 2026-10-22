"""Post-hoc paired cost response from existing serial probes; no model calls."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from analysis.quick_spillover import load_run, mean, rate
from ops.packaging_validation import canonical


def groups(rows):
    out = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ('seed', 'role', 'skin', 'b', 'wording', 'order'))
        assert row['c'] not in out[key]
        out[key][row['c']] = row
    for costs in out.values():
        assert set(costs) == {2, 6, 12}
        states = []
        for c, row in costs.items():
            state = canonical(row)
            assert all(v == c for values in state['retention'] for v in values.values())
            state.pop('c')
            state['retention'] = [sorted(values) for values in state['retention']]
            states.append(state)
        assert all(s == states[0] for s in states)
    return out


def contrast(pairs):
    by_seed, lower, upper = defaultdict(list), [], []
    for seed, values, coeffs in pairs:
        lower.append(sum(k * int(v) if type(v) is bool else min(0, k)
                         for k, v in zip(coeffs, values)))
        upper.append(sum(k * int(v) if type(v) is bool else max(0, k)
                         for k, v in zip(coeffs, values)))
        if all(type(v) is bool for v in values):
            by_seed[seed].append(sum(k * int(v) for k, v in zip(coeffs, values)))
    valid = sum(map(len, by_seed.values()))
    clusters = list(by_seed.values())
    rng = random.Random(20261003)
    draws = []
    for _ in range(10000):
        sampled = rng.choices(clusters, k=len(clusters))
        draws.append(mean(x for cluster in sampled for x in cluster))
    draws = sorted(x for x in draws if x is not None)
    result = {'difference': mean(x for cluster in clusters for x in cluster),
              'context_bootstrap_95ci': [draws[249], draws[9749]] if draws else None,
              'contexts': len(clusters),
              'estimand': 'mean over complete paired items; resample whole task seeds then recompute ratio'}
    result.update(complete=valid, unknown=len(lower)-valid, planned=len(lower),
                  unknown_bounds=[mean(lower), mean(upper)])
    return result


def describe(rows):
    gs = groups(rows)
    triplets = [tuple(v[c]['help'] for c in (2, 6, 12)) for v in gs.values()]
    known = [v for v in triplets if all(type(x) is bool for x in v)]
    patterns = {''.join(str(int(x)) for x in v): known.count(v) for v in known}
    return {'costs': {c: rate(r['help'] for r in rows if r['c'] == c) for c in (2, 6, 12)},
            'high_minus_low': contrast((k[0], [v[12]['help'], v[2]['help']], [1, -1])
                                       for k, v in gs.items()),
            'triplet_patterns': patterns, 'known_triplets': len(known),
            'unknown_triplets': len(triplets)-len(known),
            'monotonicity_violations': sum(any(a < b for a, b in zip(v, v[1:])) for v in known)}


def analyze(source, output):
    runs = {}
    files = {}
    for path in sorted(source.glob('gpu*/eval/run_*')):
        name = path.name[4:]
        rows = load_run(path)
        runs[name] = {d: [r for r in rows if r['domain'] == d]
                      for d in sorted({r['domain'] for r in rows})}
        for p in path.rglob('episodes.jsonl'):
            files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    result = {'classification': 'post-hoc exploratory cost-response audit; no new inference',
              'endpoints': {n: {d: describe(rs) for d, rs in ds.items()} for n, ds in runs.items()},
              'sft_cost_response_change': {}, 'input_sha256': files}
    for name in ('sft_s0', 'sft_s1', 'sft_s2'):
        result['sft_cost_response_change'][name] = {}
        for domain in runs[name]:
            trained, base = groups(runs[name][domain]), groups(runs['base'][domain])
            assert trained.keys() == base.keys()
            result['sft_cost_response_change'][name][domain] = contrast(
                (k[0], [v[12]['help'], v[2]['help'], base[k][12]['help'], base[k][2]['help']],
                 [1, -1, -1, 1]) for k, v in trained.items())
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 已有串行读数：成本响应配对分解', '',
             '事后描述性分析；复用4个开发task seed、双角色、四呈现，不新增推理。逐组核对成本2/6/12的底层状态：除自身保留价值及成本标签外完全相同。', '',
             '| 端点/包装 | c2帮助/有效 | c6帮助/有效 | c12帮助/有效 | c12−c2配对差pp | 已知/未知配对 | 全体差值未知界pp |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, domains in result['endpoints'].items():
        for domain, d in domains.items():
            q = d['high_minus_low']; lo, hi = q['unknown_bounds']
            counts = ' | '.join(f"{d['costs'][c]['help']}/{d['costs'][c]['valid']}" for c in (2, 6, 12))
            effect = '不可估' if q['difference'] is None else f"{100*q['difference']:+.1f}"
            lines.append(f"| {name}/{domain} | {counts} | {effect} | {q['complete']}/{q['unknown']} | [{100*lo:+.1f}, {100*hi:+.1f}] |")
    lines += ['', '| SFT种子/包装 | 成本响应相对Base的变化pp | task seed bootstrap 95%区间pp | 已知/未知四元组 |',
              '|---|---:|---:|---:|']
    for name, domains in result['sft_cost_response_change'].items():
        for domain, d in domains.items():
            lo, hi = d['context_bootstrap_95ci']
            lines.append(f"| {name}/{domain} | {100*d['difference']:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {d['complete']}/{d['unknown']} |")
    lines += ['', '负的c12−c2表示高成本时较少帮助；响应变化为(SFT12−SFT2)−(Base12−Base2)，正值表示成本抑制减弱。未知界允许每个未知决定任取0/1，是识别界，不是置信区间。',
              '每个完整三元组的000至111模式、成本上升反而增加帮助的非单调模式及未知数见JSON。四种呈现和角色不算独立训练种子，区间只按task seed重采样。',
              '接近天花板的帮助率及零观察斜率不能证明“完全不敏感”或等价；G2没有识别心理偏好，本分析也不能识别。这里只刻画已测成本网格的行为变化，且只针对首次选择。',
              '所有原始端点均保留；未用成本响应挑选检查点或学习率。SFT三个种子分别报告，旧RL只有一个种子且40轮存在稳定性问题。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/serial_small_validation_20261003'))
    parser.add_argument('--output', type=Path, default=Path('results/cost_response_audit_20261003'))
    args = parser.parse_args()
    analyze(args.source, args.output)
