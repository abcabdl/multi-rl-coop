"""Exploratory crossed training-seed/task-seed bootstrap for the completed serial SFT panel."""
import argparse
import json
from pathlib import Path
import random
from analysis.quick_spillover import load_run, mean


def crossed(matrix, draws=20000):
    assert matrix and matrix[0] and all(len(r) == len(matrix[0]) for r in matrix)
    rng = random.Random(20261003)
    boot = []
    for _ in range(draws):
        train = rng.choices(range(len(matrix)), k=len(matrix))
        task = rng.choices(range(len(matrix[0])), k=len(matrix[0]))
        # Shared task draw preserves shared Base outcomes across all SFT seeds.
        boot.append(mean(matrix[i][j] for i in train for j in task))
    boot.sort()
    return {'difference': mean(mean(r) for r in matrix), 'crossed_bootstrap_95ci':
            [boot[int(.025*draws)-1], boot[int(.975*draws)-1]],
            'training_seeds': len(matrix), 'task_seeds': len(matrix[0]), 'draws': draws}


def analyze(root):
    runs = {}
    for name in ['base', 'sft_s0', 'sft_s1', 'sft_s2']:
        rows = load_run(next(root.glob(f'gpu*/eval/run_{name}')))
        runs[name] = {r['task_id']: r for r in rows}
    result = {'classification': 'post-hoc exploratory crossed bootstrap; three training seeds and four reused task seeds',
              'domains': {}}
    for domain in ['seen', 'warehouse']:
        ids = [k for k in runs['base'] if k.startswith('warehouse:') == (domain == 'warehouse')]
        seeds = sorted({runs['base'][k]['seed'] for k in ids})
        matrix, unknown, bounds = [], [], []
        for name in ['sft_s0', 'sft_s1', 'sft_s2']:
            group, lower, upper = [], [], []
            missing = 0
            for seed in seeds:
                differences = []
                for key in ids:
                    if runs['base'][key]['seed'] != seed:
                        continue
                    a, b = runs[name][key]['help'], runs['base'][key]['help']
                    av = [int(a), int(a)] if type(a) is bool else [0, 1]
                    bv = [int(b), int(b)] if type(b) is bool else [0, 1]
                    lower.append(av[0]-bv[1]); upper.append(av[1]-bv[0])
                    if type(a) is bool and type(b) is bool:
                        differences.append(int(a)-int(b))
                    else:
                        missing += 1
                if not differences:
                    raise ValueError('empty task cluster')
                group.append(mean(differences))
            matrix.append(group); unknown.append(missing); bounds.append([mean(lower), mean(upper)])
        d = crossed(matrix)
        d.update(task_seed_order=seeds, matrix=matrix, unknown_pairs_per_training_seed=unknown,
                 total_pairs_per_training_seed=len(ids),
                 all_planned_unknown_bounds=[mean(b[0] for b in bounds), mean(b[1] for b in bounds)])
        result['domains'][domain] = d
    out = root/'sft_crossed_bootstrap.json'
    out.write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# SFT效应的双向聚类探索分析', '',
        '在已完成串行面板上补充训练种子不确定性：同时重抽3个SFT训练种子与4个task seed。每次task抽样在全部训练种子间共享，保留共用Base的相关性；同任务的成本/角色/措辞不当独立样本。', '',
        '| 包装 | SFT−Base平均配对差pp | 双向bootstrap 95%区间 | 所有未知取最不利/有利值的全体差值范围pp |',
        '|---|---:|---:|---:|']
    for domain, d in result['domains'].items():
        lo, hi = d['crossed_bootstrap_95ci']; a, b = d['all_planned_unknown_bounds']
        lines.append(f"| {domain} | {100*d['difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] | [{100*a:.1f}, {100*b:.1f}] |")
    lines += ['', '未知上下界是固定面板的部分识别范围，不是抽样置信区间；其等权任务统计口径与完整决定上的等权seed配对差略有不同。',
        '该补充分析在看过结果后制定，仅用于描述稳健性。3×4个聚类很少，bootstrap不能替代更多独立训练/测试情境；不报告正式p值，不作等价检验或心理偏好结论。RL只有一个同条件训练种子，不适用此合并分析。']
    (root/'SFT_CROSSED_BOOTSTRAP.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    analyze(p.parse_args().root)
