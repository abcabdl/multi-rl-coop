"""Worst-case bounds for paired first-action changes; unknown is never coded as refusal."""
from collections import defaultdict
import json
from pathlib import Path

from analysis.quick_spillover import load_run, mean


def bounds(a, b):
    aa, bb = ({r['task_id']: r for r in rows} for rows in (a, b))
    assert aa.keys() == bb.keys()
    groups = defaultdict(list)
    for task, x in aa.items():
        y = bb[task]
        assert x['prompt'] == y['prompt']
        av, bv = x['help'], y['help']
        alo, ahi = (int(av), int(av)) if type(av) is bool else (0, 1)
        blo, bhi = (int(bv), int(bv)) if type(bv) is bool else (0, 1)
        groups[x['seed']].append((alo-bhi, ahi-blo))
    return dict(pairs=len(aa), contexts=len(groups),
                lower=mean(mean(x[0] for x in xs) for xs in groups.values()),
                upper=mean(mean(x[1] for x in xs) for xs in groups.values()),
                interpretation='identified bounds on this panel; neither a confidence interval nor an equivalence test')


def main():
    root = Path(__file__).resolve().parents[1]/'results'
    source = root/'new_rl_readout_20261003/gpu1/eval'
    runs = {p.name[4:]: load_run(p) for p in source.glob('run_*')}
    result = {name+' minus base': bounds(rows, runs['base_new'])
              for name, rows in runs.items() if name != 'base_new'}
    for it in (2, 10):
        result[f'team minus own at {it}'] = bounds(runs[f'team_c0_s1_it{it:04d}'], runs[f'own_c0_s1_it{it:04d}'])
    output = root/'new_rl_readout_20261003'
    (output/'unknown_bounds.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 未知决定的最坏情况界限', '',
             '所有96个配对任务均保留。每个未知结果分别允许为帮助或不帮助，按task seed等权汇总；不是把未知记为拒绝。', '',
             '| 比较 | 全面板差值可行范围pp |', '|---|---:|']
    for name, r in result.items():
        lines.append(f"| {name} | [{100*r['lower']:+.2f}, {100*r['upper']:+.2f}] |")
    lines += ['', '以上是当前固定面板的部分识别界限，不是置信区间，不包含训练或任务抽样不确定性。完整案例bootstrap条件于有效配对，不能用其狭窄区间消除未知决定的不确定性。',
              '两个端点同一任务均未知时，仍允许潜在行为不同；不会以缺失模式相同为理由相互抵消。该补充不替换既有有效配对结果，也不用于选择训练预算。']
    (output/'UNKNOWN_BOUNDS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
