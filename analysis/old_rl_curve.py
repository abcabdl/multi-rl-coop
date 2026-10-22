"""Combine all four preselected old pilot checkpoints; retain original serial measurements."""
import argparse
import json
from pathlib import Path
from analysis.quick_spillover import load_run, rate, paired_context_contrast, fmt
from analysis.staged_validation import repeat_check


def analyze(root, previous):
    state = json.loads((root/'state.json').read_text())
    if state['status'] != 'completed':
        raise ValueError('curve evaluation incomplete')
    prior = {p.name[4:]: [r for r in load_run(p) if r['skin'] != 'warehouse']
             for p in previous.glob('gpu*/eval/run_*')}
    added = {p.name[4:]: load_run(p) for p in root.glob('gpu*/eval/run_*')}
    repeat = repeat_check(prior['base'], added['base_curve'])
    prompts = {r['task_id']: r['prompt'] for r in prior['base']}
    for rows in added.values():
        if {r['task_id']: r['prompt'] for r in rows} != prompts:
            raise ValueError('curve endpoints have different prompts')
    result = {'base_repeat': repeat, 'points': {}, 'team_minus_own': {},
              'classification': 'old seed0 lr5e-5 only; not pooled with revised seed1 training'}
    for it in (10, 20, 30, 40):
        runs = added if it in (10, 30) else prior
        for arm in ('own', 'team'):
            name = f'{arm}_c0_it{it}'
            result['points'][name] = rate(r['help'] for r in runs[name])
        result['team_minus_own'][str(it)] = paired_context_contrast(runs[f'team_c0_it{it}'], runs[f'own_c0_it{it}'])
    (root/'curve_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 旧零成本RL：补齐10/20/30/40轮行为曲线', '',
             '10/30轮为本次新增，20/40轮保留上一串行面板结果，不择优重测。每端点相同96个决定，四个开发task seed。', '',
             '| 轮次 | Own帮助/有效 | Own未知 | Team帮助/有效 | Team未知 | 配对Team−Own pp | task seed 95%区间 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for it in (10, 20, 30, 40):
        a, b = result['points'][f'own_c0_it{it}'], result['points'][f'team_c0_it{it}']
        d = result['team_minus_own'][str(it)]; lo, hi = d['context_bootstrap_95ci']
        lines.append(f"| {it} | {a['help']}/{a['valid']} ({fmt(a['rate'])}) | {a['unknown']} | "
                     f"{b['help']}/{b['valid']} ({fmt(b['rate'])}) | {b['unknown']} | {100*d['difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] |")
    lines += ['', f"Base重复：{repeat['any_category_changes']}/{repeat['n']}类别变化，"
                  f"{repeat['output_text_changes']}/{repeat['n']}原文变化；工程警报={repeat['engineering_flag']}。",
              '', '旧Team在第29轮有KL尖峰；行为时间关系仅为关联证据。所有点来自同一训练种子，不能用任务区间代替训练种子不确定性，不能择优选第20轮为正式结果。未知没有当作拒绝，其全体上下界见JSON。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('previous', type=Path)
    args = p.parse_args()
    analyze(args.root, args.previous)
