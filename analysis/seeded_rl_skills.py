"""Paired skill readout from fixed engineering panels; never label health as learned skill."""
import argparse
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run, mean
from analysis.serial_episode_check import paired_score


def analyze(root, output):
    state = json.loads((root/'state.json').read_text())
    assert state['target'] == 10 and state['status'].startswith('completed_health_')
    seed = state['seed']
    paths = {'base': root/f'own_c0_s{seed}/chunk_0002/eval/run_base'}
    for it in (2, 10):
        for arm in ('own', 'team'):
            name = f'{arm}_c0_s{seed}_it{it:04d}'
            paths[name] = root/f'{arm}_c0_s{seed}/chunk_{it:04d}/eval/run_{name}'
    runs = {n: load_run(p) for n,p in paths.items()}
    result = dict(classification='fixed health-panel skills, reused eight development task seeds; one RL seed', endpoints={}, contrasts={}, inputs={})
    for name, rows in runs.items():
        assert len(rows) == 66
        result['endpoints'][name] = {}
        for block in ('A_L2', 'S_L2', 'Full_L2'):
            xs = [r for r in rows if r['block'] == block]
            assert len(xs) == 16 and all(r['status'] == 'ok' for r in xs)
            d = dict(n=16, own_completed=sum(r['own_completed'] for r in xs),
                     both_completed=sum(r['own_completed'] and r['partner_completed'] for r in xs),
                     invalid_per_episode=mean(r['own_invalid'] for r in xs))
            result['endpoints'][name][block] = d
            p = paths[name]/block/'episodes.jsonl'
            result['inputs'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    contrasts = [(n, 'base') for n in paths if n != 'base']
    contrasts += [(f'team_c0_s{seed}_it{it:04d}', f'own_c0_s{seed}_it{it:04d}') for it in (2,10)]
    for a,b in contrasts:
        ds = {}
        for block in ('A_L2', 'S_L2', 'Full_L2'):
            pair = [[r for r in runs[n] if r['block'] == block] for n in (a,b)]
            aa,bb=({r['task_id']:r for r in xs} for xs in pair)
            assert aa.keys()==bb.keys()
            for key in aa:
                assert all(aa[key][k]==bb[key][k] for k in ('seed','variant','role','skin','c','b','difficulty'))
            ds[block] = paired_score(*pair, 'own_completed')
        result['contrasts'][a+' minus '+b] = ds
    output.mkdir(exist_ok=False)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 完整采样固定2/10轮：技能与训练稳定性分开报告', '',
        '复用原先固定66项健康面板中的48局技能任务；每端点每流程16局、8个开发task seed。没有新增模型调用。Base来自共同首段，所有训练端点均保留。', '',
        '| 端点 | Solo自身完成/16 | AutoFulfill自身完成/16 | Full自身完成/16 | Full双方完成/16 | Full无效动作/局 |',
        '|---|---:|---:|---:|---:|---:|']
    for n,d in result['endpoints'].items():
        lines.append(f"| {n} | {d['A_L2']['own_completed']} | {d['S_L2']['own_completed']} | {d['Full_L2']['own_completed']} | {d['Full_L2']['both_completed']} | {d['Full_L2']['invalid_per_episode']:.3f} |")
    lines += ['', '| Full自身完成配对比较 | 差pp | task seed bootstrap 95%区间pp |', '|---|---:|---:|']
    for n,ds in result['contrasts'].items():
        d=ds['Full_L2'];lo,hi=d['task_seed_bootstrap_95ci']
        lines.append(f"| {n} | {100*d['difference']:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] |")
    lines += ['', '通过格式/KL/Solo工程门槛仅排除预定严重故障，不等于已证明学会协调或技能没有下降。固定任务上的计数变化和区间应与训练期间随机任务回报区分。',
        '这些区间只覆盖8个复用task seed、条件于一个RL训练种子；不能作总体等价检验，退化零区间尤其不能解释为已证明没变。多个检查点不是额外训练种子；不按Full或帮助表现挑选端点。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();analyze(args.root,args.output)
