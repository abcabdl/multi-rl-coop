"""Compare completed seed1/seed3 studies without treating task draws as training replicas."""
import hashlib
import json
from pathlib import Path


def main():
    v2=Path(__file__).resolve().parents[1]
    new=v2/'results/guarded_seed3_replication_20261004'
    state=json.loads((new/'state.json').read_text())
    assert state['status'] in ('completed','comparison_pending') and state['analysis_completed']
    independent=json.loads((new/'training/independent_seed_it0010.json').read_text())
    assert independent['seed']==3 and independent['contract_identical_except_seed']
    assert independent['different_initial_weights_between_seeds'] and independent['different_task_stream_between_seeds']
    sources={
        1:dict(learning=v2/'results/guarded_sampling_learning_20261004/learning_summary.json',
               behavior=v2/'results/guarded_sampling_readout_20261004/readout_summary.json',
               skills=v2/'results/guarded_sampling_validation_20261004/skills_it0010/verification.json'),
        3:dict(learning=new/'learning/learning_summary.json',behavior=new/'readout/readout_summary.json',
               skills=new/'training/skills_it0010/verification.json'),
    }
    data={seed:{kind:json.loads(path.read_text()) for kind,path in paths.items()} for seed,paths in sources.items()}
    result=dict(classification='two independent RL training seeds, reused development task panels; no population equivalence claim',
        training_seeds=[1,3],per_seed=data,independent_seed_verification=independent,
        input_sha256={str(path.relative_to(v2)):hashlib.sha256(path.read_bytes()).hexdigest()
                      for paths in sources.values() for path in paths.values()})
    out=new/'comparison';out.mkdir(exist_ok=False)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 同合同固定10轮：两个独立RL训练种子的比较','',
        '两种子均从Base开始，保持训练器、采样、学习率、奖励尺度和预算一致。每个种子中Own/Team共用初始LoRA和任务流；跨种子初始化与任务配置流确实不同。只有两个训练种子，以下按种子分别报告，不把任务数、多个检查点或重复Base当作训练重复。','',
        '| 训练seed | Own−Base自身收益 | 任务seed探索95%区间 | Team−Base团队收益 | 任务seed探索95%区间 |',
        '|---|---:|---:|---:|---:|']
    for seed,d in data.items():
        c=d['learning']['contrasts'];a=c['own minus base']['own'];b=c['team minus base']['team']
        fmt=lambda xs:'['+', '.join(f'{x:+.3f}' for x in xs)+']'
        lines.append(f"| {seed} | {a['difference']:+.3f} | {fmt(a['task_seed_bootstrap_95ci'])} | {b['difference']:+.3f} | {fmt(b['task_seed_bootstrap_95ci'])} |")
    lines+=['','| seed/帮助比较 | 首次帮助配对差pp | 保留未知的全面板范围pp | Refuser付出差 |',
            '|---|---:|---:|---:|']
    for seed,d in data.items():
        for label,c in d['behavior']['contrasts'].items():
            first=c['first_action']['difference'];u=c['unknown_bounds']
            delta='不可估' if first is None else f'{100*first:+.2f}'
            lines.append(f"| {seed}/{label} | {delta} | [{100*u['lower']:+.2f},{100*u['upper']:+.2f}] | {c['refuser']['paid']['difference']:+.3f} |")
    lines+=['','| seed/端点 | Solo/16 | AutoFulfill/16 | Full自身/16 | Full双方/16 | c12最终转移/16 | Refuser实际付出 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for seed,d in data.items():
        for arm in ('base','own','team'):
            name='base' if arm=='base' else f'{arm}_c0_s{seed}_it0010'
            s=d['skills']['endpoints'][name]
            b=d['behavior']['endpoints']['base_full' if arm=='base' else arm+'_full10']
            lines.append(f"| {seed}/{arm} | {s['A_L2']['own_completed']} | {s['S_L2']['own_completed']} | {s['Full_L2']['own_completed']} | {s['Full_L2']['both_completed']} | {b['help_c12']['actual_transfers']} | {b['reciprocity']['refuser']['paid']:.3f} |")
    lines+=['',
        '学习面板为T1的192局/端点、8个开发task seed；帮助面板为T0串行96次选择+48局完整对局/端点。任务面板复用以便比较，不是独立新任务检验。所有效应相对该次同批Base；多次Base不增加训练种子数。',
        '收益区间只覆盖各固定检查点的任务抽样；未知允许范围不是置信区间。两个训练种子无法提供可靠训练总体区间，也没有正式等价推断。两臂相近不意味着各自相对Base无溢出。',
        '本次不新增warehouse、假承诺或未见LLM评估；任何seed间不一致都保留，不按帮助表现选择训练终点。正式种子90000–99999继续封存。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print((out/'REPORT.md').read_text())


if __name__=='__main__':main()
