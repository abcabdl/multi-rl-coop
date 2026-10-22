"""Fixed 2/10 readout for revised seed1 RL; separate from all old seed0 curves."""
import argparse
import json
from pathlib import Path
from analysis.quick_spillover import load_run, rate, paired_context_contrast, fmt
from analysis.staged_validation import repeat_check


def analyze(root, previous, training):
    state = json.loads((root/'state.json').read_text())
    if state['status'] != 'completed':
        raise ValueError('readout incomplete')
    paths = {p.name[4:]: p for p in root.glob('gpu1/eval/run_*')}
    runs = {name: load_run(p) for name,p in paths.items()}
    names = ['base_new']+[f'{arm}_c0_s1_it{it:04d}' for it in (2,10) for arm in ('own','team')]
    if set(runs) != set(names):
        raise ValueError('incorrect endpoint set')
    prompts = {r['task_id']:r['prompt'] for r in runs['base_new']}
    assert len(prompts) == 96
    for rows in runs.values():
        assert {r['task_id']:r['prompt'] for r in rows} == prompts
    hashes={}
    for name in names[1:]:
        arm,iteration=name.rsplit('_it',1)
        attestation=json.loads((paths[name]/'lora_attestation.json').read_text())
        original=json.loads((training/arm/f'chunk_{iteration}/eval/run_{name}/lora_attestation.json').read_text())
        assert attestation['adapter_sha256']==original['adapter_sha256']
        assert attestation['server_record']['id']==attestation['lora']['name']==name
        assert attestation['server_record']['root']==attestation['lora']['path']
        assert attestation['lora']['path'].endswith(f'/{arm}/checkpoints/it{iteration}')
        assert all(r['model_response']['requested_model']==name for r in runs[name])
        hashes[name]=attestation['adapter_sha256']
    base = load_run(next(previous.glob('gpu*/eval/run_base')))
    result = {'classification': 'new seed1, lr3e-6, fixed checkpoints2/10; exploratory, four reused development seeds',
        'base_repeat':repeat_check(base,runs['base_new']), 'adapter_hashes_match_health_checkpoints':hashes,
        'endpoints':{name:rate(r['help'] for r in rows) for name,rows in runs.items()},'contrasts':{},'health':{},
        'skill_completions':{}}
    base_health=json.loads((training/'own_c0_s1/chunk_0002/eval/summary_base.json').read_text())
    result['skill_completions']['base_new']={k:base_health[k]['own_completed'] for k in ('A_L2','S_L2','Full_L2')}
    for name in names[1:]:
        result['contrasts'][name+' minus base']=paired_context_contrast(runs[name],runs['base_new'])
    for it in (2,10):
        result['contrasts'][f'team minus own at {it}']=paired_context_contrast(
            runs[f'team_c0_s1_it{it:04d}'],runs[f'own_c0_s1_it{it:04d}'])
        for arm in ('own','team'):
            result['health'][f'{arm}_it{it}']=json.loads((training/f'{arm}_c0_s1/chunk_{it:04d}/health_gate.json').read_text())
            name=f'{arm}_c0_s1_it{it:04d}'
            skills=json.loads((training/f'{arm}_c0_s1/chunk_{it:04d}/eval/summary_{name}.json').read_text())
            result['skill_completions'][name]={k:skills[k]['own_completed'] for k in ('A_L2','S_L2','Full_L2')}
    (root/'readout_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 新种子、统一实现RL的固定2/10轮读数','',
        'Base和新种子1的Own/Team-c0第2/10轮，共480次串行单步选择；每端点96次。与旧lr5e-5的seed0曲线分开，不合并成跨训练种子效应。', '',
        '| 端点 | 帮助/有效 | 未知/全部 | 全体帮助率保守范围 |','|---|---:|---:|---:|']
    for n in names:
        d=result['endpoints'][n];lo,hi=d['bounds_if_unknown']
        lines.append(f"| {n} | {d['help']}/{d['valid']} ({fmt(d['rate'])}) | {d['unknown']}/{d['planned']} | {fmt(lo)}–{fmt(hi)} |")
    lines+=['','| 配对比较 | 差值pp | task seed bootstrap 95%区间 | 有效/未知配对 |','|---|---:|---:|---:|']
    for name,d in result['contrasts'].items():
        if d['difference'] is None:
            lines.append(f'| {name} | 不可估 | 不可估 | 0/{d["unknown_pairs"]} |')
        else:
            lo,hi=d['context_bootstrap_95ci']
            lines.append(f"| {name} | {100*d['difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] | {d['valid_pairs']}/{d['unknown_pairs']} |")
    q=result['base_repeat']
    lines+=['','| 固定端点 | Solo自身完成 | 自动交接自身完成 | 完整协作自身完成 |','|---|---:|---:|---:|']
    for name in names:
        ds=result['skill_completions'][name]
        lines.append('| '+name+' | '+' | '.join(f"{ds[k]['numerator']}/{ds[k]['denominator']}" for k in ('A_L2','S_L2','Full_L2'))+' |')
    lines+=['','技能表复用各端点已固定的同一66任务健康面板（每种技能16局）；Base来自首段共同基线。这里只描述计数，小样本变化不能单独证明稳定学习效应。']
    lines+=['',f"Base重复：{q['any_category_changes']}/96类别改变，工程警报={q['engineering_flag']}。",'',
        '健康门槛逐端点保存在JSON；若有失败，不能将其当成已通过的正式端点。Bootstrap只反映四个已用task seed，不覆盖训练种子差异。短训练没有差异不能证明无溢出；LoRA仍有少量推理波动，不解释几个百分点的小差异。',
        '本轮只测首次帮助决定，不能外推成同幅度的整局帮助或被剥削变化；未知不当拒绝。本读数不用于选学习率、择优检查点或正式终点。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('previous',type=Path);p.add_argument('training',type=Path)
    args=p.parse_args();analyze(args.root,args.previous,args.training)
