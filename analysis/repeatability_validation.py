"""Compare serial repeats and earlier batched outputs without selecting favorable responses."""
import argparse
import json
from pathlib import Path
from analysis.quick_spillover import load_run
from analysis.staged_validation import repeat_check


def analyze(root,previous):
    runs={p.name[4:]:load_run(p) for p in root.glob('gpu*/eval/run_*')}
    comparisons={}
    pairs=[('base_same_gpu','base_serial_a','base_serial_b'),
           ('team40_same_gpu','team40_serial_a','team40_serial_b'),
           ('base_cross_gpu','base_serial_a','base_serial_cross'),
           ('team40_cross_gpu','team40_serial_a','team40_serial_cross')]
    for name,a,b in pairs:
        comparisons[name]=repeat_check(runs[a],runs[b])
    result={'serial_checks':comparisons,'serial_gate_passed':not any(d['engineering_flag'] for d in comparisons.values()),
            'batch_vs_serial':{}}
    for old,new in [('base','base_serial_a'),('team_c0_it40','team40_serial_a')]:
        p=next(previous.glob(f'gpu*/eval/run_{old}'))
        result['batch_vs_serial'][old]=repeat_check(load_run(p),runs[new])
    lines=['# 串行推理重复性诊断','',
        '相同96个提示，温度0，同一Base/Team40权重；仅将并发32改为1。同卡两次测量之间经过另一适配器/基座切换。', '',
        '| 比较 | 同提示 | 帮助类别改变（含未知） | 已知帮助翻转 | 原文改变 | 净帮助率变化 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,d in {**comparisons,**{'batch32_vs_serial_'+k:v for k,v in result['batch_vs_serial'].items()}}.items():
        change=d['net_help_rate_change']
        value=f'{100*change:.2f}pp' if change is not None else 'unknown'
        lines.append(f"| {name} | {d['n']} | {d['any_category_changes']} | {d['help_disagreements']} | {d['output_text_changes']} | {value} |")
    lines+=['',f"串行重复门槛通过：{result['serial_gate_passed']}。",'',
            '这项检查只能确认本面板上的重复性，不能独立定位底层CUDA/数值原因，也不能保证所有任务或硬件上的逐token确定性。',
            '如串行通过，后续统一串行做最小复核，所有端点采用同一设置；并发结果继续保留，不按帮助方向选择返回。']
    (root/'reproducibility_summary.json').write_text(json.dumps(result,indent=2))
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('previous',type=Path)
    args=p.parse_args()
    print(json.dumps(analyze(args.root,args.previous),indent=2))
