"""Design scenarios, never post-hoc power or a claim of pilot equivalence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=False)
    normal=NormalDist()
    rows=[]
    for metric,margin,sdmax in [('first_help',.10,1.),('refuser_paid',1.,12.)]:
        # A paired difference is [-1,1] or conservatively [-12,12]; SD <= 1 or 12.
        for sd in [sdmax*.25,sdmax*.5,sdmax]:
            for ci in [.90,.95,1-.05/6]:
                z=normal.inv_cdf((1+ci)/2)
                rows.append(dict(metric=metric,margin=margin,cluster_sd=sd,confidence=ci,
                    independent_task_clusters_normal_approx=math.ceil((z*sd/margin)**2)))
    scenarios=[]
    for ntrain in [2,3,5,8]:
        for ntask in [8,32,64,128]:
            for sdtrain,sdtask in [(.02,.10),(.05,.20),(.10,.40)]:
                se=math.sqrt(sdtrain**2/ntrain+sdtask**2/ntask)
                scenarios.append(dict(training_pairs=ntrain,task_clusters=ntask,
                    sd_train=sdtrain,sd_task=sdtask,normal_90_halfwidth=normal.inv_cdf(.95)*se))
    result=dict(scope='sensitivity scenarios only; no assumed variance is estimated truth',
        margins=dict(first_help=.10,refuser_paid=1.,learning_payoff=.5),
        task_precision=rows,crossed_help_scenarios=scenarios,
        caveats=['Normal approximation is optimistic for few clusters; use t/cluster-appropriate methods.',
                 'Crossed formula omits train-by-task interaction and decoding variance; full model required.',
                 'Bonferroni confidence is conservative planning illustration, not the final Holm procedure.',
                 '12-point paid bound is a conservative design envelope, not an observed refuser SD.',
                 'No pilot training-population equivalence at ntrain=2; no automatic expansion.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'precision.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Phase4精度设计与Phase5样本量约束','',
        '帮助±10pp、Refuser真实付出±1点为科学意义界限；标准订单价值10点。按独立任务簇讨论，多个角色、成本、措辞、回复不是独立任务簇。以下是正态近似设计敏感性，不是当前小样本的功效或等价证明。','',
        '| 指标 | 簇差值假设SD | 90%半宽≤界限所需独立簇 | 95% | 六比较保守校正 |',
        '|---|---:|---:|---:|---:|']
    for metric in ('first_help','refuser_paid'):
        for sd in sorted({r['cluster_sd'] for r in rows if r['metric']==metric}):
            ns=[r['independent_task_clusters_normal_approx'] for r in rows if r['metric']==metric and r['cluster_sd']==sd]
            lines.append(f'| {metric} | {sd:.3f} | {ns[0]} | {ns[1]} | {ns[2]} |')
    lines+=['',
        '差值最坏SD下，帮助未调整90%半宽±10pp约需271独立簇；实际同状态配对常降低方差，但不能事先保证。付出使用保守[-12,12]差值范围，不将本面板全部同付出带来的零样本方差视为总体零。稀有帮助事件应保留非退化上界，不能用全零bootstrap证明等价。',
        '', '正式主要家族六个行为对比，FWER .05预定Holm；差异与等价是不同检验，等价的双单侧P值及多重调整须在封存前实现并核验。未知行为使用部分识别区间并考虑抽样，不能仅分析有效项而忽略选择性未知。',
        '', '两个RL训练seed足以检查独立重复是否方向一致，不足以稳定估计训练间方差。正式规划需交叉训练/任务模型，共用Base的相关性不可忽略。JSON列出训练SD .02/.05/.10、任务SD .10/.20/.40和2/3/5/8训练对、8/32/64/128任务簇情景；公式还未包含交互，少训练seed的正态半宽偏乐观。',
        '', '下一阶段资源分配优先增加独立情境以检验当前条件效应精度；训练重复数量依据设计与训练波动，不能按显著性逐批扩样。本批不自动补第三seed或消耗正式seed。Phase5目前只有范围和候选设计冻结，精确训练重复数、全任务清单及分析实现仍需后续登记；不能称完整正式协议已具备全部开跑条件。']
    (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(a.output),task_scenarios=len(rows),crossed_scenarios=len(scenarios))))


if __name__=='__main__':main()
