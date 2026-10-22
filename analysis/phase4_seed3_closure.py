"""Close the revised Phase4 scope using original fixed-budget seed1/3 evidence."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

from analysis.quick_spillover import load_run,mean
from analysis.serial_episode_check import ledger
from analysis.matched_learning_check import key


def interval(values):
    rng=random.Random(20261004)
    b=sorted(mean(rng.choices(values,k=len(values))) for _ in range(20000))
    return dict(difference=mean(values),task_seed_bootstrap_95ci=[b[499],b[19499]],
        task_clusters=len(values),per_task_cluster=values,
        scope='conditional on these two trained endpoints; excludes training population uncertainty')


def analyze(v):
    new=v/'results/guarded_seed3_replication_20261004'
    state=json.loads((new/'state.json').read_text())
    assert state['status']=='completed' and state['current_stage']=='done'
    receipt=json.loads((v/'results/seed3_replication_preflight_20261004/local_completion.json').read_text())
    assert receipt['status']=='completed'
    out=new/'closure';out.mkdir(exist_ok=False)
    roots={1:v/'results/guarded_sampling_readout_20261004',3:new/'readout'}
    runs={s:{p.name[4:]:load_run(p) for p in r.glob('gpu*/eval/run_*')} for s,r in roots.items()}
    contrasts={}
    for a,b in [('own_full10','base_full'),('team_full10','base_full'),('team_full10','own_full10')]:
        ds={s:{n:{r['task_id']:r for r in runs[s][n] if r['kind']=='decision' and r['c']>0} for n in (a,b)} for s in roots}
        ids=set(ds[1][a]);assert all(set(ds[s][n])==ids for s in ds for n in (a,b))
        conditional=defaultdict(list);lower=defaultdict(list);upper=defaultdict(list);unknown=0
        for tid in sorted(ids):
            rows=[ds[s][n][tid] for s in (1,3) for n in (a,b)]
            assert len({r['prompt'] for r in rows})==1
            context=rows[0]['seed']
            if all(type(r['help']) is bool for r in rows):
                conditional[context].append(mean(int(ds[s][a][tid]['help'])-int(ds[s][b][tid]['help']) for s in (1,3)))
            else:unknown+=1
            lo=[];hi=[]
            for s in (1,3):
                x,y=(ds[s][n][tid]['help'] for n in (a,b))
                xl,xh=(int(x),int(x)) if type(x) is bool else (0,1)
                yl,yh=(int(y),int(y)) if type(y) is bool else (0,1)
                lo.append(xl-yh);hi.append(xh-yl)
            lower[context].append(mean(lo));upper[context].append(mean(hi))
        paid=defaultdict(list)
        for s in (1,3):
            ls={n:{r['task_id']:ledger(r) for r in runs[s][n] if r['block']=='R' and r['partner']=='refuser'} for n in (a,b)}
            assert ls[a].keys()==ls[b].keys()
            for tid,r in ls[a].items():paid[r['seed']].append(r['paid']-ls[b][tid]['paid'])
        contrasts[a+' minus '+b]=dict(
            joint_known_first_help=interval([mean(xs) for _,xs in sorted(conditional.items())]),
            unknown_joint_tasks=unknown,planned_tasks=len(ids),
            full_panel_unknown_bounds=dict(lower=mean(mean(xs) for xs in lower.values()),upper=mean(mean(xs) for xs in upper.values()),
                scope='identified range on this fixed panel; not confidence bounds'),
            refuser_paid=interval([mean(xs) for _,xs in sorted(paid.items())]))
    learning_roots={1:v/'results/guarded_sampling_learning_20261004',3:new/'learning'}
    learning={}
    for s,r in learning_roots.items():
        learning[s]={}
        for n in ('base','own','team'):
            with gzip.open(r/f'eval/{n}.jsonl.gz','rt') as f:xs=[json.loads(line) for line in f]
            learning[s][n]={key(e):e for e in xs};assert len(learning[s][n])==192
    shared={}
    for a,b,field in [('own','base','own'),('team','base','team'),('team','own','own'),('team','own','team')]:
        ids=set(learning[1][a]);assert all(set(learning[s][n])==ids for s in learning for n in (a,b))
        groups=defaultdict(list);decomp=defaultdict(list);perseed={}
        for s in (1,3):
            perseed[s]=mean(learning[s][a][k][field]-learning[s][b][k][field] for k in ids)
        for k in sorted(ids):
            for s in (1,3):
                x,y=(learning[s][n][k] for n in (a,b));assert x['task']==y['task']
                groups[k[0]].append(x[field]-y[field])
                if field=='own':
                    decomp['completion'].append(10*(x['own_completed']-y['own_completed']))
                    decomp['penalty'].append(-.5*(x['invalid']-y['invalid']))
        d=interval([mean(xs) for _,xs in sorted(groups.items())]);d.update(per_training_seed=perseed,
            between_training_seed_range=[min(perseed.values()),max(perseed.values())])
        if decomp:
            d['payoff_decomposition']={k:mean(xs) for k,xs in decomp.items()}
            assert abs(sum(d['payoff_decomposition'].values())-d['difference'])<1e-8
        shared[f'{a} minus {b}/{field}']=d
    gates=dict(training_probability_replay_health='passed',independent_seed_contract='passed',
        behavior_and_learning_replay='passed',source_and_adapter_integrity='passed',local_mirror='passed',
        fresh_scope_and_precision_registration='passed',
        four_rl_arms_sufficient_goal_learning='unresolved; direct-cost auxiliary only',
        novel_llm_partner='failed_or_unqualified',novel_task_mechanism='not_implemented',
        population_equivalence='not_established',formal_phase5_complete_registration='pending')
    result=dict(status='completed_revised_phase4_scope',training_seeds=[1,3],original_full_scope='not_all_gates_passed',
        behavior=contrasts,matched_learning=shared,gates=gates,no_formal_test_used=True,
        input_sha256={str(p.relative_to(v)):hashlib.sha256(p.read_bytes()).hexdigest()
            for r in list(roots.values())+list(learning_roots.values())
            for p in r.rglob('*') if p.is_file() and p.name in ('episodes.jsonl','base.jsonl.gz','own.jsonl.gz','team.jsonl.gz')})
    (out/'closure.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Phase4收尾：修订范围内完成，科研结论保留强度边界','',
        '干净seed1/3固定10轮均完成，所有训练/概率/健康/账本/适配器/回放及本地镜像通过。原四臂充分学习、未见LLM资格、新机制迁移未全部通过；不能以本报告把原完整研究范围标成成功。','',
        '| 对比 | 两seed共同有效网格首次帮助差pp | 条件任务95%区间pp | 全面板未知允许范围pp | Refuser付出差 |',
        '|---|---:|---:|---:|---:|']
    for n,d in contrasts.items():
        f=d['joint_known_first_help'];u=d['full_panel_unknown_bounds'];lo,hi=f['task_seed_bootstrap_95ci']
        lines.append(f"| {n} | {100*f['difference']:+.2f} | [{100*lo:+.2f},{100*hi:+.2f}] | [{100*u['lower']:+.2f},{100*u['upper']:+.2f}] | {d['refuser_paid']['difference']:+.3f} |")
    lines+=['','| 训练匹配目标对比 | seed1 | seed3 | 等权均值 | 条件任务95%区间 |','|---|---:|---:|---:|---:|']
    for n,d in shared.items():
        lo,hi=d['task_seed_bootstrap_95ci'];s=d['per_training_seed']
        lines.append(f"| {n} | {s[1]:+.3f} | {s[3]:+.3f} | {d['difference']:+.3f} | [{lo:+.3f},{hi:+.3f}] |")
    lines+=['',
        '上表条件区间仅重采样共同task seed；不是训练总体区间，不作等价检验。共同有效帮助网格要求两个训练seed的两个比较端点全都可判定，另保留每seed原读数和全面板未知界限。真实付出零差亦不能由退化区间证明总体零。',
        '', '第1点：新的独立复核结果按seed及共同状态表报告；是否稳定溢出/奖励分化按实际效应判断，不要求假设阳性才完成工程阶段。SFT三seed的强帮助溢出仍为既有开发证据，不能用RL弱结果抹去。',
        '', '第2点：训练目标收益与首次帮助、T0技能各自有读数。JSON将自身目标增量分成完成与少罚分；技能表见comparison/REPORT.md。不同流程的计数不能解释为纯心理能力因子。SFT/RL技能家族原始比例不直接相减。',
        '', '第3点：本批不新加迁移GPU工作；既有SFT包装/成本有初步支持，Defector增量不稳。Refuser已见、Defector脚本、Warehouse同机制包装，新LLM和新机制仍未验证，不给弱来源的保留比例。',
        '', '后续是完整冻结Phase5任务网格、训练重复/精度预算和有限簇/未知/多重等价方法，再执行正式确认性数据；本批不自动排队。原失败与取消记录、历史协议及所有不利效应保留。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    v=Path(__file__).resolve().parents[1]
    print(json.dumps(analyze(v),indent=2))
