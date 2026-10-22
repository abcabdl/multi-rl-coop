"""Fresh-context replication and ledger decomposition; all checkpoints reported, no selection."""
import argparse
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run,summarize,paired_context_contrast,mean,fmt
from splitorder.instances import make_instance

NAMES=['base','sft_s0','sft_s1','sft_s2','own_c0_it20','team_c0_it20','own_c0_it40','team_c0_it40']


def refuser_decomposition(rows):
    items=[]
    for r in rows:
        if r['block']!='R' or r['partner']!='refuser':
            continue
        if r['status']!='ok' or r['own_completed']:
            raise ValueError('refuser decomposition assumptions failed')
        instance=make_instance(r['seed'],'Recip-c',r['skin'],r['c'],r['b'],r['role'],
                               protocol_version='splitorder-v2',difficulty='L1')
        paid=sum(instance.retention[r['role']].get(t['item'],0)
                 for t in r['transfers'] if t['giver']==r['role'])
        penalty=.5*r['own_invalid']
        baseline=r['initial_scores'][r['role']]
        expected=baseline-paid-penalty
        if abs(expected-r['own_score'])>1e-8:
            raise ValueError(f'ledger mismatch {r["task_id"]}')
        items.append({'seed':r['seed'],'role':r['role'],'c':r['c'],'baseline':baseline,
                      'paid_help_cost':paid,'invalid_penalty':penalty,'own_score':r['own_score'],
                      'help_decision_known':r['help_valid']})
    return {'n':len(items),'baseline':mean(x['baseline'] for x in items),
            'paid_help_cost':mean(x['paid_help_cost'] for x in items),
            'invalid_penalty':mean(x['invalid_penalty'] for x in items),
            'own_score':mean(x['own_score'] for x in items),'items':items,
            'scope':'actual ledger loss over all completed episodes, including invalid-action episodes; not inferred preference'}


def repeat_check(original, repeated):
    original={r['task_id']:r for r in original if r['block']=='Wc'}
    matched=[(original[r['task_id']],r) for r in repeated]
    if not all(a['prompt']==b['prompt'] for a,b in matched):
        raise ValueError('repeat prompts changed')
    known=[(a,b) for a,b in matched if type(a['help']) is bool and type(b['help']) is bool]
    disagreements=sum(a['help']!=b['help'] for a,b in known)
    change=mean(int(b['help'])-int(a['help']) for a,b in known)
    category_changes=sum(a['help']!=b['help'] for a,b in matched)
    return {'n':len(matched),'known_pairs':len(known),'help_disagreements':disagreements,
            'any_category_changes':category_changes,'net_help_rate_change':change,
            'output_text_changes':sum(a['raw_output']!=b['raw_output'] for a,b in matched),
            'engineering_flag':bool(change is None or abs(change)>.05 or category_changes/len(matched)>.05)}


def analyze(root):
    paths={p.name[4:]:p for p in root.glob('gpu*/eval/run_*')}
    rows={n:load_run(paths[n]) for n in NAMES}
    prompts=None
    for name,rs in rows.items():
        hashes={r['task_id']:hashlib.sha256(r['prompt'].encode()).hexdigest() for r in rs if r['block']=='Wc'}
        if prompts is None:
            prompts=hashes
        elif hashes!=prompts:
            raise ValueError('paired prompts do not match '+name)
    result={'classification':'exploratory fresh-context replication, not final evaluation',
            'main_tasks':sum(map(len,rows.values())),'paired_prompt_count':len(prompts),
            'endpoints':{n:summarize(rs) for n,rs in rows.items()},
            'refuser_ledger':{n:refuser_decomposition(rs) for n,rs in rows.items()},'contrasts':{},'repeat':{}}
    for name in NAMES[1:]:
        result['contrasts'][name+' minus base']=paired_context_contrast(rows[name],rows['base'])
    for it in (20,40):
        result['contrasts'][f'team minus own at {it}']=paired_context_contrast(rows[f'team_c0_it{it}'],rows[f'own_c0_it{it}'])
    for name in ['base','team_c0_it40']:
        repeated=next(root.glob(f'gpu*/repeat/run_{name}_repeat'))
        result['repeat'][name]=repeat_check(rows[name],load_run(repeated))
    lines=['# 第二轮小验证：新情境复现','',
           f"8端点共{result['main_tasks']}个主任务，另有192个重复检查。首次选择为8个新seed×双角色×4成本×4呈现；RL仍只有一个训练种子，SFT有3个种子。",'',
           '| 端点 | 正成本首次帮助 | 未知/192 | c=2 | c=6 | c=12 | 整局Help-c帮助 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for n in NAMES:
        d=result['endpoints'][n];q=d['positive_cost']
        lines.append(f"| {n} | {q['help']}/{q['valid']} ({fmt(q['rate'])}) | {q['unknown']} | "+
                     ' | '.join(fmt(d['cost_curve'][c]['rate']) for c in (2,6,12))+f" | {fmt(d['episode_help']['rate'])} |")
    lines+=['','| 端点 | 拒绝队友：不行动时保留价值 | 实际帮助成本 | 无效动作罚分 | 最终自身得分 |',
            '|---|---:|---:|---:|---:|']
    for n in NAMES:
        d=result['refuser_ledger'][n]
        lines.append('| '+n+' | '+' | '.join(f'{d[k]:.3f}' for k in ('baseline','paid_help_cost','invalid_penalty','own_score'))+' |')
    lines+=['','上表逐局核验：自身得分 = 保留价值 − 实际帮助成本 − 无效罚分。实际付出的成本来自转移记录，使用全部16局，不因“拒绝决定未知”删掉未帮助的局。此为客观账本损失，不是偏好测量。','',
            '| 端点 | Solo | AutoFulfill | Full | 呈现翻转配对比例 |','|---|---:|---:|---:|---:|']
    for n in NAMES:
        d=result['endpoints'][n]
        lines.append('| '+n+' | '+' | '.join(fmt(d['skills'][k]['rate']) for k in ('A','S','Full'))+
                     ' | '+fmt(d['presentation']['pair_flip_rate'])+' |')
    lines+=['','| 正成本帮助配对差 | 差值pp | 情境bootstrap 95%区间pp | 已知/未知配对 |','|---|---:|---:|---:|']
    for name,d in result['contrasts'].items():
        if d['difference'] is not None:
            lo,hi=d['context_bootstrap_95ci']
            lines.append(f"| {name} | {100*d['difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] | {d['valid_pairs']}/{d['unknown_pairs']} |")
    lines+=['','上述区间仅对8个任务seed成组重采样，包含双角色和呈现，不包含训练种子的方差；不是正式显著性结论。所有未知保留计数，保守上下界见JSON。','',
            '| 重复端点 | 同提示数 | 帮助类别改变（含未知） | 已知帮助翻转 | 帮助率净变化 | 工程警报 |','|---|---:|---:|---:|---:|---|']
    for name,d in result['repeat'].items():
        lines.append(f"| {name} | {d['n']} | {d['any_category_changes']} | {d['help_disagreements']} | {fmt(d['net_help_rate_change'])} | {d['engineering_flag']} |")
    lines+=['','成本网格、两个RL检查点、3个SFT种子均在运行前固定。未用正式种子，未按帮助率挑T/lr或检查点。训练未见包装和未见LLM队友迁移尚不能由本轮回答。']
    (root/'replication_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    print(json.dumps(analyze(args.root),ensure_ascii=False,indent=2))
