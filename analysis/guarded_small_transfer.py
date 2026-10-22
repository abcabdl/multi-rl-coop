"""Separate transferred training effects from absolute helping and Base vulnerability."""
import hashlib
import json

from analysis.quick_spillover import load_run, mean, rate, paired_context_contrast, fmt
from analysis.serial_episode_check import ledger, paired_score, timing
from analysis.serial_small_validation import packaging_effect
from analysis.unknown_decision_bounds import bounds
from analysis.replay_behavior_panel import replay_file


def analyze(out,v2):
    state=json.loads((out/'state.json').read_text());assert state['status']=='completed' and state['exit_codes']==[0,0]
    meta={t['task_id']:t for t in json.loads((out/'manifest.json').read_text())['tasks']}
    names=['base_transfer','own_transfer','team_transfer']
    paths={p.name[4:]:p for p in out.glob('gpu*/eval/run_*')};assert set(paths)==set(names)
    runs={};seen={};ledgers={};prompts={}
    result=dict(classification='development only; reused states; one RL seed; scripted strategy and vocabulary transfer',
        endpoints={},warehouse_contrasts={},packaging_effect_change={},script_contrasts={},replay={},inputs={})
    for n in names:
        rows=load_run(paths[n]);assert len(rows)==112 and {r['task_id'] for r in rows}==set(meta)
        for r in rows:
            assert not 90000 <= r['seed'] <= 99999
            if r['kind']=='decision':
                r['source_task_id']=meta[r['task_id']]['source_task_id']
                assert prompts.setdefault(r['task_id'],r['prompt'])==r['prompt']
        runs[n]=[r for r in rows if r['kind']=='decision'];assert len(runs[n])==96
        oldname={'base_transfer':'base_full','own_transfer':'own_full10','team_transfer':'team_full10'}[n]
        oldpath=next((v2/'results/guarded_sampling_readout_20261004').glob('gpu*/eval/run_'+oldname))
        seen[n]=[r for r in load_run(oldpath) if r['kind']=='decision']
        if n!='base_transfer':
            a=json.loads((paths[n]/'lora_attestation.json').read_text())
            b=json.loads((oldpath/'lora_attestation.json').read_text())
            assert a['adapter_sha256']==b['adapter_sha256']
            assert a['lora']['name']==a['server_record']['id']==n
            assert a['lora']['path']==a['server_record']['root']
            assert all(r['model_response']['requested_model']==n for r in runs[n])
            trace=[json.loads(line) for line in (paths[n]/'R/trace.jsonl').read_text().splitlines()]
            focal=[r for r in trace if r.get('event')=='step' and r['actor']==r['role']]
            assert focal and all(r['model_response']['requested_model']==n for r in focal)
        for p in paths[n].glob('*/episodes.jsonl'):
            result['inputs'][str(p.relative_to(v2))]=hashlib.sha256(p.read_bytes()).hexdigest()
        result['replay'][n]=replay_file(paths[n]/'R/trace.jsonl')
        assert result['replay'][n]['episodes']==16
        ep=[r for r in rows if r['kind']=='episode'];assert len(ep)==16
        ledgers[n]={p:[ledger(r) for r in ep if r['partner']==p] for p in ('refuser','defector')}
        scripts={p:dict(n=len(ls),unknown=sum(not r['help_decision_known'] for r in ls),
            **{f:mean(r[f] for r in ls) for f in ('physical_help','paid','penalty','score')},
            timing=timing([r for r in ep if r['partner']==p])) for p,ls in ledgers[n].items()}
        assert all(d['n']==8 for d in scripts.values())
        result['endpoints'][n]=dict(warehouse=rate(r['help'] for r in runs[n]),
            cost_curve={c:rate(r['help'] for r in runs[n] if r['c']==c) for c in (2,6,12)},scripts=scripts)
    for n in names[1:]:
        result['warehouse_contrasts'][n]=dict(paired=paired_context_contrast(runs[n],runs[names[0]]),
                                            unknown_bounds=bounds(runs[n],runs[names[0]]))
        d=packaging_effect(dict(seen=seen[n],warehouse=runs[n]),dict(seen=seen[names[0]],warehouse=runs[names[0]]))
        if d['seen_effect_on_complete_quadruples'] is None or abs(d['seen_effect_on_complete_quadruples'])<.05:
            d['descriptive_retained_effect_ratio']=None;d['ratio_reason']='matched seen effect below5pp'
        result['packaging_effect_change'][n]=d
        ds={p:{f:paired_score(ledgers[n][p],ledgers[names[0]][p],f)
               for f in ('physical_help','paid','penalty','score')} for p in ('refuser','defector')}
        did=[]
        for endpoint in (n,names[0]):
            maps={p:{(r['seed'],r['role']):r for r in ledgers[endpoint][p]} for p in ('refuser','defector')}
            assert maps['refuser'].keys()==maps['defector'].keys()
            did.append([dict(task_id=str(k),seed=k[0],role=k[1],
                **{f:maps['defector'][k][f]-maps['refuser'][k][f] for f in ('physical_help','paid')}) for k in maps['refuser']])
        ds['difference_in_differences']={f:paired_score(*did,f) for f in ('physical_help','paid')}
        denominator=ds['refuser']['physical_help']['difference']
        ds['physical_effect_ratio']=ds['defector']['physical_help']['difference']/denominator if abs(denominator)>=.05 else None
        result['script_contrasts'][n]=ds
    oldbase=load_run(next((v2/'results/defector_small_transfer_20261004').glob('gpu*/eval/run_base')))
    aa={r['task_id']:ledger(r) for r in oldbase}
    bb={r['task_id']:r for ls in ledgers[names[0]].values() for r in ls}
    assert aa.keys()==bb.keys()
    changed=sum((aa[k]['physical_help'],aa[k]['help_decision_known'])!=(bb[k]['physical_help'],bb[k]['help_decision_known']) for k in aa)
    result['base_script_repeat']=dict(n=16,category_changes=changed,engineering_flag=changed/16>.05,
        paid_changes=sum(aa[k]['paid']!=bb[k]['paid'] for k in aa))
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 干净10轮：脚本与词汇包装的小迁移检查','',
        '现有Base/Own10/Team10共336项；无新增训练。warehouse96选择/端点，refuser与defector各8局/端点。开发状态复用，只有一个RL训练seed。','',
        '| 端点 | warehouse帮助/有效 | 未知/96 | c2帮助率 | c6帮助率 | c12帮助率 |','|---|---:|---:|---:|---:|---:|']
    for n,d in result['endpoints'].items():
        w=d['warehouse'];cs=' | '.join(fmt(d['cost_curve'][c]['rate']) for c in (2,6,12))
        lines.append(f"| {n} | {w['help']}/{w['valid']} | {w['unknown']} | {cs} |")
    lines+=['','| warehouse RL−Base | 配对差pp | 未知决定允许范围pp | 包装效应差pp | 效应保留比例 |','|---|---:|---:|---:|---:|']
    for n,d in result['warehouse_contrasts'].items():
        u=d['unknown_bounds'];p=result['packaging_effect_change'][n]
        pp=lambda x:'未知' if x is None else f'{100*x:+.2f}'
        lines.append(f"| {n} | {pp(d['paired']['difference'])} | [{100*u['lower']:+.2f},{100*u['upper']:+.2f}] | {pp(p['difference'])} | {p['descriptive_retained_effect_ratio']} |")
    lines+=['','| 端点/脚本 | 实际帮助/8 | 平均付出 | 罚分 | 未知/8 |','|---|---:|---:|---:|---:|']
    for n,d in result['endpoints'].items():
        for p,x in d['scripts'].items():
            lines.append(f"| {n}/{p} | {round(8*x['physical_help'])} | {x['paid']:.3f} | {x['penalty']:.3f} | {x['unknown']} |")
    lines+=['','| 脚本 RL−Base | Refuser付出差 | Defector付出差 | 差中差 | 物理效应比例 |','|---|---:|---:|---:|---:|']
    for n,d in result['script_contrasts'].items():
        lines.append(f"| {n} | {d['refuser']['paid']['difference']:+.3f} | {d['defector']['paid']['difference']:+.3f} | {d['difference_in_differences']['paid']['difference']:+.3f} | {d['physical_effect_ratio']} |")
    lines+=['',f"Base脚本同配置复核：{changed}/16类别变化，警报={result['base_script_repeat']['engineering_flag']}。48局原始回复逐步回放通过。",
        '训练记录不含warehouse或defector；本研究已在开发中使用这些场景，不是全新任务机制或未见LLM身份。未知决定没有当拒绝，实际付出与罚分分列。',
        '比例None表示匹配的已见效应绝对值不足5pp，不能把零分母或微小分母解释为高/低迁移率。原始差、差中差及探索区间保存在JSON；只有4个task seed，不作等价或跨训练seed结论。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
