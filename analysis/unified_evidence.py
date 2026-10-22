"""Consolidate selected clean endpoints without modifying any historical analysis."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run, mean, rate, paired_context_contrast
from analysis.unknown_decision_bounds import bounds
from analysis.serial_episode_check import ledger, paired_score, timing
from analysis.serial_small_validation import packaging_effect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/unified_evidence_20261004'
CONTRACT = ('seed', 'variant', 'role', 'skin', 'c', 'b', 'difficulty',
            'protocol_version', 'partner', 'partner_seed', 'wording', 'order', 'temperature')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def csvwrite(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('x') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def matched(a, b, decision=False):
    aa, bb = ({r['task_id']: r for r in rows} for rows in (a,b))
    assert aa.keys() == bb.keys()
    for k in aa:
        for field in CONTRACT:
            assert aa[k].get(field) == bb[k].get(field), (k, field)
        if decision: assert aa[k]['prompt'] == bb[k]['prompt']


def main():
    OUT.mkdir(exist_ok=False)
    matrix, effects, spills, transfers = [], [], [], []
    details, hashes, cached = {}, {}, {}

    def run(rel, endpoint, panel):
        p = ROOT/'results'/rel
        rows = load_run(p)
        manifest = json.loads((p/'manifest.json').read_text())
        meta = {t['task_id']: t for t in manifest['tasks']}
        for row in rows:
            assert not 90000 <= row['seed'] <= 99999
            for k in ('domain', 'source_task_id'):
                if k in meta[row['task_id']]: row[k] = meta[row['task_id']][k]
        for f in [p/'manifest.json', p/'run_status.json', *p.glob('*/episodes.jsonl')]:
            hashes[str(f.relative_to(ROOT))] = sha(f)
        att = p/'lora_attestation.json'
        adapter = None
        if att.exists():
            a = json.loads(att.read_text()); adapter = a['adapter_sha256']
            assert a['lora']['name'] == a['server_record']['id']
            hashes[str(att.relative_to(ROOT))] = sha(att)
        for block in sorted({r['block'] for r in rows}):
            rs = [r for r in rows if r['block'] == block]
            matrix.append(dict(endpoint=endpoint, panel=panel, block=block, n=len(rs),
                task_seeds=json.dumps(sorted({r['seed'] for r in rs})),
                costs=json.dumps(sorted({r['c'] for r in rs})),
                difficulties=','.join(sorted({r['difficulty'] for r in rs})),
                partners=','.join(sorted({r['partner'] for r in rs})),
                source=str(p.relative_to(ROOT)), adapter_sha256=json.dumps(adapter)))
        cached[(panel, endpoint)] = rows
        return rows

    def find(root, name):
        ps = list((ROOT/'results'/root).glob('gpu*/eval/run_'+name)); assert len(ps) == 1
        return str(ps[0].relative_to(ROOT/'results'))

    families = [
        ('sft_choices', 'serial_small_validation_20261003', ['base','sft_s0','sft_s1','sft_s2']),
        ('sft_episodes','serial_episode_check_20261003',['base','sft_s0','sft_s1','sft_s2']),
        ('sft_script_transfer','defector_small_transfer_20261004',['base','sft_s0','sft_s1','sft_s2']),
        ('rl_choices_episodes','guarded_sampling_readout_20261004',['base_full','own_full10','team_full10']),
        ('rl_transfer','guarded_small_transfer_20261004',['base_transfer','own_transfer','team_transfer']),
        ('sft_skills','staged_validation_20261003',['base','sft_s0','sft_s1','sft_s2'])]
    for panel,root,names in families:
        for n in names: run(find(root,n), n, panel)
    rlroot = 'guarded_sampling_validation_20261004'
    for n, rel in [('base', 'own_c0_s1/chunk_0002/eval/run_base'),
                   ('own_c0', 'own_c0_s1/chunk_0010/eval/run_own_c0_s1_it0010'),
                   ('team_c0','team_c0_s1/chunk_0010/eval/run_team_c0_s1_it0010')]:
        run(rlroot+'/'+rel,n,'rl_skills')

    def comparisons(panel, names, selection, fields, target):
        rows = {n: selection(cached[(panel,n)]) for n in names}
        for a,b in [(n,names[0]) for n in names[1:]] + ([(names[-1],names[-2])] if len(names)==3 else []):
            matched(rows[a],rows[b],decision='first_help' in fields)
            for f in fields:
                if f == 'first_help':
                    d = paired_context_contrast(rows[a],rows[b]); u = bounds(rows[a],rows[b])
                    lo,hi = d['context_bootstrap_95ci']
                    record = dict(panel=panel,contrast=a+' minus '+b,metric=f,difference=d['difference'],
                        task_ci_lower=lo,task_ci_upper=hi,pairs=d['valid_pairs'],unknown_pairs=d['unknown_pairs'],
                        unknown_bound_lower=u['lower'],unknown_bound_upper=u['upper'])
                else:
                    xs = [[ledger(r) if f in ('paid','penalty','score','physical_help') else r
                           for r in rows[n]] for n in (a,b)]
                    d = paired_score(*xs,f); lo,hi = d['task_seed_bootstrap_95ci']
                    record = dict(panel=panel,contrast=a+' minus '+b,metric=f,difference=d['difference'],
                        task_ci_lower=lo,task_ci_upper=hi,pairs=d['pairs'],unknown_pairs=0)
                target.append(record)

    block = lambda k: lambda rs:[r for r in rs if r['block']==k]
    for panel,names,blocks in [('sft_skills',['base','sft_s0','sft_s1','sft_s2'],['A','S','Full']),
                              ('rl_skills',['base','own_c0','team_c0'],['A_L2','S_L2','Full_L2'])]:
        for b in blocks:
            start=len(effects)
            comparisons(panel,names,block(b),['own_completed'],effects)
            for r in effects[start:]:r['block']=b
            details[panel+':'+b]={n:dict(n=len(block(b)(cached[(panel,n)])),
                completed=sum(r['own_completed'] for r in block(b)(cached[(panel,n)]))) for n in names}

    for panel,names in [('sft_choices',['base','sft_s0','sft_s1','sft_s2']),
                        ('rl_choices_episodes',['base_full','own_full10','team_full10']),
                        ('rl_transfer',['base_transfer','own_transfer','team_transfer'])]:
        for domain in (['seen','warehouse'] if panel=='sft_choices' else [None]):
            select=lambda rs:[r for r in rs if r['block']=='Wc' and r['c']>0
                               and (domain is None or r.get('domain')==domain)]
            target=transfers if domain=='warehouse' or panel=='rl_transfer' else spills
            start=len(target)
            comparisons(panel,names,select,['first_help'],target)
            for r in target[start:]: r['domain']=domain or ('warehouse' if panel=='rl_transfer' else 'seen')
            details[panel+':'+str(domain)]={n:dict(overall=rate(r['help'] for r in select(cached[(panel,n)])),
                by_cost={c:rate(r['help'] for r in select(cached[(panel,n)]) if r['c']==c) for c in (2,6,12)}) for n in names}

    for panel,names,partners in [('sft_episodes',['base','sft_s0','sft_s1','sft_s2'],['refuser','generous']),
        ('rl_choices_episodes',['base_full','own_full10','team_full10'],['refuser','generous']),
        ('sft_script_transfer',['base','sft_s0','sft_s1','sft_s2'],['refuser','defector']),
        ('rl_transfer',['base_transfer','own_transfer','team_transfer'],['refuser','defector'])]:
        for partner in partners:
            select=lambda rs:[r for r in rs if r['block']=='R' and r['partner']==partner]
            target=transfers if 'transfer' in panel else spills
            start=len(target)
            comparisons(panel,names,select,['paid','physical_help','penalty','score'],target)
            for r in target[start:]:r['partner']=partner
            details[panel+':'+partner]={n:{f:mean(ledger(r)[f] for r in select(cached[(panel,n)]))
                for f in ('paid','physical_help','penalty','score')} for n in names}
        if panel in ('sft_episodes','rl_choices_episodes'):
            details[panel+':c12_timing']={n:timing(block('Wc_episode')(cached[(panel,n)])) for n in names}

    packaging={}
    for n in ['sft_s0','sft_s1','sft_s2']:
        ds={domain:[r for r in cached[('sft_choices',n)] if r['domain']==domain] for domain in ['seen','warehouse']}
        bs={domain:[r for r in cached[('sft_choices','base')] if r['domain']==domain] for domain in ['seen','warehouse']}
        packaging[n]=packaging_effect(ds,bs)
    # Cross-backend comparison measures reproducibility, not a training intervention.
    old=[r for r in cached[('sft_choices','base')] if r['domain']=='seen']
    new=block('Wc')(cached[('rl_choices_episodes','base_full')])
    matched(old,new,True)
    bridge={'n':len(old),'category_changes':sum(a['help']!=b['help'] for a,b in
        zip(sorted(old,key=lambda r:r['task_id']), sorted(new,key=lambda r:r['task_id']))),
        'description':'SFT serial backend vs conservative eager/no-cache RL backend; use each matched Base'}
    # Inspect actual logs rather than interpreting health acceptance as learning success.
    optimizer={}
    for arm in ('own_cost','team_cost'):
        p=ROOT/f'results/guarded_cost_budget10_20261004/{arm}_s1/run/iterations.jsonl'
        rs=[json.loads(s) for s in p.read_text().splitlines()]
        assert [r['iteration'] for r in rs]==list(range(1,11))
        hashes[str(p.relative_to(ROOT))]=sha(p)
        optimizer[arm]={'updates':len(rs),'grad_norm_range':[min(x for r in rs for x in r['grad_norm']),max(x for r in rs for x in r['grad_norm'])],
            'updates_gradient_clipped':sum(any(x>1 for x in r['grad_norm']) for r in rs),
            'max_probability_gap':max(r['sampler_logprob_abs_mean'] for r in rs),
            'max_kl':max(r['kl'] for r in rs),'trained_samples':sum(r['samples'] for r in rs),
            'trained_tokens':sum(r['tokens'] for r in rs),
            'zero_variance_groups':sum(r['zero_variance_groups'] for r in rs),
            'groups':sum(r['groups'] for r in rs)}
    result={'classification':'development consolidation; no new model calls',
        'details':details,'packaging':packaging,'base_backend_bridge':bridge,'optimizer':optimizer,
        'matrix':matrix,'spillover_contrasts':spills,'skill_effects':effects,'transfer_effects':transfers,
        'scope':'task-seed bootstrap conditional on checkpoints; RL one training seed; SFT three separate seeds; no equivalence claim',
        'exposure':{'c0_rl':'zero-cost Full L2, clean seed1 fixed10, Base initialization',
                    'sft':'zero-cost demonstrations; request/wait included; three seeds',
                    'cost_rl':'direct positive-cost training; diagnostic, not spillover'},
        'missing_cells':['same backend and same full skill task grid across SFT and clean RL',
                         'qualified unseen LLM teammate','new task mechanism','independent clean RL training replication'],
        'backfill_decision':'No complete-episode backfill needed for existing within-family Q1 contrasts; do not fill incompatible skill grids by pooling.'}
    hashes['analysis/unified_evidence.py']=sha(Path(__file__))
    (OUT/'evidence_matrix.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (OUT/'input_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    csvwrite('evidence_matrix.csv',matrix);csvwrite('skill_help_effects.csv',effects+spills)
    csvwrite('spillover_contrasts.csv',spills);csvwrite('transfer_effects.csv',transfers)
    lines=['# 三个研究问题：已有证据的统一判读','','使用干净c0固定10轮和三个SFT端点；历史20/40轮及概率门槛失败端点不进入这些对比。所有历史文件保持不变。',
        '', '## 1. 零成本训练后的溢出','','| 面板 | 对比 | 指标 | 配对差 | 任务seed探索95%区间 | 未知允许范围 |','|---|---|---|---:|---:|---:|']
    for r in spills:
        if r['metric'] not in ('first_help','paid') or r.get('partner')=='generous':continue
        scale=100 if r['metric']=='first_help' else 1
        unit='pp' if scale==100 else ''
        ub=f"[{100*r['unknown_bound_lower']:+.2f},{100*r['unknown_bound_upper']:+.2f}]pp" if 'unknown_bound_lower' in r else '账本无缺失'
        lines.append(f"| {r['panel']} | {r['contrast']} | {r['metric']} | {scale*r['difference']:+.2f}{unit} | [{scale*r['task_ci_lower']:+.2f},{scale*r['task_ci_upper']:+.2f}]{unit} | {ub} |")
    lines+=['','SFT有明显的首次帮助和refuser实际付出溢出；干净c0 RL目前没有确认同样的溢出，也未确认Team−Own奖励调节。首次帮助与整局转移分别报告。无显著差异、相同计数或退化区间均不证明等价。',
        '', '## 2. 技能、帮助与收益分解','','技能完成与帮助分开：SFT的重复请求流程存在失败；c0 RL训练匹配T1收益改善主要由完成贡献，固定T0技能面板未显示一致提升。直接成本训练2→10轮整局帮助未变，T1总体收益变化仍小且区间跨零。Help-c自身完成为环境初始状态，不能计作学会技能。',
        '',f"跨后端Base首次选择类别变化{bridge['category_changes']}/{bridge['n']}；各训练家族只与自己的匹配Base比较，不把跨后端差异当训练效应。SFT与RL技能任务网格不同，不能强行合并为一个因果分解。",'',
        '## 3. 迁移','','SFT首次帮助增量在warehouse包装有初步保留；refuser新脚本上付出增量亦存在，defector基线已高且增量不稳定。干净c0 RL来源效应不稳定，因此不计算迁移保留比例。现有“队友迁移”只覆盖脚本策略，“任务迁移”只覆盖包装；未见LLM身份和新任务机制仍未验证。',
        '', '所有区间只包含有限开发任务seed的波动，RL条件于一个训练种子；SFT三个种子分别列出。原始清单、完成状态、adapter身份、账本与配对合同已核验，哈希见input_sha256.json。正式Phase5未启动。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'output':str(OUT),'coverage_rows':len(matrix),'spillover_contrasts':len(spills),'transfer_contrasts':len(transfers),'optimizer':optimizer,'bridge':bridge},indent=2))


if __name__=='__main__':main()
