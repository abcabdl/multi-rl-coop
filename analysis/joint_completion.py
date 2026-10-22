"""Supplement existing skill readouts with paired Full joint completion."""
import csv
import hashlib
import json
from pathlib import Path
from analysis.quick_spillover import load_run,mean
from analysis.serial_episode_check import paired_score,ledger


def main():
    v2=Path(__file__).resolve().parents[1];out=v2/'results/unified_evidence_20261004'
    rows=[];contrasts=[];inputs={}
    for family,names in [('sft',['base','sft_s0','sft_s1','sft_s2']),('c0_rl',['base','own','team'])]:
        runs={}
        for name in names:
            if family=='sft':
                p=next((v2/'results/staged_validation_20261003').glob('gpu*/eval/run_'+name));block='Full'
            else:
                rel='own_c0_s1/chunk_0002/eval/run_base' if name=='base' else f'{name}_c0_s1/chunk_0010/eval/run_{name}_c0_s1_it0010'
                p=v2/'results/guarded_sampling_validation_20261004'/rel;block='Full_L2'
            xs=[r for r in load_run(p) if r['block']==block];assert len(xs)==16
            for r in xs:
                ledger(r);r['both_completed']=bool(r['own_completed'] and r['partner_completed'])
            runs[name]=xs
            f=p/block/'episodes.jsonl';inputs[str(f.relative_to(v2))]=hashlib.sha256(f.read_bytes()).hexdigest()
            rows.append(dict(family=family,endpoint=name,n=16,own_completed=sum(r['own_completed'] for r in xs),
                partner_completed=sum(r['partner_completed'] for r in xs),both_completed=sum(r['both_completed'] for r in xs),
                invalid_per_episode=mean(r['own_invalid'] for r in xs)))
        for a,b in [(n,'base') for n in names[1:]]+([('team','own')] if family=='c0_rl' else []):
            for f in ('both_completed','own_completed','partner_completed','own_invalid'):
                contrasts.append(dict(family=family,contrast=a+' minus '+b,metric=f,**paired_score(runs[a],runs[b],f)))
    result=dict(classification='CPU supplement: Full both completion; source skill grids remain separate',
        endpoints=rows,contrasts=contrasts,input_sha256=inputs,no_new_model_calls=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'joint_completion.json').write_text(json.dumps(result,indent=2)+'\n')
    with (out/'joint_completion.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# Full共同完成：与自身完成分开','','SFT与RL使用各自的匹配Base、不同开发seed。每组16局。所有局账本核验，未新增模型调用。','',
        '| 家族/端点 | 自身完成 | 队友完成 | 双方完成 | 无效动作/局 |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['family']}/{r['endpoint']} | {r['own_completed']}/16 | {r['partner_completed']}/16 | {r['both_completed']}/16 | {r['invalid_per_episode']:.3f} |")
    lines+=['','| 配对对比 | 双方完成增量pp | 任务seed探索95%区间pp |','|---|---:|---:|']
    for r in contrasts:
        if r['metric']=='both_completed':
            lo,hi=r['task_seed_bootstrap_95ci'];lines.append(f"| {r['family']}/{r['contrast']} | {100*r['difference']:+.2f} | [{100*lo:+.2f},{100*hi:+.2f}] |")
    lines+=['','共同完成是交互表现读数，不能严格分离自身执行和协调机制。小面板退化区间不作等价证明；RL仍一个训练seed。']
    (out/'joint_completion.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':main()
