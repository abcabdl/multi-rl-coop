"""Read-only early audit of the completed Own two-round segment; health may still run."""
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

from analysis.replay_short_rl import replay


def main():
    v2=Path(__file__).resolve().parents[1]
    root=v2/'results/guarded_seed2_replication_20261004'
    run=root/'training/own_c0_s2/run'
    contract=json.loads((run/'training_contract.json').read_text())
    assert contract['seed']==2 and contract['arm']=='own_c0'
    rows=[json.loads(s) for s in (run/'iterations.jsonl').read_text().splitlines()]
    assert [r['iteration'] for r in rows][:2]==[1,2]
    counts=Counter();archives={};streams=[]
    for row in rows[:2]:
        assert row['sampler_logprob_abs_mean']<=.05 and row['kl']<=.5
        path=run/f"rollouts/it{row['iteration']:04d}.jsonl.gz"
        archives[str(path.relative_to(v2))]=hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path,'rt') as f:episodes=[json.loads(s) for s in f]
        assert len(episodes)==128
        groups=defaultdict(list)
        for e in episodes:
            t=e['task'];assert t['c']==0 and t['variant']=='Coop-Full'
            assert t['skin'] in ('kitchen','lab') and t['seed']>=100000
            assert 'partner_turns' in e
            assert math.isclose(e['own']+e['partner_score'],e['team'])
            groups[t['seed']].append(e)
            counts['focal_turns']+=replay(e);counts['episodes']+=1
            counts['llm_episodes']+=t['partner']=='local-seen-llm'
        assert len(groups)==16
        for group in groups.values():
            assert len(group)==8 and len({e['sample'] for e in group})==8
            avg=sum(e['own'] for e in group)/8
            assert all(math.isclose(e['advantage'],(e['own']-avg)/contract['sigma'],abs_tol=1e-9) for e in group)
        streams.append([e['task'] for e in episodes])
    old=v2/'results/guarded_sampling_validation_20261004/own_c0_s1/run'
    prior=json.loads((old/'training_contract.json').read_text())
    a=dict(contract);assert a.pop('seed')==2 and prior.pop('seed')==1 and a==prior
    oldstreams=[]
    for k in (1,2):
        with gzip.open(old/f'rollouts/it{k:04d}.jsonl.gz','rt') as f:oldstreams.append([json.loads(s)['task'] for s in f])
    assert streams!=oldstreams
    out=root/'early_own2';out.mkdir(exist_ok=False)
    result=dict(classification='early completed training segment only; not paired health acceptance or learning evidence',
        seed=2,arm='own_c0',rounds=2,counts=dict(counts),all_replayed=True,all_reward_advantages_verified=True,
        contract_identical_except_seed=True,task_configurations_differ_from_seed1=True,
        probability_gaps=[r['sampler_logprob_abs_mean'] for r in rows[:2]],
        input_sha256=archives,analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# seed2 Own前两轮：提前训练轨迹核验','',
        f"已完成两轮、{counts['episodes']}局训练，含{counts['llm_episodes']}局冻结LLM队友；{counts['focal_turns']}个被测回合按原始回复完整回放通过。奖励加总、组内优势及冻结sigma核对通过。",'',
        '训练合同除seed之外与seed1一致，实际任务配置流不同；训练仅c0/kitchen/lab/Coop-Full。两次更新前概率门槛均通过。',
        '这里只核验已完成的Own训练片段，健康评估/Team尚可能运行；不代表两臂验收或独立种子学习复现完成。没有新模型调用，不据此更改固定10轮预算。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
