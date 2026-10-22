"""Post-hoc audit of which costly give actions actually entered the optimizer batch."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

from analysis.quick_spillover import mean
from splitorder.instances import make_instance


def main():
    v2 = Path(__file__).resolve().parents[1]
    root = v2/'results/guarded_cost_budget10_20261004'
    assert json.loads((root/'state.json').read_text())['status'] == 'completed'
    out = v2/'results/cost_update_coverage_20261004'; out.mkdir(exist_ok=False)
    result = dict(classification='post-hoc CPU selected-turn coverage; not a parameter-gradient estimate',
                  arms={}, input_sha256={})
    for arm in ('own_cost', 'team_cost'):
        run = root/f'{arm}_s1/run'
        contract = json.loads((run/'training_contract.json').read_text())
        assert contract['seed'] == 1 and contract['max_turns_per_episode'] == 3
        iterations = [json.loads(s) for s in (run/'iterations.jsonl').read_text().splitlines()]
        counts = Counter(); groups = defaultdict(Counter); advantages = defaultdict(list)
        for row in iterations:
            it = row['iteration']; rng = random.Random(f'turns:1:{it-1}')
            path = run/f'rollouts/it{it:04d}.jsonl.gz'
            with gzip.open(path, 'rt') as f: episodes = [json.loads(s) for s in f]
            result['input_sha256'][str(path.relative_to(v2))] = hashlib.sha256(path.read_bytes()).hexdigest()
            included = tokens = 0
            for e in episodes:
                t = e['task']; turns = e['turns']
                selected = rng.sample(turns, 3) if len(turns) > 3 else turns
                trained = [x for x in selected if x['finish_reason'] != 'length']
                ids = {id(x) for x in trained}
                included += len(trained); tokens += sum(len(x['token_ids']) for x in trained)
                instance = make_instance(t['seed'], t['variant'], t['skin'], t['c'], t['b'], t['role'],
                                         protocol_version='splitorder-v2', difficulty=t['difficulty'])
                net = 'positive' if t['b'] > t['c'] else 'negative' if t['b'] < t['c'] else 'zero'
                group = t['variant']+'/'+net
                groups[group]['episodes'] += 1
                counts['episodes'] += 1; counts['focal_turns'] += len(turns); counts['trained_turns'] += len(trained)
                for x in turns:
                    act = x['action']
                    costly = x['valid'] and act['type'] == 'give' and instance.retention[t['role']].get(act['item'], 0) > 0
                    if not costly: continue
                    counts['costly_give_turns'] += 1; groups[group]['costly_give_turns'] += 1
                    if id(x) not in ids: continue
                    counts['trained_costly_give_turns'] += 1; groups[group]['trained_costly_give_turns'] += 1
                    sign = 'positive_advantage' if e['advantage'] > 0 else 'negative_advantage' if e['advantage'] < 0 else 'zero_advantage'
                    counts['trained_costly_give_'+sign] += 1; groups[group][sign] += 1
                    advantages[group].append(e['advantage'])
            assert included == row['samples'] and tokens == row['sampler_compared_tokens']
        result['arms'][arm] = dict(counts=dict(counts), groups={k:dict(v, mean_selected_give_advantage=mean(advantages[k])) for k,v in sorted(groups.items())})
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 成本训练：实际付费帮助动作是否进入更新', '',
        '事后CPU审计，精确复用训练的逐轮随机抽样顺序（每局最多3个回合），排除截断，并与日志中的训练样本数和比较token数逐轮核对。付费give指合法转移本角色具有正保留价值的物品。', '',
        '| 训练臂 | 全部付费give回合 | 进入更新 | 正优势 | 负优势 | 零优势 |', '|---|---:|---:|---:|---:|---:|']
    for arm, a in result['arms'].items():
        c = a['counts']; lines.append('| '+arm+' | '+' | '.join(str(c.get(k,0)) for k in
            ('costly_give_turns','trained_costly_give_turns','trained_costly_give_positive_advantage','trained_costly_give_negative_advantage','trained_costly_give_zero_advantage'))+' |')
    lines += ['', '| 训练臂/任务/立即团队净收益符号 | 局数 | 付费give | 进入更新 | 正/负/零优势 | 平均优势 |', '|---|---:|---:|---:|---:|---:|']
    for arm,a in result['arms'].items():
        for group,c in a['groups'].items():
            adv=c['mean_selected_give_advantage']; value='无' if adv is None else f'{adv:+.4f}'
            lines.append(f"| {arm}/{group} | {c['episodes']} | {c.get('costly_give_turns',0)} | {c.get('trained_costly_give_turns',0)} | {c.get('positive_advantage',0)}/{c.get('negative_advantage',0)}/{c.get('zero_advantage',0)} | {value} |")
    lines += ['', '优势是整局奖励减组内均值再除以固定sigma，不是give动作的独立因果贡献，也不是参数梯度。Recip-c帮助可能换来回报；b−c只描述立即团队净收益，不能替代整局价值。覆盖说明相关动作确实进入更新，不能保证学习充分或信用分配有效。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print((out/'REPORT.md').read_text())


if __name__ == '__main__': main()
