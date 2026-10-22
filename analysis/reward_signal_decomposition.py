"""Separate reward rank reversals from tie-breaking on the same archived trajectories."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path


def summarize(groups, own_sigma, team_sigma):
    result = dict(groups=len(groups), pairs=0, strict_reversals=0, tie_breaks=0,
        same_strict_order=0, both_tied=0, groups_strict_reversal=0, groups_tie_break=0,
        own_zero_variance_groups=0, team_zero_variance_groups=0,
        opposite_advantage_sign=0, own_zero_team_nonzero_advantage=0, episodes=0)
    cos, own_ss, team_ss, diffsq = 0., 0., 0., 0.
    for group in groups:
        own_mean = sum(e['own'] for e in group)/len(group)
        team_mean = sum(e['team'] for e in group)/len(group)
        result['own_zero_variance_groups'] += len({e['own'] for e in group}) == 1
        result['team_zero_variance_groups'] += len({e['team'] for e in group}) == 1
        strict, tie = False, False
        for x, y in itertools.combinations(group, 2):
            a, b = x['own']-y['own'], x['team']-y['team']
            result['pairs'] += 1
            if a*b < 0:
                result['strict_reversals'] += 1; strict = True
            elif (a == 0) != (b == 0):
                result['tie_breaks'] += 1; tie = True
            elif a == b == 0:
                result['both_tied'] += 1
            else:
                result['same_strict_order'] += 1
        result['groups_strict_reversal'] += strict
        result['groups_tie_break'] += tie
        for e in group:
            a, b = (e['own']-own_mean)/own_sigma, (e['team']-team_mean)/team_sigma
            result['episodes'] += 1
            result['opposite_advantage_sign'] += a*b < 0
            result['own_zero_team_nonzero_advantage'] += a == 0 and b != 0
            cos += a*b; own_ss += a*a; team_ss += b*b; diffsq += (a-b)**2
    assert sum(result[k] for k in ('strict_reversals', 'tie_breaks', 'both_tied', 'same_strict_order')) == result['pairs']
    n = result['episodes']
    result.update(advantage_cosine=cos/math.sqrt(own_ss*team_ss) if own_ss*team_ss else None,
                  own_normalized_advantage_rms=math.sqrt(own_ss/n),
                  team_normalized_advantage_rms=math.sqrt(team_ss/n),
                  normalized_advantage_difference_rms=math.sqrt(diffsq/n))
    return result


def analyze(root, target, output):
    contracts = {a: json.loads((root/f'{a}_c0_s1/run/training_contract.json').read_text()) for a in ('own', 'team')}
    own_sigma, team_sigma = contracts['own']['sigma'], contracts['team']['sigma']
    result = dict(target=target, own_sigma=own_sigma, team_sigma=team_sigma, arms={}, input_sha256={})
    for arm in ('own', 'team'):
        grouped = defaultdict(list)
        for it in range(1, target+1):
            path = root/f'{arm}_c0_s1/run/rollouts/it{it:04d}.jsonl.gz'
            result['input_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            with gzip.open(path, 'rt') as f:
                episodes = [json.loads(s) for s in f]
            assert len(episodes) == 128
            for e in episodes:
                assert e['task']['c'] == 0 and e['task']['variant'] == 'Coop-Full'
                assert math.isclose(e['own']+e['partner_score'], e['team'])
                assert math.isclose(e['own'], 10*e['own_completed']-.5*e['invalid'])
                grouped[(it, e['task']['seed'])].append(e)
        assert all(len(g) == 8 for g in grouped.values())
        partners = defaultdict(list)
        for g in grouped.values():
            assert all(e['task'] == g[0]['task'] for e in g)
            partners[g[0]['task']['partner']].append(g)
        result['arms'][arm] = dict(all=summarize(list(grouped.values()), own_sigma, team_sigma),
            partners={p: summarize(gs, own_sigma, team_sigma) for p, gs in sorted(partners.items())})
    output.mkdir(parents=True, exist_ok=False)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = [f'# 完整采样前{target}轮：同轨迹奖励信号分解', '',
        '将同一轨迹分别用自身/团队收益计分，区分严格排序翻转与仅打破平局。每组8局，共28对；配对不是独立样本，以下仅描述存档数据。没有额外模型调用。', '',
        '| 采样臂/队友 | 组数 | 严格翻转对/全部 | 仅一侧平局对 | 至少一次严格翻转的组 | 优势异号局/全部 | 优势余弦 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm, data in result['arms'].items():
        for name, d in [('all', data['all']), *data['partners'].items()]:
            co = 'NA' if d['advantage_cosine'] is None else f"{d['advantage_cosine']:.3f}"
            lines.append(f"| {arm}/{name} | {d['groups']} | {d['strict_reversals']}/{d['pairs']} | {d['tie_breaks']} | {d['groups_strict_reversal']} | {d['opposite_advantage_sign']}/{d['episodes']} | {co} |")
    lines += ['', f'组内中心化优势分别除以原固定sigma {own_sigma}/{team_sigma}。正的常数缩放不改变异号/排序计数；不同尺度仍是原训练方案的一部分。此处是标量优势信号比较，不是参数梯度余弦或训练因果效应。',
        '自身收益逐条等于10×自身完成−0.5×自身无效动作；团队收益再加队友收益。在自身完成都相同的组，Own仍可通过罚分学习格式与合法动作，不能把非零优势自动解释成学会协调。',
        '原rank_disagreement_frac包含严格翻转及平局变化，本表细分其来源；高组分歧率不意味着大多数轨迹被相反奖励。结果不用于按帮助方向调整训练预算。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({a:d['all'] for a,d in result['arms'].items()}))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path);p.add_argument('--target', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args();analyze(args.root, args.target, args.output)
