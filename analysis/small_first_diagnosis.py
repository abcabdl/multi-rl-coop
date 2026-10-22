"""CPU-only dose inventory and historical same-trajectory reward diagnostic."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


def reward_signal(episodes):
    groups = defaultdict(list)
    for e in episodes:
        groups[e['task']['seed']].append(e)
    own, team = [], []
    strict = ties = pairs = mixed = 0
    for rows in groups.values():
        assert len(rows) == 8
        assert all(math.isclose(e['own'] + e['partner_score'], e['team']) for e in rows)
        means = {k: sum(e[k] for e in rows) / len(rows) for k in ('own', 'team')}
        own.extend(e['own'] - means['own'] for e in rows)
        team.extend(e['team'] - means['team'] for e in rows)
        mixed += len({e['helped'] for e in rows}) > 1
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                x, y = a['own'] - b['own'], a['team'] - b['team']
                strict += x * y < 0
                ties += (x == 0) != (y == 0)
                pairs += 1
    norm = math.sqrt(sum(x*x for x in own) * sum(y*y for y in team))
    return dict(episodes=len(episodes), groups=len(groups), pairs=pairs,
                strictly_reversed_pairs=strict, one_sided_ties=ties,
                mixed_help_groups=mixed,
                centered_reward_cosine=sum(x*y for x, y in zip(own, team))/norm if norm else None)


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/'results/small_first_diagnosis_20261004'
    out.mkdir(exist_ok=False)
    hashes, dose, signals = {}, {}, {}
    for arm in ('own_c0', 'team_c0'):
        run = root/f'results/guarded_sampling_validation_20261004/{arm}_s1/run'
        p = run/'iterations.jsonl'; c = run/'training_contract.json'
        rows = [json.loads(s) for s in p.read_text().splitlines()]
        contract = json.loads(c.read_text())
        assert len(rows) == 10 and contract['minibatches'] == 1
        assert all(len(r['grad_norm']) == 1 for r in rows)
        dose[arm] = dict(rounds=len(rows), optimizer_steps=sum(len(r['grad_norm']) for r in rows),
                         episodes=sum(r['episodes'] for r in rows), lr=contract['lr'],
                         final_logged_preupdate_kl=rows[-1]['kl'],
                         max_logged_preupdate_kl=max(r['kl'] for r in rows))
        for f in (p, c): hashes[str(f.relative_to(root))] = hashlib.sha256(f.read_bytes()).hexdigest()
    for task in ('c0', 'cost'):
        p = root/f'results/phase3c_base_audit/audit/audit_{task}_episodes.jsonl'
        signals[task] = reward_signal([json.loads(s) for s in p.read_text().splitlines()])
        hashes[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    result = dict(dose=dose, historical_base_reward_signal=signals, input_sha256=hashes,
                  scope='CPU description only; historical audit uses old sampler; no clean cost-training result',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 小验证优先：训练剂量与已有奖励信号', '',
             '本报告没有训练或模型推理，不增加种子。既有干净RL每臂1280局实际仅对应10次optimizer更新，lr=3e-6；大量轨迹不等于大量参数更新。剂量不足是待检验解释，不能凭更新数认定训练不足，也不能把lr×步数当跨配置等效剂量。', '',
             '| 既有Base审计任务族 | 局数 | 严格排序翻转/配对 | 仅一侧平局 | 帮助有变化的组/16 | 中心化收益余弦 |',
             '|---|---:|---:|---:|---:|---:|']
    for task, s in signals.items():
        lines.append(f"| {task} | {s['episodes']} | {s['strictly_reversed_pairs']}/{s['pairs']} | {s['one_sided_ties']} | {s['mixed_help_groups']} | {s['centered_reward_cosine']:.3f} |")
    lines += ['', '上述旧Base轨迹的成本任务提供了较不同的奖励信号，支持把直接成本训练对照排在追加随机种子之前。这些是同轨迹标量收益比较，不是梯度方向或训练效果；旧采样合同与当前干净实现不同，不能替代新成本臂验证。任务族间还有流程/难度/队友差别，不能把信号差异全归因于成本。', '',
              '下一步先固定一个种子的小配对成本训练和小读数；两轮只作工程/早期信号检查，阴性不能证明奖励无效。是否增加预算须另作开发实验登记，不自动补种子，不按有利帮助方向挑终点。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
