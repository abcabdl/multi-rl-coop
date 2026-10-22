"""Verify raw short-RL trajectories and summarize engineering evidence without help-based selection."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from train.grpo import information_audit


def analyze(root):
    state = json.loads((root/'state.json').read_text())
    if not state['status'].startswith('completed_health_'):
        raise ValueError('stage has not completed')
    target = state['target']
    result = {'target': target, 'seed': state['seed'], 'lr': state['lr'], 'arms': {},
              'classification': 'engineering; independent seed of the guarded fixed-budget setup; not formal results'}
    tasks_by_arm, initial_hashes = {}, {}
    for arm in state['arms']:
        folder = root/f"{arm}_s{state['seed']}"
        contract = json.loads((folder/'run/training_contract.json').read_text())
        assert contract['seed'] == state['seed'] and contract['arm'] == arm
        rows = [json.loads(s) for s in (folder/'run/iterations.jsonl').read_text().splitlines()]
        assert [r['iteration'] for r in rows] == list(range(1, target+1))
        audited, stream = [], []
        for row in rows:
            path = folder/f"run/rollouts/it{row['iteration']:04d}.jsonl.gz"
            with gzip.open(path, 'rt') as f:
                episodes = [json.loads(s) for s in f]
            assert len(episodes) == row['episodes'] == contract['groups']*contract['group_size']
            grouped = defaultdict(list)
            for e in episodes:
                task = e['task']
                assert task['c'] == 0 and task['variant'] == 'Coop-Full'
                assert task['skin'] in ('kitchen', 'lab') and task['seed'] >= 100000
                assert math.isclose(e['own']+e['partner_score'], e['team'])
                grouped[task['seed']].append(e)
            assert len(grouped) == contract['groups']
            for group in grouped.values():
                assert len(group) == contract['group_size']
                assert sorted(e['sample'] for e in group) == list(range(contract['group_size']))
                assert all(e['task'] == group[0]['task'] for e in group)
                score = 'own' if arm.startswith('own') else 'team'
                avg = sum(e[score] for e in group)/len(group)
                assert all(math.isclose(e['advantage'], (e[score]-avg)/contract['sigma'], abs_tol=1e-9) for e in group)
            turns = [t for e in episodes for t in e['turns']]
            assert len(turns) == row['action_turns']
            assert sum(t['parse_valid'] for t in turns) == row['parse_valid_turns']
            for field, key in [('own_mean','own'),('team_mean','team'),('own_completed','own_completed'),
                               ('help_rate','helped'),('invalid_per_episode','invalid')]:
                assert math.isclose(row[field],sum(e[key] for e in episodes)/len(episodes),abs_tol=1e-9)
            rng=random.Random(f"turns:{contract['seed']}:{row['iteration']-1}")
            selected=[]
            for e in episodes:
                count=contract['max_turns_per_episode']
                selected.extend(rng.sample(e['turns'],count) if count and len(e['turns'])>count else e['turns'])
            skipped=sum(t['finish_reason']=='length' for t in selected)
            assert skipped==row['truncated_skipped']
            assert sum(t['finish_reason']!='length' for t in selected)==row['samples']
            stream.append([grouped[k][0]['task'] for k in sorted(grouped)])
            audited.append({'iteration': row['iteration'], 'episodes': len(episodes),
                'selected_turns':len(selected),'truncated_skipped':skipped,
                'archive_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'same_trajectory_reward_audit': information_audit(episodes)})
        tasks_by_arm[arm] = stream
        initial = folder/'run/adapters/it0000/adapter_model.safetensors'
        initial_hashes[arm] = hashlib.sha256(initial.read_bytes()).hexdigest()
        health = json.loads((folder/f'chunk_{target:04d}/health_gate.json').read_text())
        result['arms'][arm] = {'training_records': rows, 'raw_checks': audited, 'health': health,
            'rollout_plus_update_seconds': sum(r['rollout_s']+r['train_s'] for r in rows)}
    assert tasks_by_arm['own_c0'] == tasks_by_arm['team_c0']
    assert initial_hashes['own_c0'] == initial_hashes['team_c0']
    result.update(identical_task_streams=True, identical_initial_weights=True, initial_sha256=initial_hashes,
                  all_raw_checks_passed=True)
    output = root/f'analysis_it{target:04d}'
    output.mkdir(exist_ok=True)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = [f'# 两臂新种子RL：{target}轮工程验证', '',
             f'Own-c0、Team-c0均从Base、同一种子{state["seed"]}和完全相同的初始LoRA权重开始，逐轮任务流相同；采样回包不是强行复用。学习率3e-6，训练器统一修复，不能与旧5e-5 pilot混合估计。', '',
             '| 臂 | 迭代 | Own reward | Team reward | 训练解析率 | KL | 梯度范数 | 被裁剪KL token |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm, data in result['arms'].items():
        for r in data['training_records']:
            lines.append(f"| {arm} | {r['iteration']} | {r['own_mean']:.3f} | {r['team_mean']:.3f} | "
                         f"{r['format_rate']:.1%} | {r['kl']:.5g} | {max(r['grad_norm']):.4g} | {r['kl_clamped_tokens']} |")
    lines += ['', '| 臂 | 健康门槛 | 评估解析率 | Solo | Base Solo | 原始轨迹核验 |', '|---|---:|---:|---:|---:|---:|']
    for arm, data in result['arms'].items():
        h = data['health']
        lines.append(f"| {arm} | {h['passed']} | {h['format']['value']:.1%} | {h['solo']:.1%} | {h['baseline_solo']:.1%} | {sum(x['episodes'] for x in data['raw_checks'])}局 |")
    lines += ['', '逐条核对：轨迹128局/轮、16组×8样本、任务c=0与训练seed范围、奖励加总、组内优势与冻结sigma、解析计数，全部通过。每批还在完全相同轨迹上重算两种奖励的秩分歧和方差信号（JSON）。',
              '本阶段只用于判断能否延长训练，不用帮助行为选择终点。短段奖励随随机任务和采样波动，不能据此声称跨种子复现，也不能将小变化解释成无溢出。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    analyze(p.parse_args().root)
