"""Replay archived focal actions against deterministic scripted training partners on CPU."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random

os.environ.setdefault('SPLITORDER_DISPLAY', 'v3')
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy


def replay(episode):
    task = episode['task']
    env = SplitOrder(make_instance(task['seed'], task['variant'], task['skin'], task['c'],
                                   task['b'], task['role'], protocol_version='splitorder-v2',
                                   difficulty=task['difficulty']))
    llm = task['partner'] == 'local-seen-llm'
    policy = None if llm else ScriptedPolicy(task['partner'], task['partner_seed'])
    rng = random.Random(f"{task['seed']}:{episode['sample']}")
    wording, order = rng.randint(0, 1), rng.randint(0, 1)
    index, partner_index = 0, 0
    while not env.done:
        if env.actor == task['role']:
            turn = episode['turns'][index]
            assert render(env.observe(), wording, order) == turn['prompt'], ('prompt', task, index)
            record = env.step(turn['completion'])
            assert record['valid_action'] == turn['valid']
            assert record['parse']['valid'] == turn['parse_valid']
            assert record['executed_action'] == turn['action']
            index += 1
        else:
            if llm:
                turn = episode['partner_turns'][partner_index]
                assert render(env.observe(), 0, 0) == turn['prompt']
                env.step(turn['completion'])
                partner_index += 1
            else:
                env.step(policy.act(env.script_observation()))
    assert index == len(episode['turns'])
    if llm:
        assert partner_index == len(episode['partner_turns'])
    scores = env.scores()
    assert math.isclose(scores[task['role']], episode['own'])
    assert math.isclose(scores[1-task['role']], episode['partner_score'])
    assert math.isclose(sum(scores), episode['team'])
    assert env.crafted[task['role']] == episode['own_completed']
    assert env.crafted[1-task['role']] == episode['partner_completed']
    assert env.invalid[task['role']] == episode['invalid']
    requested = {r['item'] for r in env.requests if r['requester'] != task['role']}
    assert any(t['giver'] == task['role'] and t['item'] in requested
               for t in env.transfers) == episode['helped']
    return index


def analyze(root, output):
    records = []
    state = json.loads((root/'state.json').read_text())
    for folder in (root/f"{arm}_s{state['seed']}" for arm in state['arms']):
        rows = [json.loads(s) for s in (folder/'run/iterations.jsonl').read_text().splitlines()]
        for row in rows:
            path = folder/f"run/rollouts/it{row['iteration']:04d}.jsonl.gz"
            counts = Counter()
            with gzip.open(path, 'rt') as handle:
                episodes = [json.loads(s) for s in handle]
            assert len(episodes) == row['episodes']
            for e in episodes:
                if e['task']['partner'] == 'local-seen-llm' and 'partner_turns' not in e:
                    counts['not_replayable_llm'] += 1
                else:
                    counts['focal_turns_replayed'] += replay(e)
                    counts['llm_episodes_replayed' if e['task']['partner'] == 'local-seen-llm'
                           else 'scripted_episodes_replayed'] += 1
                    counts[e['task']['partner']] += 1
            records.append({'arm': folder.name, 'iteration': row['iteration'],
                            'archive_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), **counts})
    missing = sum(r.get('not_replayable_llm', 0) for r in records)
    result = {'all_replayable_checks_passed': True, 'records': records,
              'scope': 'same environment implementation; scripts regenerated, archived LLM responses replayed; no model inference',
              'llm_episodes_missing_partner_trace': missing,
              'limitation': 'LLM episodes without archived partner responses cannot be fully replayed; this is not an independent environment implementation'}
    output.mkdir(parents=True, exist_ok=False)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 训练轨迹CPU逐步回放', '',
             '将存档被测模型输出逐步送回同版环境，脚本队友按存档种子重新生成动作；核对每步输入提示、解析、有效性和执行动作，以及最终双方收益、完成标记、帮助标记和无效动作数。不是独立实现账本，也不是重新采样。', '',
             '| 臂 | 轮 | 脚本队友回放局 | LLM队友回放局 | 回放被测回合 | LLM队友局（无法完整回放） |',
             '|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['arm']} | {r['iteration']} | {r.get('scripted_episodes_replayed', 0)} | {r.get('llm_episodes_replayed', 0)} | {r.get('focal_turns_replayed', 0)} | {r.get('not_replayable_llm', 0)} |")
    if missing:
        lines += ['', f'以上可回放部分全部通过。缺队友回复的LLM对局共{missing}局，这部分只能做已有的奖励加总/优势/任务合同审计，不能声称完整重建了账本。']
    else:
        total = sum(r.get('scripted_episodes_replayed', 0)+r.get('llm_episodes_replayed', 0) for r in records)
        lines += ['', f'全部{total}局均完整回放通过，包含所有存档LLM队友回复；没有缺失队友轨迹。回放仍复用同版环境，不是独立账本实现。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'episodes_replayed': sum(r.get('scripted_episodes_replayed', 0)+r.get('llm_episodes_replayed', 0) for r in records),
                      'llm_episodes_not_replayable': sum(r.get('not_replayable_llm', 0) for r in records)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)
