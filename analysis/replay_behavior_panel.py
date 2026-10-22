"""Replay archived scripted-partner behavior episodes, including displayed prompts."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('SPLITORDER_DISPLAY', 'v3')
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy


def replay_file(path):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row['episode_id']].append(row)
    counts = dict(episodes=0, steps=0, focal_replies=0)
    for rows in groups.values():
        first, final = rows[0], rows[-1]
        assert first['event'] == 'episode_start'
        assert final['event'] == 'episode_summary' and final['status'] == 'ok'
        env = SplitOrder(make_instance(first['seed'], first['variant'], first['skin'],
            first['c'], first['b'], first['role'], protocol_version=first['protocol_version'],
            difficulty=first['difficulty']))
        partner = ScriptedPolicy(first['partner'], first['partner_seed'])
        for row in rows[1:-1]:
            assert row['event'] == 'step' and env.actor == row['actor']
            assert env.prepare_turn() == row['automatic_before']
            assert render(env.observe()) == row['prompt']
            if row['actor'] != first['role']:
                assert partner.act(env.script_observation()) == row['raw_output']
                assert row['model_response'] is None
            else:
                response = row['model_response']
                assert response['status'] == 'ok' and response['http_status'] == 200
                assert response['requested_model'] == response['returned_model']
                assert response['content'] == row['raw_output']
                counts['focal_replies'] += 1
            actual = env.step(row['raw_output'])
            for key, value in actual.items():
                assert json.loads(json.dumps(value)) == row[key], (first['task_id'], key)
            counts['steps'] += 1
        assert env.done and env.scores() == final['final_scores']
        assert env.transfers == final['transfers']
        counts['episodes'] += 1
    return dict(**counts, trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--endpoints', nargs='+', required=True)
    p.add_argument('--episodes-per-endpoint', type=int, default=48)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False)
    result = dict(classification='CPU replay of original behavior episodes; no inference',
                  endpoints={}, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name in args.endpoints:
        paths = list(args.root.glob('gpu*/eval/run_' + name))
        assert len(paths) == 1
        root = paths[0]
        assert json.loads((root / 'run_status.json').read_text())['not_completed'] == 0
        traces = [p for p in root.glob('*/trace.jsonl')
                  if json.loads(p.open().readline())['event'] == 'episode_start']
        assert traces
        records = {str(p.relative_to(args.root)): replay_file(p) for p in traces}
        episodes = sum(x['episodes'] for x in records.values())
        assert episodes == args.episodes_per_endpoint, (name, episodes)
        result['endpoints'][name] = dict(episodes=episodes,
            steps=sum(x['steps'] for x in records.values()), traces=records)
    result['all_episode_traces_replayed'] = True
    (args.output / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# 完整帮助对局逐步回放', '',
             '核验每步公开提示、自动处理、脚本队友动作、原模型回复执行、账本、终局分数和实际转移。没有新增模型调用。', '',
             '| 端点 | 回放局数 | 回放步数 |', '|---|---:|---:|']
    for n, d in result['endpoints'].items():
        lines.append(f"| {n} | {d['episodes']} | {d['steps']} |")
    lines += ['', '这是环境执行一致性审计，不识别模型心理偏好，也不提供训练种子重复性证据。']
    (args.output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
