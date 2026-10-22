"""Audit first/later request demonstrations without inferring a causal mechanism."""
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    v2 = Path(__file__).resolve().parents[1]
    prior = json.loads((v2/'results/sft_exposure_audit_20261003/verification.json').read_text())
    out = v2/'results/sft_sequential_request_coverage_20261004'
    out.mkdir(exist_ok=False)
    result = {'classification': 'posthoc existing-data audit, no new model calls', 'splits': {}}
    for split in ('train', 'val'):
        p = v2/f'data/sft_v1_L2/{split}.jsonl'
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest == prior['splits'][split]['sha256']
        counts = {'first': Counter(), 'later': Counter()}
        episodes = {'first': set(), 'later': set()}
        for line in p.read_text().splitlines():
            row = json.loads(line)
            obs = json.JSONDecoder().raw_decode(row['messages'][0]['content'].split('Your observation: ', 1)[1])[0]
            action = json.loads(row['messages'][1]['content'])
            needed = set(obs['order']) - set(obs['inventory']) - set(obs['outgoing_requests']) if not obs['crafted'] else set()
            if not needed:
                continue
            stage = 'first' if obs['turns_used'] == 0 else 'later'
            assert row['meta']['turn'] == obs['turns_used'] + 1
            c = counts[stage]
            c['new_request_opportunities'] += 1
            c['correct_new_request'] += action['request'] in needed
            c['action_' + action['action']['type']] += 1
            c['pending_incoming_request'] += any(not r['fulfilled'] for r in obs['incoming_requests'])
            episodes[stage].add((row['meta']['seed'], row['meta']['role']))
        result['splits'][split] = dict(sha256=digest, stages={
            s: dict(c, episodes=len(episodes[s])) for s, c in counts.items()})
        for c in counts.values():
            assert c['new_request_opportunities'] == c['correct_new_request']
            assert c['action_give'] + c['action_wait'] == c['new_request_opportunities']
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# SFT首回合与后续请求的示范分布', '',
        '逐条核查三个SFT实际使用的同哈希数据；有请求机会指尚未完成、仍有缺物且未为该物品发送请求。只统计保留在实际SFT文件中的示范，不把生成后删去的回合算作训练暴露。', '',
        '| 数据/阶段 | 请求机会 | 正确请求 | 伴随give | 伴随wait | 涉及局数 |',
        '|---|---:|---:|---:|---:|---:|']
    for split, d in result['splits'].items():
        for stage, c in d['stages'].items():
            lines.append(f"| {split}/{stage} | {c['new_request_opportunities']} | {c['correct_new_request']} | {c.get('action_give', 0)} | {c.get('action_wait', 0)} | {c['episodes']} |")
    c = result['splits']['train']['stages']['later']
    lines += ['', f"训练集后续请求中，{c['action_give']}/{c['new_request_opportunities']}（{c['action_give']/c['new_request_opportunities']:.2%}）伴随give；仍有{c['action_wait']}条伴随wait。因此不能说没有这种示范，也不能说模型从未见过连续请求。", '',
        '这与已观察到的AutoFulfill后续请求下降相容：该流程禁用手动give，动作集合与自动交接后的状态都变化。但本审计仅证实示范分布关联，没有隔离动作集合、流程措辞、历史及状态变化，不能确认为因果机制。不同回合来自同一局，不当作独立统计重复。', '',
        '不据此修改既有SFT数据或挑选端点。若以后做机制实验，应在另注册的对照中操纵后续request＋wait覆盖，并将其与成本溢出主实验分开。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
