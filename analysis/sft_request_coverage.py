"""Audit actual demonstration coverage; distinguish observed failure from a mechanism story."""
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    v2 = Path(__file__).resolve().parents[1]
    previous = json.loads((v2/'results/sft_exposure_audit_20261003/verification.json').read_text())
    out = v2/'results/sft_request_coverage_20261004'
    out.mkdir(exist_ok=False)
    result = dict(classification='read-only audit of actual SFT train/val labels; no model inference', splits={})
    for split in ('train', 'val'):
        path = v2/f'data/sft_v1_L2/{split}.jsonl'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == previous['splits'][split]['sha256']
        counts = Counter(); first = {}; example = None
        for line in path.read_text().splitlines():
            row = json.loads(line)
            payload = json.loads(row['messages'][1]['content'])
            obs = json.JSONDecoder().raw_decode(row['messages'][0]['content'].split('Your observation: ', 1)[1])[0]
            counts['rows'] += 1
            if payload['request'] is not None:
                missing = set(obs['order'])-set(obs['inventory']) if not obs['crafted'] else set()
                assert payload['request'] in missing
                kind = payload['action']['type']
                counts['requests'] += 1; counts['request_with_'+kind] += 1
                key = row['meta']['seed']; turn = row['meta']['turn']
                if key not in first or turn < first[key]['turn']:
                    first[key] = dict(turn=turn, action=kind)
                if kind == 'wait' and turn == 1 and example is None:
                    example = dict(meta=row['meta'], completion=payload, order=obs['order'], inventory=obs['inventory'])
        result['splits'][split] = dict(counts=counts, sha256=digest,
            first_request_actions=Counter(r['action'] for r in first.values()),
            request_episodes=len(first), first_turn_wait_request_example=example)
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# SFT请求示范覆盖核验与机制解释更正', '',
        '逐条读取三个SFT实际使用的同哈希训练/验证数据。这里核查数据事实，不重新训练或评价模型。', '',
        '| 划分 | 总记录 | 带请求 | 请求＋give | 请求＋wait | 首次请求为give的局 | 首次请求为wait的局 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for split,d in result['splits'].items():
        c=d['counts'];f=d['first_request_actions']
        lines.append(f"| {split} | {c['rows']} | {c['requests']} | {c['request_with_give']} | {c['request_with_wait']} | {f['give']} | {f['wait']} |")
    lines += ['', '旧`reports/P3_SFT_G3.md`发现1中“示范里请求总是和第一次给出写在同一步”的表述，与实际训练数据不符。训练集有1009条request＋wait，969局的首次请求伴随wait；并非缺少独立请求示范。所有带请求的示范都确实请求了自己缺少的物品。',
        '旧报告原文保留，这里给出更正。AutoFulfill开发完成率显著下降与模型不主动请求的观察不因此作废，但“因为训练从未示范等待时请求”不能再作为机制解释。',
        'AutoFulfill的流程/合法动作集合及状态分布仍未在SFT中训练；哪些分布变化造成失败需要另行控制实验。目前只称流程迁移失败或流程依赖，不能说已识别其因果机制，也不能断言SFT完全没有学到任何可迁移协调能力。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
