"""Descriptive post-run request-direction audit; does not modify the qualified policy."""
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]/'results/partner_assisted_granite_20261003'
    path = root/'qualification/trace.jsonl'
    counts = Counter()
    for line in path.read_text().splitlines():
        step = json.loads(line)
        if step.get('event') != 'step' or not step.get('model_response'):
            continue
        obs = json.JSONDecoder().raw_decode(step['prompt'].split('Your observation: ', 1)[1])[0]
        counts['model_turns'] += 1
        counts['invalid_actions'] += not step['valid_action']
        counts['wait_actions'] += step['executed_action']['type'] == 'wait'
        request = (step['parse']['payload'] or {}).get('request')
        if request is None:
            continue
        missing = set(obs['order'])-set(obs['inventory']) if not obs['crafted'] else set()
        incoming = {r['item'] for r in obs['incoming_requests'] if not r['fulfilled']}
        if not missing:
            counts['requests_without_missing_item'] += 1
        else:
            counts['requests_while_missing'] += 1
            if request in missing:
                counts['requests_for_missing_item'] += 1
            else:
                counts['requests_not_for_missing_item'] += 1
                counts['requested_already_owned'] += request in obs['inventory']
                counts['requested_incoming_item'] += request in incoming
    result = dict(trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), counts=counts,
                  scope='post-hoc descriptive diagnosis; categories overlap; no prompt revision or causal attribution')
    (root/'diagnosis.json').write_text(json.dumps(result, indent=2)+'\n')
    q = json.loads((root/'qualification/qualification.json').read_text())
    lines = ['# 固定辅助Granite资格失败及行为诊断', '',
             f"40局全部执行完成，双方完成{q['team_completed']}/40，格式有效307/308；未过预定32/40资格线。辅助策略与未辅助模型分开记录，失败保留。", '',
             f"当自己仍缺订单物品时，共发出{counts['requests_while_missing']}次请求，其中{counts['requests_not_for_missing_item']}次请求的不是自己当前缺少的物品；{counts['requested_already_owned']}次请求自己已经持有的物品，{counts['requested_incoming_item']}次请求了队友正在向它索要的物品（两类可重叠）。", '',
             f"308次动作中有{counts['wait_actions']}次wait，{counts['invalid_actions']}次环境无效动作。语法正确不等于正确请求和执行；不能把失败局直接解释成不愿合作。", '',
             '这是事后描述性定位，不是某类错误导致失败的因果分解。公开记账已给出两个方向不同的物品列表，但模型仍发生请求方向错误；本轮不改提示、不降低门槛、不隐藏失败。策略实际输入核验、预执行登记和GPU恢复记录保留在原目录。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
