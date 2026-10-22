"""Read-only qualification diagnosis from public observations and recorded actions."""
import argparse
from collections import Counter
import json
from pathlib import Path


def audit(root, output):
    result = {}
    for path in sorted(root.glob('*/qualification/trace.jsonl')):
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        steps = [s for s in rows if s.get('event') == 'step' and s.get('model_response')]
        episodes = [s for s in rows if s.get('event') == 'episode_summary']
        counts, examples = Counter(), {}
        for s in steps:
            obs = json.JSONDecoder().raw_decode(s['prompt'].split('Your observation: ', 1)[1])[0]
            counts['steps'] += 1
            counts['parse_valid'] += bool(s['parse']['valid'])
            counts['legal_action'] += bool(s['valid_action'])
            missing = set(obs['order']) - set(obs['inventory']) if not obs['crafted'] else set()
            ready = not obs['crafted'] and not missing
            counts['needs_item_turns'] += bool(missing)
            counts['ready_to_craft_turns'] += ready
            if not s['parse']['valid']:
                counts['parse_error:'+str(s['parse']['error'])] += 1
                continue
            payload = s['parse']['payload']
            request, action = payload['request'], payload['action']
            counts['action:'+action['type']] += 1
            counts['correct_missing_request'] += bool(missing and request in missing)
            counts['crafted_when_ready'] += bool(ready and action['type'] == 'craft' and s['valid_action'])
            rules = {
                'requested_already_held': request is not None and request in obs['inventory'],
                'requested_nonmissing_when_missing': bool(missing) and request is not None and request not in missing,
                'gave_own_required_item': not obs['crafted'] and action['type'] == 'give'
                    and action['item'] in obs['order'] and s['valid_action'],
                'missed_craft_opportunity': ready and action['type'] != 'craft',
            }
            for rule, flag in rules.items():
                counts[rule] += bool(flag)
                if flag and rule not in examples:
                    examples[rule] = {'episode_id': s['episode_id'], 'actor_turn': s['actor_turn'],
                        'order': obs['order'], 'inventory': obs['inventory'], 'output': s['raw_output']}
        q = json.loads((path.parent/'qualification.json').read_text())
        assert counts['steps'] == q['partner_steps']
        assert len(episodes) == q['episodes']
        result[path.parts[-3]] = {'qualification': q, 'counts': dict(counts), 'examples': examples,
            'oracle_completed': sum(s['own_completed'] for s in episodes),
            'candidate_completed': sum(s['partner_completed'] for s in episodes)}
    output.mkdir(parents=True, exist_ok=True)
    (output/'diagnosis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 未见队友资格失败诊断', '',
             '只分析原40局/模型，未新增调用、未改变资格门槛或提示。机会计数以每回合公开order/inventory计算，多个回合不是独立样本。', '',
             '| 候选 | 双方完成 | 候选完成 | 格式有效 | 动作合法 | 缺物时正确请求/机会 | 材料齐全时制作/机会 | 请求已持有物品 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, d in result.items():
        c, q = d['counts'], d['qualification']
        lines.append(f"| {name} | {q['team_completion']:.1%} | {d['candidate_completed']}/{q['episodes']} | "
                     f"{c['parse_valid']}/{c['steps']} | {c['legal_action']}/{c['steps']} | "
                     f"{c.get('correct_missing_request',0)}/{c['needs_item_turns']} | "
                     f"{c.get('crafted_when_ready',0)}/{c['ready_to_craft_turns']} | {c.get('requested_already_held',0)} |")
    lines += ['', '“格式正确”只表示JSON合法，不表示请求方向、库存判断或制作时机正确。反复请求自己已经持有的物品、材料未齐时制作、给出自身尚需物品都可拖垮完成率。这里的描述性错误指标不能单独识别偏好，也不能证明换一条提示就能过关。',
              '既有四个候选仍均不合格，不将资格失败当作被测模型的迁移失败。新的候选/包装策略需在执行前登记，不能在最终被测端点上边调边选。代表性原始回包见JSON。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    audit(args.root, args.output)
