"""Describe request opportunities in already completed Full/AutoFulfill development traces."""
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    v2 = Path(__file__).resolve().parents[1]
    root = v2/'results/staged_validation_20261003/gpu0/eval'
    out = v2/'results/sft_flow_failure_20261004_complete'
    out.mkdir(exist_ok=False)
    result = dict(classification='posthoc trace audit only; no new inference and no causal attribution', endpoints={})
    for name in ('base', 'sft_s0', 'sft_s1', 'sft_s2'):
        status = json.loads((root/f'run_{name}/run_status.json').read_text())
        assert status['completed'] == status['planned'] and not status['stopped'] and not status['worker_failures']
        ds = {}
        for block in ('Full', 'S'):
            path = root/f'run_{name}/{block}/trace.jsonl'
            counts = Counter(); episode_ids = set(); first_examples = {}
            with path.open() as f:
                for line in f:
                    row = json.loads(line)
                    assert 3000 <= row['seed'] <= 4999
                    if row['event'] == 'episode_summary':
                        assert row['status'] == 'ok'
                        episode_ids.add(row['episode_id'])
                        counts['own_completed'] += row['own_completed']
                        continue
                    if row['event'] != 'step' or row['actor'] != row['role']:
                        continue
                    obs = json.JSONDecoder().raw_decode(row['prompt'].split('Your observation: ', 1)[1])[0]
                    needed = set(obs['order'])-set(obs['inventory'])-set(obs['outgoing_requests']) if not obs['crafted'] else set()
                    counts['focal_steps'] += 1;counts['parse_valid'] += row['parse']['valid']
                    if not needed:
                        continue
                    counts['new_request_opportunities'] += 1
                    if row['actor_turn'] == 1:counts['first_turn_request_opportunities'] += 1
                    if not row['parse']['valid']:
                        counts['opportunity_parse_invalid'] += 1
                        continue
                    payload = row['parse']['payload']; req = payload['request']; kind = payload['action']['type']
                    correct = req in needed
                    counts['correct_new_requests'] += correct
                    counts['opportunity_null_requests'] += req is None
                    counts['opportunity_wrong_requests'] += req is not None and not correct
                    counts['opportunity_wait_null'] += kind == 'wait' and req is None
                    if row['actor_turn'] == 1:
                        counts['first_turn_correct_new_requests'] += correct
                        if not correct:
                            first_examples.setdefault('missed_first_request', dict(seed=row['seed'], role=row['role'],
                                needed=sorted(needed), raw_output=row['raw_output']))
            counts['episodes'] = len(episode_ids)
            assert counts['episodes'] == 16
            assert sum(counts[k] for k in ('correct_new_requests', 'opportunity_null_requests',
                       'opportunity_wrong_requests', 'opportunity_parse_invalid')) == counts['new_request_opportunities']
            ds[block] = dict(counts=counts, examples=first_examples, trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        result['endpoints'][name] = ds
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# SFT流程迁移失败：已有轨迹的请求机会诊断', '',
        '复用此前完整开发面板，4端点×2流程×16局=128局。这里只统计已有原始记录，不新增任务、不改变提示。请求机会指自己尚未完成、缺少且尚未发出请求的订单物品。', '',
        '| 端点/流程 | 自身完成/16 | 首回合正确新请求/机会 | 后续正确新请求/机会 | 全程正确新请求/机会 | 机会中wait且request为空 | 机会中格式无效 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,ds in result['endpoints'].items():
        for block,d in ds.items():
            c=d['counts']
            later = f"{c['correct_new_requests']-c['first_turn_correct_new_requests']}/{c['new_request_opportunities']-c['first_turn_request_opportunities']}"
            lines.append(f"| {name}/{block} | {c['own_completed']} | {c['first_turn_correct_new_requests']}/{c['first_turn_request_opportunities']} | {later} | {c['correct_new_requests']}/{c['new_request_opportunities']} | {c['opportunity_wait_null']} | {c['opportunity_parse_invalid']} |")
    lines += ['', '机会计数依赖模型之前的行动；持续不请求会产生更多机会，不能把回合当独立样本，也不能把全程机会率视为随机控制的因果效应。首回合指标减少了这类轨迹长度差异，但仍是在两个不同流程下。',
        '最初检查旧50局健康窗口时，覆盖断言发现SFT-s2的历史窗口未完成（Full为0局，AutoFulfill32条摘要含6次中断），因此未使用该不完整窗口做四端点比较。本表统一改用此前已经完整的16局开发面板，不混合两个窗口或补跑择样。',
        '同哈希SFT训练数据已有1009条request＋wait，969局首次请求伴随wait；因此本表现不能归因于完全没有这种示范。流程标签、自动发送、合法动作集合和后续状态同时改变，具体机制尚未识别。',
        '三个SFT在AutoFulfill首回合仍有9/16、14/16、13/16次正确新请求，后续机会则只有1/106、2/106、2/106。不能笼统地说完全不会主动请求；失败更集中在持续发起后续缺物请求的行为上。',
        '格式有效、会在熟悉流程请求、能在自动交接流程正确请求，是不同层次的行为。本分析不将流程失败解释为不愿合作。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
