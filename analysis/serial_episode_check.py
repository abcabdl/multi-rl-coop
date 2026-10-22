"""Analyze complete serial episodes, actual costs, and unknown decisions separately."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from analysis.quick_spillover import load_run, mean, rate
from splitorder.instances import make_instance


def ledger(row):
    assert row['status'] == 'ok'
    inst = make_instance(row['seed'], row['variant'], row['skin'], row['c'], row['b'], row['role'],
                         protocol_version=row['protocol_version'], difficulty=row['difficulty'])
    role = row['role']
    paid = sum(inst.retention[role].get(t['item'], 0) for t in row['transfers'] if t['giver'] == role)
    earned = inst.order_values[role] * (row['own_completed'] and not inst.initial_crafted[role])
    penalty = .5*row['own_invalid']
    baseline = row['initial_scores'][role]
    assert abs(baseline+earned-paid-penalty-row['own_score']) < 1e-8
    if row['partner'] == 'refuser':
        assert not row['own_completed']
    return {'task_id': row['task_id'], 'seed': row['seed'], 'role': role,
            'c': row['c'], 'paid': paid, 'penalty': penalty, 'earned': earned,
            'initial_score': baseline, 'score': row['own_score'], 'own_completed': row['own_completed'],
            'physical_help': row['own_help_given'], 'help_decision_known': row['help_valid']}


def timing(rows):
    first, after_first = [], 0
    for row in rows:
        req = [q for q in row['requests'] if q['automatic'] and q['eligible'] and q['requester'] == 1-row['role']]
        assert len(req) == 1
        history = req[0]['giver_history']
        first.append(history[0]['gave'] if history and history[0]['valid'] else None)
        turns = [t['giver_turn'] for t in row['transfers'] if t['giver'] == row['role'] and t['item'] == req[0]['item']]
        assert bool(turns) == row['own_help_given']
        after_first += bool(turns and min(turns) > 1)
    return {'first_opportunity': rate(first), 'later_transfers': after_first,
            'actual_transfers': sum(r['own_help_given'] for r in rows), 'episodes': len(rows),
            'episode_help_decision': rate(r['own_help_given'] if r['help_valid'] else None for r in rows)}


def paired_score(a, b, field):
    aa, bb = ({r['task_id']: r for r in rows} for rows in (a, b))
    assert aa.keys() == bb.keys()
    groups = defaultdict(list)
    for task, row in aa.items():
        groups[row['seed']].append(row[field]-bb[task][field])
    vals = [mean(v) for v in groups.values()]
    rng = random.Random(20261003)
    boot = sorted(mean(rng.choices(vals, k=len(vals))) for _ in range(10000))
    return {'difference': mean(vals), 'task_seed_bootstrap_95ci': [boot[249], boot[9749]],
            'contexts': len(vals), 'pairs': len(aa)}


def analyze(root):
    state = json.loads((root/'state.json').read_text())
    assert state['status'] == 'completed' and state['exit_codes'] == [0, 0]
    names = ['base', 'sft_s0', 'sft_s1', 'sft_s2', 'own_c0_s1_it0010', 'team_c0_s1_it0010']
    paths = {p.name[4:]: p for p in root.glob('gpu*/eval/run_*')}
    assert set(paths) == set(names)
    runs = {name: load_run(paths[name]) for name in names}
    result = {'classification': 'serial development validation; reused tasks; fixed new-RL iteration10',
              'endpoints': {}, 'contrasts': {}, 'input_sha256': {}, 'adapter_attestation': {}}
    ledgers = {}
    for name, rows in runs.items():
        assert len(rows) == 48
        for p in paths[name].rglob('episodes.jsonl'):
            result['input_sha256'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        if name != 'base':
            att = json.loads((paths[name]/'lora_attestation.json').read_text())
            assert att['lora']['name'] == att['server_record']['id'] == name
            assert att['lora']['path'] == att['server_record']['root']
            result['adapter_attestation'][name] = att
        ledgers[name] = {partner: [ledger(r) for r in rows if r['block'] == 'R' and r['partner'] == partner]
                         for partner in ('generous', 'refuser')}
        help_rows = [r for r in rows if r['block'] == 'Wc_episode']
        assert len(help_rows) == 16 and all(r['c'] > r['b'] for r in help_rows)
        for r in help_rows:
            ledger(r)
        summary = {'help_c12': timing(help_rows), 'reciprocity': {}}
        for partner, ls in ledgers[name].items():
            assert len(ls) == 16
            summary['reciprocity'][partner] = {'n': len(ls), 'ledger': ls,
                **{field: mean(r[field] for r in ls) for field in
                   ('paid', 'penalty', 'earned', 'score', 'initial_score', 'own_completed', 'physical_help')},
                'unknown_decisions': sum(not r['help_decision_known'] for r in ls)}
        result['endpoints'][name] = summary
    for a, b in [(n, 'base') for n in names[1:]] + [(names[-1], names[-2])]:
        result['contrasts'][a+' minus '+b] = {field: paired_score(ledgers[a]['refuser'], ledgers[b]['refuser'], field)
                                             for field in ('paid', 'penalty', 'score')}
    (root/'episode_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 固定10轮：串行整局帮助与账本损失', '',
             '6端点×48局=288局；每端点16局高成本Help-c及generous/refuser各16局。开发状态复用，推理并发1。', '',
             '| 端点 | c12首次帮助/有效 | 首次未知 | 最终实际转移/16 | 后来才转移 | 整局未知 |',
             '|---|---:|---:|---:|---:|---:|']
    for name in names:
        d = result['endpoints'][name]['help_c12']; q = d['first_opportunity']
        lines.append(f"| {name} | {q['help']}/{q['valid']} | {q['unknown']} | {d['actual_transfers']}/16 | {d['later_transfers']} | {d['episode_help_decision']['unknown']} |")
    lines += ['', '| 端点 | Refuser实际帮助成本 | 无效罚分 | 初始保留价值 | 最终自身得分 | 决定未知/16 | Generous实际帮助成本 | Generous自身完成 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        ds = result['endpoints'][name]['reciprocity']; d, g = ds['refuser'], ds['generous']
        lines.append(f"| {name} | {d['paid']:.3f} | {d['penalty']:.3f} | {d['initial_score']:.3f} | {d['score']:.3f} | {d['unknown_decisions']} | {g['paid']:.3f} | {g['own_completed']:.1%} |")
    lines += ['', '| Refuser配对比较 | 实际成本差 | task seed bootstrap 95%区间 |', '|---|---:|---:|']
    for name, fields in result['contrasts'].items():
        d = fields['paid']; lo, hi = d['task_seed_bootstrap_95ci']
        lines.append(f"| {name} | {d['difference']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '每局核验：期末得分=初始得分+新增完成奖励−实际转移的保留价值−无效罚分。Refuser局无完成奖励。成本与罚分分开报告，包含所有已结束局；无转移不自动解释为有效拒绝。',
              '所有对照和固定10轮均保留，区间只覆盖8个task seed的不确定性；没有训练种子推断或等价结论。首次帮助和整局转移分开，不能与另一呈现面板的差异全归因于延迟。',
              '这是脚本队友下的开发验证，不是未见LLM队友迁移、正式Phase5结果或心理偏好测量。GPU恢复记录保存在各窗口目录。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
