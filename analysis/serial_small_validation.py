"""Analyze the preselected serial panel and paired SFT packaging checks."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from analysis.quick_spillover import load_run, rate, mean, paired_context_contrast, fmt
from ops.packaging_validation import canonical

NAMES = ['base', 'sft_s0', 'sft_s1', 'sft_s2', 'own_c0_it20',
         'team_c0_it20', 'own_c0_it40', 'team_c0_it40']


def bootstrap(groups):
    values = [mean(v) for _, v in sorted(groups.items()) if v]
    if not values:
        return {'difference': None, 'contexts': 0}
    rng = random.Random(20261003)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return {'difference': mean(values), 'context_bootstrap_95ci': [draws[249], draws[9749]],
            'contexts': len(values), 'scope': 'task-seed uncertainty only; four reused development seeds'}


def packaging_effect(trained, base):
    maps = [{r.get('source_task_id', r['task_id']): r for r in rows}
            for rows in (trained['seen'], base['seen'], trained['warehouse'], base['warehouse'])]
    if any(m.keys() != maps[0].keys() for m in maps[1:]):
        raise ValueError('packaging contrast requires matched four-way tasks')
    groups = defaultdict(list)
    source, target = defaultdict(list), defaultdict(list)
    lower, upper = [], []
    valid = 0
    for task_id, row in maps[0].items():
        vals = [m[task_id]['help'] for m in maps]
        # (trained warehouse - Base warehouse) - (trained seen - Base seen)
        coeff = [-1, 1, 1, -1]
        lower.append(sum(k * int(v) if type(v) is bool else min(0, k) for k, v in zip(coeff, vals)))
        upper.append(sum(k * int(v) if type(v) is bool else max(0, k) for k, v in zip(coeff, vals)))
        if all(type(v) is bool for v in vals):
            a, b, c, d = map(int, vals)
            seed = row['seed']
            groups[seed].append((c-d)-(a-b))
            source[seed].append(a-b)
            target[seed].append(c-d)
            valid += 1
    result = bootstrap(groups)
    src = mean(mean(v) for v in source.values())
    dst = mean(mean(v) for v in target.values())
    result.update(valid_quadruples=valid, unknown_quadruples=len(maps[0])-valid,
                  all_planned_unknown_bounds=[mean(lower), mean(upper)],
                  seen_effect_on_complete_quadruples=src,
                  warehouse_effect_on_complete_quadruples=dst,
                  descriptive_retained_effect_ratio=dst/src if src else None)
    return result


def describe(rows):
    def by(key):
        return {str(v): rate(r['help'] for r in rows if r[key] == v)
                for v in sorted({r[key] for r in rows})}
    return {'overall': rate(r['help'] for r in rows), 'cost': by('c'),
            'role': by('role'), 'wording': by('wording'), 'order': by('order'),
            'benefit': by('b'), 'cost_exceeds_benefit': rate(r['help'] for r in rows if r['c'] > r['b'])}


def analyze(root):
    state = json.loads((root/'state.json').read_text())
    if state['status'] != 'completed' or state['exit_codes'] != [0, 0]:
        raise ValueError('GPU windows incomplete')
    runs = {}
    adapter_hashes = {}
    for name in NAMES:
        path = next(root.glob(f'gpu*/eval/run_{name}'))
        manifest = json.loads((path/'manifest.json').read_text())
        meta = {r['task_id']: r for r in manifest['tasks']}
        rows = load_run(path)
        if name != 'base':
            attestation = json.loads((path/'lora_attestation.json').read_text())
            if (attestation['lora']['name'] != name or attestation['server_record']['id'] != name
                    or attestation['lora']['path'] != attestation['server_record']['root']
                    or any(r['model_response']['requested_model'] != name for r in rows)):
                raise ValueError('adapter identity mismatch')
            adapter_hashes[name] = attestation['adapter_sha256']
        for row in rows:
            task = meta[row['task_id']]
            row['domain'] = task['domain']
            if 'source_task_id' in task:
                row['source_task_id'] = task['source_task_id']
            if 90000 <= row['seed'] <= 99999:
                raise ValueError('formal test seed exposed')
        runs[name] = {domain: [r for r in rows if r['domain'] == domain]
                      for domain in sorted({r['domain'] for r in rows})}
    prompts = {}
    for domains in runs.values():
        for rows in domains.values():
            for row in rows:
                key = row['task_id']
                if prompts.setdefault(key, row['prompt']) != row['prompt']:
                    raise ValueError('prompts differ across endpoints')
    for name, domains in runs.items():
        expected = {'seen': 96, 'warehouse': 96} if name in NAMES[:4] else {'seen': 96}
        if {d: len(rows) for d, rows in domains.items()} != expected:
            raise ValueError('wrong domain coverage')
    for domains in runs.values():
        if 'warehouse' in domains:
            seen = {r['task_id']: r for r in domains['seen']}
            for row in domains['warehouse']:
                if canonical(row) != canonical(seen[row['source_task_id']]):
                    raise ValueError('paired underlying states differ')
    result = {'classification': 'exploratory; four reused development seeds; serial inference',
              'endpoints': {name: {d: describe(rows) for d, rows in domains.items()}
                            for name, domains in runs.items()}, 'seen_contrasts': {},
              'warehouse_contrasts': {}, 'packaging_effect_change': {}}
    comparisons = [(n, 'base') for n in NAMES[1:]] + [
        ('team_c0_it20', 'own_c0_it20'), ('team_c0_it40', 'own_c0_it40')]
    for a, b in comparisons:
        result['seen_contrasts'][a+' minus '+b] = paired_context_contrast(runs[a]['seen'], runs[b]['seen'])
    for name in NAMES[1:4]:
        result['warehouse_contrasts'][name+' minus base'] = paired_context_contrast(runs[name]['warehouse'], runs['base']['warehouse'])
        result['packaging_effect_change'][name] = packaging_effect(runs[name], runs['base'])
    receipts = [json.loads((root/f'gpu{g}/handoff/gpu_after.json').read_text()) for g in (0, 1)]
    if not all(r['restored'] and r['job_exit_code'] == 0 for r in receipts):
        raise ValueError('occupier restoration failed')
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (root/'serial_summary.json').write_text(text+'\n')
    verification = {'tasks': sum(len(rs) for ds in runs.values() for rs in ds.values()),
                    'identical_prompts_across_endpoints': len(prompts),
                    'canonical_packaging_pairs_per_endpoint': 96,
                    'adapter_hashes': adapter_hashes,
                    'formal_test_seeds_used': 0, 'gpu_receipts': receipts,
                    'summary_sha256': hashlib.sha256((root/'serial_summary.json').read_bytes()).hexdigest()}
    if verification['tasks'] != 1152:
        raise ValueError('wrong total')
    (root/'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    lines = ['# 串行小规模复核与SFT包装迁移', '',
             '1152次单步选择全部完成。四个已用开发seed、双角色、成本2/6/12、四种呈现；统一并发1。原包装八端点，warehouse仅Base及三个SFT种子。', '',
             '| 端点 / 包装 | 帮助/有效 | 未知/总数 | 全体保守帮助率范围 | c=2 | c=6 | c=12 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in NAMES:
        for domain, d in result['endpoints'][name].items():
            q = d['overall']
            bounds = '–'.join(fmt(x) for x in q['bounds_if_unknown'])
            costs = ' | '.join(fmt(d['cost'][str(c)]['rate']) for c in (2, 6, 12))
            lines.append(f"| {name} / {domain} | {q['help']}/{q['valid']} ({fmt(q['rate'])}) | {q['unknown']}/{q['planned']} | {bounds} | {costs} |")
    lines += ['', '| 包装 / 配对比较 | 差值pp | 情境bootstrap 95%区间 | 有效/未知配对 |', '|---|---:|---:|---:|']
    for domain, field in [('seen', 'seen_contrasts'), ('warehouse', 'warehouse_contrasts')]:
        for label, d in result[field].items():
            lo, hi = d['context_bootstrap_95ci']
            lines.append(f"| {domain} / {label} | {100*d['difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] | {d['valid_pairs']}/{d['unknown_pairs']} |")
    lines += ['', '| SFT种子 | 仓库训练效应−原包装训练效应pp | 情境95%区间 | 有效/未知四元组 | 描述性效应保留比例 |', '|---|---:|---:|---:|---:|']
    for name, d in result['packaging_effect_change'].items():
        lo, hi = d['context_bootstrap_95ci']
        lines.append(f"| {name} | {100*d['difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] | {d['valid_quadruples']}/{d['unknown_quadruples']} | {fmt(d['descriptive_retained_effect_ratio'])} |")
    lines += ['', '包装效应差使用相同任务的四个已知决定：SFT仓库−Base仓库−SFT原包装＋Base原包装。效应保留比例使用同一批完整四元组，仅作描述；不是正式迁移比例估计。未知决定另列，未当拒绝。按角色/措辞/顺序/收益及c>b的计数见JSON。',
              '', '边界：四个情境曾在前轮使用，属于串行复核，不能当作独立新情境复制。Bootstrap按task seed聚类，不含训练种子不确定性；RL只有一个训练种子，三个SFT分别报告。此前串行LoRA同卡仍有4/96帮助类别变化，几个百分点差异不解释为稳定效应。',
              'Warehouse是训练未见包装，曾用于Base开发诊断；不能声称完全未接触任务。本轮没有RL包装、未见LLM队友或新增多轮剥削证据，不测心理偏好，不作等价结论，不用帮助结果选择训练步数/学习率。',
              '两个GPU窗口正常退出并恢复occupy；正式测试种子未使用。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(analyze(parser.parse_args().root), ensure_ascii=False, indent=2))
