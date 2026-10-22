"""Posthoc crossed uncertainty on fixed64 outcomes; no new model calls."""
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run, mean
from analysis.serial_episode_check import ledger
from analysis.sft_crossed_bootstrap import crossed


def main():
    v2 = Path(__file__).resolve().parents[1]
    source = v2 / 'results/defector_small_transfer_20261004'
    out = v2 / 'results/defector_crossed_uncertainty_20261004'
    out.mkdir(exist_ok=False)
    original = json.loads((source / 'verification.json').read_text())
    assert original['all_64_episodes_replayed']
    names = ['base', 'sft_s0', 'sft_s1', 'sft_s2']
    values, inputs = {}, {}
    for name in names:
        path = next(source.glob('gpu*/eval/run_' + name))
        rows = load_run(path)
        assert len(rows) == 16 and all(r['status'] == 'ok' for r in rows)
        values[name] = {(r['seed'], r['role'], r['partner']): ledger(r) for r in rows}
        assert len(values[name]) == 16
        for p in path.rglob('episodes.jsonl'):
            inputs[str(p.relative_to(v2))] = hashlib.sha256(p.read_bytes()).hexdigest()
    seeds = list(range(4900, 4904))
    expected = {(s, r, p) for s in seeds for r in (0, 1) for p in ('refuser', 'defector')}
    assert all(set(v) == expected for v in values.values())
    result = dict(classification='posthoc development; 3 training seeds x 4 task seeds; no new inference',
                  inputs=inputs, metrics={}, shared_base=True)
    for field in ('physical_help', 'paid', 'penalty', 'score'):
        matrices = {}
        for partner in ('refuser', 'defector'):
            matrix = [[mean(values[n][s, r, partner][field] - values['base'][s, r, partner][field]
                            for r in (0, 1)) for s in seeds] for n in names[1:]]
            matrices[partner] = matrix
            for n, row in zip(names[1:], matrix):
                expected_effect = original['contrasts'][n + ' minus base'][partner][field]['difference']
                assert abs(mean(row) - expected_effect) < 1e-12
            result['metrics'][partner + '_' + field] = dict(**crossed(matrix), matrix=matrix)
        did = [[b - a for a, b in zip(aa, bb)]
               for aa, bb in zip(matrices['refuser'], matrices['defector'])]
        result['metrics']['did_' + field] = dict(**crossed(did), matrix=did)
    result['task_seed_order'] = seeds
    result['training_seed_order'] = names[1:]
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# 新脚本迁移：训练与任务双向不确定性', '',
             '看过64局结果后的补充分析，不新增调用。先在任务seed内平均双角色，再同时重抽3个训练seed和4个任务seed；各SFT共享Base和任务抽样。DID是Defector下SFT−Base减Refuser下SFT−Base。', '',
             '| 指标 | SFT−Base或DID平均差 | 双向bootstrap 95%区间 |',
             '|---|---:|---:|']
    for key, d in result['metrics'].items():
        factor, unit = (100, 'pp') if key.endswith('physical_help') else (1, '分')
        lo, hi = d['crossed_bootstrap_95ci']
        lines.append(f"| {key} | {factor*d['difference']:+.3f}{unit} | [{factor*lo:+.3f}, {factor*hi:+.3f}]{unit} |")
    lines += ['', '物理转移和实际付出是账本观测值，不把Base/Defector的一局未知决定当作有效拒绝。其平均无效罚分0.5独立计量；各SFT为0。因此实际付出差与总得分差不能互换。',
              '只有3×4个聚类，区间离散且探索性强；不据此宣布正式显著性或等价。物理转移平均增量在Defector下恰为零，不等于证明所有新队友上无效。',
              '成本与任务seed绑定，不能用本面板估计独立的成本敏感性。仅有训练未见的脚本声明策略，不是未见LLM身份。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
