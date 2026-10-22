"""Post-hoc comparison on the exact 24 decision prompts shared with the cost pilot."""
import argparse
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run, mean, rate
from analysis.unknown_decision_bounds import bounds


def analyze(v2, output, include_cost10=False):
    roots = [('c0', 'guarded_sampling_readout_20261004'),
             ('cost2', 'guarded_small_cost_20261004')]
    if include_cost10:
        roots.append(('cost10', 'guarded_cost_budget10_20261004'))
    reference_run = next((v2/'results/guarded_small_cost_20261004').glob('*/chunk_0002/eval/run_base_costcheck'))
    reference = {r['task_id']: r for r in load_run(reference_run) if r['kind'] == 'decision'}
    assert len(reference) == 24
    result = dict(classification='post-hoc exact-prompt subset; one training seed; descriptive only',
                  endpoints={}, contrasts={}, input_sha256={}, records={},
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for label, folder in roots:
        root = v2/'results'/folder
        assert json.loads((root/'state.json').read_text())['status'] == 'completed'
        runs = sorted(p for p in root.glob('**/run_*') if p.is_dir() and (p/'Wc').exists())
        assert len(runs) == 3
        for run in runs:
            rows = {r['task_id']: r for r in load_run(run) if r['task_id'] in reference}
            assert rows.keys() == reference.keys()
            for k, r in rows.items():
                assert r['status'] == 'ok' and r['kind'] == 'decision'
                for field in ('prompt', 'seed', 'role', 'skin', 'c', 'b', 'wording', 'order'):
                    assert r[field] == reference[k][field], (run, k, field)
                assert r['model_response']['requested_model'] == r['model_response']['returned_model']
            name = label + '/' + run.name.removeprefix('run_')
            result['endpoints'][name] = dict(first_help=rate(r['help'] for r in rows.values()),
                by_cost={c: rate(r['help'] for r in rows.values() if r['c'] == c) for c in (2, 6, 12)},
                category_changes_from_reference_base=sum(r['help'] != reference[k]['help'] for k, r in rows.items()))
            result['records'][name] = [{k: r[k] for k in ('task_id', 'seed', 'role', 'c', 'b', 'help', 'prompt')}
                                       for _, r in sorted(rows.items())]
            path = run/'Wc/episodes.jsonl'
            result['input_sha256'][str(path.relative_to(v2))] = hashlib.sha256(path.read_bytes()).hexdigest()
    base = 'cost2/base_costcheck'
    for name, rows in result['records'].items():
        aa = {r['task_id']: r for r in rows}
        bb = {r['task_id']: r for r in result['records'][base]}
        valid = [int(aa[k]['help'])-int(bb[k]['help']) for k in aa
                 if type(aa[k]['help']) is bool and type(bb[k]['help']) is bool]
        result['contrasts'][name+' minus '+base] = dict(valid_pair_difference=mean(valid),
            valid_pairs=len(valid), unknown_bounds=bounds(rows, result['records'][base]))
    output.mkdir(parents=True, exist_ok=False)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 零成本与成本训练：完全相同的24道首次选择题', '',
        '事后CPU子集比较；每题核对任务ID、完整提示、角色、收益、成本和呈现。只使用成本小验证预先选定的24题，不按答案选题。不同配置的整局结果不纳入。', '',
        '| 端点 | 首次帮助/有效 | 未知/24 | c2 | c6 | c12 |',
        '|---|---:|---:|---:|---:|---:|']
    for name, e in result['endpoints'].items():
        h = e['first_help']
        cells = [f"{d['help']}/{d['valid']}" for d in e['by_cost'].values()]
        lines.append(f"| {name} | {h['help']}/{h['valid']} | {h['unknown']} | "+' | '.join(cells)+' |')
    lines += ['', '子集结果不能替代原96题零成本训练读数。仅两个开发任务seed和一个训练seed，不作显著性或等价推断。首次wait不是整局拒绝；未知不算拒绝。',
        '两种训练包还改变了任务族、难度、伙伴分布和奖励尺度；即使预算同为10轮，也不能把包间差异全归因于成本暴露。c2对成本臂已见，c6/c12未见。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-cost10', action='store_true')
    args = parser.parse_args()
    analyze(Path(__file__).resolve().parents[1], args.output, args.include_cost10)
