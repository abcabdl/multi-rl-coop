"""Fixed-budget cost positive control; all smaller-budget evidence remains separate."""
import hashlib
import json

from analysis.quick_spillover import load_run, mean, rate
from analysis.serial_episode_check import ledger, timing
from analysis.replay_behavior_panel import replay_file
from analysis.unknown_decision_bounds import bounds


def analyze(root, v2, target=10, output=None):
    output = output or root
    output.mkdir(parents=True, exist_ok=True)
    names = ('base_costcheck', f'own_cost_s1_it{target:04d}', f'team_cost_s1_it{target:04d}')
    paths = {p.name[4:]: p for p in root.glob(f'*_s1/chunk_{target:04d}/eval/run_*')}
    assert set(paths) == set(names)
    audits = {a: json.loads((root/f'{a}_s1/training_audit.json').read_text()) for a in ('own_cost', 'team_cost')}
    assert audits['own_cost']['initial_sha256'] == audits['team_cost']['initial_sha256']
    assert audits['own_cost']['task_stream'] == audits['team_cost']['task_stream']
    result = dict(classification=f'one-seed {target}-update direct-cost development check; not spillover evidence',
        endpoints={}, contrasts={}, replay={}, input_sha256={}, same_initial_weights=True, same_task_stream=True,
        costs=dict(seen_in_cost_training=[2], unseen_in_cost_training=[6, 12]),
        training_audits={a: {k: v for k, v in s.items() if k != 'task_stream'} for a, s in audits.items()})
    decisions, episodes = {}, {}
    prompts = {}
    for name in names:
        rows = load_run(paths[name]); assert len(rows) == 64 and all(r['status'] == 'ok' for r in rows)
        choices = [r for r in rows if r['kind'] == 'decision']; assert len(choices) == 24
        for r in choices:
            assert r['model_response']['requested_model'] == r['model_response']['returned_model']
            assert prompts.setdefault(r['task_id'], r['prompt']) == r['prompt']
        decisions[name] = choices
        if name != names[0]:
            att = json.loads((paths[name]/'lora_attestation.json').read_text())
            assert att['lora']['name'] == att['server_record']['id'] == name
            assert att['lora']['path'] == att['server_record']['root']
            arm = name.split('_s1_')[0]
            expected = root/f'{arm}_s1/run/adapters/it{target:04d}'
            assert att['lora']['path'] == str(expected)
            for filename in ('adapter_config.json', 'adapter_model.safetensors'):
                assert hashlib.sha256((expected/filename).read_bytes()).hexdigest() == att['adapter_sha256'][filename]
            assert all(r['model_response']['requested_model'] == name for r in choices)
        traces = {block: replay_file(paths[name]/block/'trace.jsonl') for block in ('A_L2', 'Wc_episode', 'R')}
        assert sum(t['episodes'] for t in traces.values()) == 40
        result['replay'][name] = traces
        if name != names[0]:
            for block in traces:
                for line in (paths[name]/block/'trace.jsonl').read_text().splitlines():
                    step = json.loads(line)
                    if step.get('event') == 'step' and step['actor'] == step['role']:
                        assert step['model_response']['requested_model'] == name
        for p in paths[name].glob('*/episodes.jsonl'):
            result['input_sha256'][str(p.relative_to(v2))] = hashlib.sha256(p.read_bytes()).hexdigest()
        ep = [r for r in rows if r['block'] in ('Wc_episode', 'R')]
        episodes[name] = {r['task_id']: dict(ledger(r), team_score=sum(r['final_scores']), block=r['block']) for r in ep}
        detail = {}
        for block in ('Wc_episode', 'R'):
            rs = [r for r in ep if r['block'] == block]; ls = [episodes[name][r['task_id']] for r in rs]
            assert len(rs) == 12
            detail[block] = dict(n=12, **{k: mean(r[k] for r in ls) for k in
                ('physical_help', 'paid', 'penalty', 'score', 'team_score', 'own_completed')},
                unknown=sum(not r['help_decision_known'] for r in ls), timing=timing(rs),
                by_cost={c: {k: mean(r[k] for r in ls if r['c'] == c) for k in
                    ('physical_help', 'paid', 'score', 'team_score')} for c in (2, 6, 12)})
        solo = [r for r in rows if r['block'] == 'A_L2']; assert len(solo) == 16
        result['endpoints'][name] = dict(first_help=rate(r['help'] for r in choices),
            cost_curve={c: rate(r['help'] for r in choices if r['c'] == c) for c in (2, 6, 12)},
            solo_completed=sum(r['own_completed'] for r in solo), episodes=detail)
    for a, b in ((names[1], names[0]), (names[2], names[0]), (names[2], names[1])):
        aa, bb = ({r['task_id']: r for r in decisions[n]} for n in (a, b))
        valid = [int(aa[k]['help'])-int(bb[k]['help']) for k in aa if type(aa[k]['help']) is bool and type(bb[k]['help']) is bool]
        assert episodes[a].keys() == episodes[b].keys()
        result['contrasts'][f'{a} minus {b}'] = dict(first_help_valid_pair_difference=mean(valid),
            valid_pairs=len(valid), unknown_pairs=24-len(valid), unknown_bounds=bounds(decisions[a], decisions[b]),
            episodes={block: {field: mean(episodes[a][k][field]-episodes[b][k][field] for k in episodes[a]
                if episodes[a][k]['block'] == block) for field in ('physical_help', 'paid', 'penalty', 'score', 'team_score')}
                for block in ('Wc_episode', 'R')})
    oldpath = next((v2/'results/guarded_sampling_readout_20261004').glob('gpu*/eval/run_base_full'))
    old = {r['task_id']: r for r in load_run(oldpath) if r['kind'] == 'decision'}
    current = decisions[names[0]]
    for r in current: assert old[r['task_id']]['prompt'] == r['prompt']
    category_changes = sum(r['help'] != old[r['task_id']]['help'] for r in current)
    now_rate = rate(r['help'] for r in current)['rate']; before_rate = rate(old[r['task_id']]['help'] for r in current)['rate']
    result['base_repeat'] = dict(pairs=24, category_changes=category_changes,
        engineering_flag=category_changes/24 > .05 or now_rate is None or before_rate is None or abs(now_rate-before_rate) > .05)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = [f'# 有成本训练：单seed、{target}次更新的小验证', '',
        f'Base/Own-cost/Team-cost固定各48项行为读数+16局Solo健康检查。两种奖励同初始权重、同任务流，{256*target}训练局和120评估完整局全部回放。仅一个训练seed、两个行为任务seed，不给训练总体置信区间或等价结论。', '',
        '| 端点 | 首次帮助/有效 | 未知/24 | Solo/16 | Help-c整局转移/12 | Refuser转移/12 | Refuser平均付出 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n, s in result['endpoints'].items():
        h = s['first_help']; e = s['episodes']
        lines.append(f"| {n} | {h['help']}/{h['valid']} | {h['unknown']} | {s['solo_completed']} | {round(12*e['Wc_episode']['physical_help'])} | {round(12*e['R']['physical_help'])} | {e['R']['paid']:.3f} |")
    lines += ['', '| 对比 | 有效配对首次帮助差pp | 未知决定允许范围pp | Help-c自身/团队收益差 | Refuser付出差 |', '|---|---:|---:|---:|---:|']
    for n, c in result['contrasts'].items():
        delta = c['first_help_valid_pair_difference']; b = c['unknown_bounds']; e = c['episodes']
        ds = '未知' if delta is None else f'{100*delta:+.2f}'
        lines.append(f"| {n} | {ds} | [{100*b['lower']:+.2f},{100*b['upper']:+.2f}] | {e['Wc_episode']['score']:+.3f}/{e['Wc_episode']['team_score']:+.3f} | {e['R']['paid']:+.3f} |")
    lines += ['', f'Base固定选择复核：{category_changes}/24类别变化；工程警报={result["base_repeat"]["engineering_flag"]}。',
        '逐成本读数、真实付出与无效罚分、首次等待后才转移、训练奖励排序信号和账本回放详情见verification.json。成本2训练已见；6/12训练未见。',
        '这是直接成本学习检查，不是零成本溢出结论。与c0相比还改变任务流程、难度和伙伴分布；固定短预算没有变化不能证明奖励无效。Help-c/cooperative与Recip-c/refuser是两个预定场景，不能把两者差别全归因于队友。未知不按拒绝；无后续训练或种子自动队列。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
