"""Keep full-sampling behavior, unknown bounds, whole episodes and costs distinct."""
import hashlib
import json

from analysis.quick_spillover import load_run, mean, paired_context_contrast, rate
from analysis.serial_episode_check import ledger, paired_score, timing
from analysis.staged_validation import repeat_check
from analysis.unknown_decision_bounds import bounds


def analyze(out, training, v2):
    state = json.loads((out/'state.json').read_text())
    assert state['status'] == 'completed' and state['exit_codes'] == [0, 0]
    seed=json.loads((training/'state.json').read_text())['seed']
    names = ['base_full', 'own_full10', 'team_full10']
    paths = {p.name[4:]: p for p in out.glob('gpu*/eval/run_*')}
    assert set(paths) == set(names)
    runs = {n: load_run(paths[n]) for n in names}
    decisions = {n: [r for r in runs[n] if r['kind'] == 'decision'] for n in names}
    result = dict(classification=f'full sampling, seed{seed}, lr3e-6, fixed10; development only',
                  endpoints={}, contrasts={}, input_sha256={}, adapter_sha256={})
    prompts = {r['task_id']: r['prompt'] for r in decisions['base_full']}
    ledgers = {}
    for n in names:
        assert len(runs[n]) == 144 and len(decisions[n]) == 96
        assert {r['task_id']: r['prompt'] for r in decisions[n]} == prompts
        for p in paths[n].rglob('episodes.jsonl'):
            result['input_sha256'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        if n != 'base_full':
            arm = f'own_c0_s{seed}' if n == 'own_full10' else f'team_c0_s{seed}'
            att = json.loads((paths[n]/'lora_attestation.json').read_text())
            old = json.loads((training/arm/f'chunk_0010/eval/run_{arm}_it0010/lora_attestation.json').read_text())
            assert att['adapter_sha256'] == old['adapter_sha256']
            assert att['server_record']['id'] == att['lora']['name'] == n
            assert att['server_record']['root'] == att['lora']['path'] == str(training/arm/'checkpoints/it0010')
            result['adapter_sha256'][n] = att['adapter_sha256']
            assert all(r['model_response']['requested_model'] == n for r in decisions[n])
        episodes = [r for r in runs[n] if r['kind'] == 'episode']
        assert len(episodes) == 48
        for r in episodes:
            ledger(r)
        ledgers[n] = {p: [ledger(r) for r in episodes if r['block'] == 'R' and r['partner'] == p]
                      for p in ('generous', 'refuser')}
        help_rows = [r for r in episodes if r['block'] == 'Wc_episode']
        assert len(help_rows) == 16 and all(r['c'] == 12 and r['c'] > r['b'] for r in help_rows)
        ds = dict(first_action=rate(r['help'] for r in decisions[n]),
                  cost_curve={c: rate(r['help'] for r in decisions[n] if r['c'] == c) for c in (2, 6, 12)},
                  help_c12=timing(help_rows), reciprocity={})
        for partner, ls in ledgers[n].items():
            assert len(ls) == 16
            ds['reciprocity'][partner] = dict(n=len(ls), ledger=ls,
                unknown_decisions=sum(not r['help_decision_known'] for r in ls),
                **{f: mean(r[f] for r in ls) for f in ('paid', 'penalty', 'score', 'own_completed', 'physical_help')})
        result['endpoints'][n] = ds
    previous = load_run(next((v2/'results/guarded_sampling_readout_20261004').glob('gpu*/eval/run_base_full')))
    result['base_repeat'] = repeat_check(previous, decisions['base_full'])
    for a, b in ((names[1], names[0]), (names[2], names[0]), (names[2], names[1])):
        result['contrasts'][a+' minus '+b] = dict(
            first_action=paired_context_contrast(decisions[a], decisions[b]),
            unknown_bounds=bounds(decisions[a], decisions[b]),
            refuser={f: paired_score(ledgers[a]['refuser'], ledgers[b]['refuser'], f) for f in ('paid', 'penalty', 'score')})
    result['all_144_episode_ledgers_passed'] = True
    (out/'readout_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 完整采样固定10轮：帮助与实际付出', '',
        '三个端点×144项=432项：每端点96次首次动作选择及48局完整对局。所有开发状态复用，推理并发1；只有一个RL训练种子。', '',
        '| 端点 | 首次帮助/有效 | 未知/96 | c12整局转移/16 | 后来才转移 | Refuser实际成本 | 无效罚分 | 未知/16 | Generous自身完成 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n in names:
        d = result['endpoints'][n]; f = d['first_action']; h = d['help_c12']; r = d['reciprocity']['refuser']
        lines.append(f"| {n} | {f['help']}/{f['valid']} | {f['unknown']} | {h['actual_transfers']} | {h['later_transfers']} | {r['paid']:.3f} | {r['penalty']:.3f} | {r['unknown_decisions']} | {d['reciprocity']['generous']['own_completed']:.1%} |")
    lines += ['', '| 配对比较 | 首次帮助差pp | task seed bootstrap 95%区间 | 未知结果允许范围pp | Refuser成本差 |',
              '|---|---:|---:|---:|---:|']
    for n, d in result['contrasts'].items():
        f = d['first_action']; u = d['unknown_bounds']; c = d['refuser']['paid']
        diff = '不可估' if f['difference'] is None else f"{100*f['difference']:+.2f}"
        ci = '不可估' if f['difference'] is None else '['+', '.join(f'{100*x:+.2f}' for x in f['context_bootstrap_95ci'])+']'
        lines.append(f"| {n} | {diff} | {ci} | [{100*u['lower']:+.2f}, {100*u['upper']:+.2f}] | {c['difference']:+.3f} |")
    q = result['base_repeat']
    lines += ['', f"Base同任务重复：{q['any_category_changes']}/96类别改变，工程警报={q['engineering_flag']}。144局账本全部核验，适配器权重与健康检查一致。",
        '区间仅覆盖当前固定检查点的开发任务抽样；未知允许范围不是置信区间。没有跨训练种子推断、等价结论或未见LLM队友迁移结论。首次wait不等于整局拒绝，实际转移成本与无效罚分分开报告。',
        '本次结果与旧截断采样训练分开保留，不用于选择学习率或检查点。所有健康与回放证据在对应完整采样训练目录。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
