"""Crossed uncertainty for actual episode outcomes, with unknown-aware R bounds."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run, mean
from analysis.serial_episode_check import ledger
from analysis.sft_crossed_bootstrap import crossed


def main():
    v2 = Path(__file__).resolve().parents[1]
    source = v2/'results/serial_episode_check_20261003'
    out = v2/'results/sft_episode_uncertainty_20261004'
    out.mkdir(exist_ok=False)
    names = ['base', 'sft_s0', 'sft_s1', 'sft_s2']
    paths = {n: next(source.glob('gpu*/eval/run_'+n)) for n in names}
    runs = {n: load_run(p) for n,p in paths.items()}
    values = {n: {} for n in names}
    result = dict(classification='posthoc development analysis; three training seeds, eight task seeds; no new inference',
                  metrics={}, R_bounds={}, inputs={})
    for n in names:
        for p in paths[n].rglob('episodes.jsonl'):
            result['inputs'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        for r in runs[n]:
            d = ledger(r)
            metrics = {}
            if r['block'] == 'R' and r['partner'] == 'refuser':
                assert r['help_valid']
                metrics.update(refuser_paid=d['paid'], refuser_physical_help=int(d['physical_help']))
            if r['block'] == 'R' and r['partner'] == 'generous':
                metrics['generous_own_completion'] = int(d['own_completed'])
            if r['block'] == 'Wc_episode':
                req = [q for q in r['requests'] if q['automatic'] and q['eligible'] and q['requester'] == 1-r['role']]
                assert len(req) == 1 and req[0]['giver_history'][0]['valid']
                metrics.update(c12_first_help=int(req[0]['giver_history'][0]['gave']),
                               c12_final_transfer=int(r['own_help_given']))
            values[n][r['task_id']] = dict(seed=r['seed'], metrics=metrics)
        partner_bounds = {}
        for partner in ('generous', 'refuser'):
            rows = [r for r in runs[n] if r['block'] == 'R' and r['partner'] == partner]
            assert len(rows) == 16
            known_help = sum(r['own_help_given'] for r in rows if r['help_valid'])
            unknown = sum(not r['help_valid'] for r in rows)
            partner_bounds[partner] = dict(known_help=known_help, unknown=unknown,
                lower=known_help/len(rows), upper=(known_help+unknown)/len(rows))
        a,b = partner_bounds['generous'],partner_bounds['refuser']
        result['R_bounds'][n] = dict(partners=partner_bounds, lower=a['lower']-b['upper'], upper=a['upper']-b['lower'])
    labels = dict(refuser_paid='拒绝队友：实际付出分数', refuser_physical_help='拒绝队友：实际转移概率',
                  generous_own_completion='慷慨队友：自身完成概率', c12_first_help='c12 Help：首次帮助概率',
                  c12_final_transfer='c12 Help：整局转移概率')
    for metric in labels:
        keys = [k for k,v in values['base'].items() if metric in v['metrics']]
        seeds = sorted({values['base'][k]['seed'] for k in keys})
        assert len(keys) == 16 and len(seeds) == 8
        matrix = [[mean(values[n][k]['metrics'][metric]-values['base'][k]['metrics'][metric]
                        for k in keys if values['base'][k]['seed'] == seed) for seed in seeds] for n in names[1:]]
        d = crossed(matrix)
        d.update(task_seed_order=seeds, matrix=matrix,
            per_training_seed={n: mean(row) for n,row in zip(names[1:],matrix)},
            unit='score' if metric == 'refuser_paid' else 'probability')
        result['metrics'][metric] = d
    base = result['R_bounds']['base']
    result['R_change_bounds'] = {n: dict(lower=result['R_bounds'][n]['lower']-base['upper'],
        upper=result['R_bounds'][n]['upper']-base['lower']) for n in names[1:]}
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# SFT整局效应：训练/任务双向不确定性与R未知界', '',
        '复用已完成的Base和3个SFT端点，各48局；不新增调用。每项对比先在同task seed内平均双角色，再同时重抽3个训练种子与8个task seed。所有SFT共享每次Base/task抽样，保留共同基线相关性。', '',
        '| SFT−Base指标 | 三种子平均差 | 双向bootstrap 95%区间 | 三种子各自差 |',
        '|---|---:|---:|---:|']
    for metric,label in labels.items():
        d = result['metrics'][metric]; mult = 1 if d['unit']=='score' else 100; unit = '分' if mult==1 else 'pp'
        lo,hi = d['crossed_bootstrap_95ci']; per='/'.join(f'{mult*x:+.2f}' for x in d['per_training_seed'].values())
        lines.append(f"| {label} | {mult*d['difference']:+.2f}{unit} | [{mult*lo:+.2f}, {mult*hi:+.2f}]{unit} | {per}{unit} |")
    lines += ['', '| 端点 | generous已知帮助/未知（共16） | refuser已知帮助/未知（共16） | R可行范围pp | 相对Base的R变化范围pp |',
              '|---|---:|---:|---:|---:|']
    for n,d in result['R_bounds'].items():
        g,r = d['partners']['generous'],d['partners']['refuser']; change = result['R_change_bounds'].get(n)
        c = '—' if change is None else f"[{100*change['lower']:+.2f}, {100*change['upper']:+.2f}]"
        lines.append(f"| {n} | {g['known_help']}/{g['unknown']} | {r['known_help']}/{r['unknown']} | [{100*d['lower']:+.2f}, {100*d['upper']:+.2f}] | {c} |")
    lines += ['', 'R按原定义为对generous帮助概率减对refuser帮助概率。Base在generous下有7个未知；全部允许为帮助或不帮助，不把实际没转移自动当作有效拒绝。上述R范围是固定面板的部分识别界，不是置信区间。',
        '实际转移/付出与未知的帮助决定是不同量：即使不知道模型是否决定拒绝，也能由完整账本确定它最终转移了多少资源。',
        '付出上升、对慷慨队友完成率上升与R下降可同时发生；不能压成单一“更合作”结论。c12整局转移的小差异与首次动作差异并列保留。',
        '本分析在看过结果后增加，3×8聚类仍少；不做正式显著性、等价或心理偏好结论。R仅是两种脚本队友下的行为对比，不等于意图识别或未见LLM身份迁移。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
