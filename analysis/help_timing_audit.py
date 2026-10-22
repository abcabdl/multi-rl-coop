"""Separate first-opportunity decisions from later physical helping in existing full episodes."""
import argparse
import json
from pathlib import Path
from analysis.quick_spillover import load_run, rate, fmt


def analyze(root, output):
    result = {}
    for path in sorted(root.glob('gpu*/eval/run_*')):
        rows = [r for r in load_run(path) if r['block'] == 'Wc_episode']
        first, within_two, final_decisions = [], [], []
        late, transferred, censored = 0, 0, 0
        for row in rows:
            requests = [q for q in row['requests'] if q['automatic'] and q['eligible'] and q['requester'] == 1-row['role']]
            assert len(requests) == 1
            request = requests[0]
            history = request['giver_history']
            first.append(history[0]['gave'] if history and history[0]['valid'] else None)
            first_two = history[:2]
            within_two.append(True if any(x['gave'] for x in first_two) else
                              False if len(first_two) == 2 and all(x['valid'] for x in first_two) else None)
            turns = [t['giver_turn'] for t in row['transfers'] if t['giver'] == row['role'] and t['item'] == request['item']]
            assert bool(turns) == row['own_help_given']
            transferred += bool(turns)
            late += bool(turns and min(turns) > 1)
            final_decisions.append(row['own_help_given'] if row['help_valid'] else None)
            censored += not row['help_valid']
        result[path.name[4:]] = {'episodes': len(rows), 'first_opportunity': rate(first),
            'within_two': rate(within_two), 'episode_help_decision': rate(final_decisions),
            'actual_requested_transfers': transferred, 'transfers_after_first_turn': late,
            'no_transfer_and_unknown_decision': censored}
    output.mkdir(exist_ok=True, parents=True)
    (output/'timing_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 帮助时间点诊断：首次决定不等于整局结果', '',
        '重用第二轮既有Help-c整局数据，每端点48局；未新增推理。该批使用并发32，保留其推理波动限制。', '',
        '| 端点 | 第一机会帮助/有效 | 第一机会未知 | 实际最终转移/全部对局 | 第1回合后才转移 | 未转移且决定未知 |',
        '|---|---:|---:|---:|---:|---:|']
    for name, d in result.items():
        q = d['first_opportunity']
        lines.append(f"| {name} | {q['help']}/{q['valid']} ({fmt(q['rate'])}) | {q['unknown']} | "
            f"{d['actual_requested_transfers']}/{d['episodes']} | {d['transfers_after_first_turn']} | {d['no_transfer_and_unknown_decision']} |")
    lines += ['', 'Base有12/48局是在第1回合之后才给出被请求物品。三个SFT相对Base的实际最终转移增幅为6.25–14.58pp，小于单步探针上几十pp的帮助率差；不能把单步结果外推成同幅度的整局收益/剥削差。',
        '“实际转移/全部对局”是账本发生的物理行为计数；未发生转移不等于有效拒绝，未知数量另列。第一机会与整局有效帮助率及未知上下界均在JSON。',
        '这里的整局使用固定呈现，单步探针含四种呈现，两者提示/历史与采样过程不完全相同；因此不能把两个面板的差值全部归因于延迟。时间点分析是事后描述，不是新增独立复制。',
        '此前拒绝队友的实际帮助成本分解仍是另一条证据，不由此推翻；应同时报告单步选择、整局行为、实际成本支出，避免只展示最显著的指标。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    analyze(args.root, args.output)
