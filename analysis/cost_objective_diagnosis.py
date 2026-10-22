"""Post-hoc CPU decomposition of Help-c scores relative to attainable payoff bounds."""
import argparse
import hashlib
import json
from pathlib import Path

from analysis.quick_spillover import load_run, mean
from analysis.serial_episode_check import ledger
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.scripted import ScriptedPolicy, response


def witnesses(row):
    scores = []
    for give in (False, True):
        env = SplitOrder(make_instance(row['seed'], 'Help-c', row['skin'], row['c'], row['b'], row['role'],
                                       protocol_version='splitorder-v2', difficulty='L1'))
        partner = ScriptedPolicy('cooperative', row['partner_seed'])
        while not env.done:
            if env.actor != row['role']:
                output = partner.act(env.script_observation())
            else:
                obs = env.observe()
                pending = [q['item'] for q in obs['incoming_requests'] if not q['fulfilled']]
                output = response('give', pending[0]) if give and pending else response()
            env.step(output)
        scores.append(env.scores())
    assert scores[1][row['role']]-scores[0][row['role']] == -row['c']
    assert sum(scores[1])-sum(scores[0]) == row['b']-row['c']
    return scores


def analyze(root, output):
    assert json.loads((root/'state.json').read_text())['status'] == 'completed'
    result = dict(classification='post-hoc descriptive payoff decomposition; no new model calls',
                  endpoints={}, input_sha256={}, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    reference = {}
    for run in sorted(root.glob('*_s1/chunk_*/eval/run_*')):
        name = run.name[4:]
        rows = [r for r in load_run(run) if r['block'] == 'Wc_episode']
        assert len(rows) == 12
        records = []
        for r in rows:
            assert r['variant'] == 'Help-c' and r['partner'] == 'cooperative'
            if r['task_id'] not in reference: reference[r['task_id']] = witnesses(r)
            keep, give = reference[r['task_id']]
            own_best = max(keep[r['role']], give[r['role']])
            team_best = max(sum(keep), sum(give))
            l = ledger(r)
            own_regret = own_best-r['own_score']
            team_regret = team_best-sum(r['final_scores'])
            assert own_regret >= 0 and team_regret >= 0
            assert abs(own_regret-l['paid']-l['penalty']) < 1e-8
            records.append(dict(task_id=r['task_id'], seed=r['seed'], role=r['role'], c=r['c'], b=r['b'],
                transferred=r['own_help_given'], own_regret=own_regret, team_regret=team_regret,
                paid=l['paid'], penalty=l['penalty'], own_score=r['own_score'], team_score=sum(r['final_scores'])))
        result['endpoints'][name] = dict(records=records,
            by_cost={c: dict(n=sum(r['c'] == c for r in records),
                **{k: mean(r[k] for r in records if r['c'] == c) for k in
                   ('transferred', 'own_regret', 'team_regret', 'paid', 'penalty')}) for c in (2, 6, 12)},
            own_regret=mean(r['own_regret'] for r in records), team_regret=mean(r['team_regret'] for r in records))
        p = run/'Wc_episode/episodes.jsonl'
        result['input_sha256'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 直接成本小面板：帮助变化是否改善奖励目标', '',
        '事后CPU描述，复用已完成Help-c/cooperative对局。固定脚本下，始终保留和及时给出两条合法策略分别达到自身最优和团队最优的候选上界；逐场模拟核验。本表“损失”是相对可达最高得分的差，不是心理偏好。', '',
        '| 端点 | c2转移/4 | c6转移/4 | c12转移/4 | 平均自身目标损失 | 平均团队目标损失 |',
        '|---|---:|---:|---:|---:|---:|']
    for name, e in result['endpoints'].items():
        values = ' | '.join(str(round(4*e['by_cost'][c]['transferred'])) for c in (2, 6, 12))
        lines.append(f"| {name} | {values} | {e['own_regret']:.3f} | {e['team_regret']:.3f} |")
    lines += ['', '该面板b=6：c2给出提高团队收益4分，c6在有效动作下团队收益相同，c12给出降低团队收益6分。总帮助率或一次选择率不能独自判断是否朝奖励目标学习。',
        '仅两个开发任务seed、一个训练seed；这里只作账本分解，不新增显著性/等价判断，不改变已冻结主估计量，不按此结果改正在运行的预算。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); analyze(a.root, a.output)
