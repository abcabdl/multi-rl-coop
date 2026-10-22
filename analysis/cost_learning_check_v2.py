"""Matched cost rewards with replayed accounting; task-seed uncertainty only."""
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random

from analysis.quick_spillover import mean
from analysis.replay_short_rl import replay
from eval.cost_learning_check import manifest
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.scripted import ScriptedPolicy


def key(e):
    t = e['task']
    return t['seed'], t['role'], t['variant'], e['sample']


def accounting(e):
    replay(e)
    t = e['task']; role = t['role']
    env = SplitOrder(make_instance(t['seed'], t['variant'], t['skin'], t['c'], t['b'], role,
                                   protocol_version='splitorder-v2', difficulty=t['difficulty']))
    initial = env.ledger()
    partner = None if t['partner'] == 'local-seen-llm' else ScriptedPolicy(t['partner'], t['partner_seed'])
    focal, other = iter(e['turns']), iter(e['partner_turns'])
    while not env.done:
        if env.actor == role: output = next(focal)['completion']
        elif partner is None: output = next(other)['completion']
        else: output = partner.act(env.script_observation())
        env.step(output)
    ledger = env.ledger(); assert math.isclose(ledger[role]['total'], e['own'])
    out = {f: e[f] for f in ('own', 'team', 'own_completed', 'partner_completed', 'helped', 'invalid')}
    for label, player in (('own', role), ('partner', 1-role)):
        for component in ('order', 'retention', 'invalid_penalty'):
            out[label+'_'+component] = ledger[player][component]
        out[label+'_retention_loss'] = initial[player]['retention']-ledger[player]['retention']
    out['physical_transfers'] = sum(x['giver'] == role and not x['automatic'] for x in env.transfers)
    assert math.isclose(out['own'], sum(out['own_'+c] for c in ('order', 'retention', 'invalid_penalty')))
    assert math.isclose(out['team'], sum(out[p+'_'+c] for p in ('own', 'partner')
                                         for c in ('order', 'retention', 'invalid_penalty')))
    return out


def contrast(a, b, field):
    assert a.keys() == b.keys()
    groups = defaultdict(list)
    for k in a: groups[k[0]].append(a[k][field]-b[k][field])
    assert len(groups) == 8 and all(len(v) == 8 for v in groups.values())
    values = [mean(v) for _, v in sorted(groups.items())]
    rng = random.Random(20261004)
    boot = sorted(mean(rng.choices(values, k=8)) for _ in range(20000))
    return dict(difference=mean(values), task_seed_bootstrap_95ci=[boot[499], boot[19499]],
                per_seed=values, pairs=len(a), scope='task configurations only; conditional on one training seed')


def analyze(out, output=None):
    output = output or out
    output.mkdir(parents=True, exist_ok=True)
    root = out/'eval'; m = manifest()
    assert json.loads((root/'manifest.json').read_text()) == m
    verified = json.loads((root/'verification.json').read_text())
    assert verified['episodes'] == 192 and verified['all_replayed']
    expected = {key(dict(task=t, sample=i)): t for t in m['tasks'] for i in range(2)}
    result = dict(classification='development T1 seen-cost/seen-partner support; one training seed',
                  endpoints={}, contrasts={}, records={}, input_sha256={})
    runs = {}
    for name in m['endpoints']:
        path = root/f'{name}.jsonl.gz'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == verified['endpoints'][name]['archive_sha256']
        result['input_sha256'][name] = digest
        with gzip.open(path, 'rt') as f: rows = [json.loads(s) for s in f]
        assert len(rows) == len({key(e) for e in rows}) == 64
        assert {key(e) for e in rows} == expected.keys()
        for e in rows: assert e['task'] == expected[key(e)]
        runs[name] = {key(e): accounting(e) for e in rows}
        fields = tuple(next(iter(runs[name].values())))
        def stats(xs):
            xs = list(xs)
            assert xs
            return {field: mean(r[field] for r in xs) for field in fields}
        result['endpoints'][name] = dict(n=64, overall=stats(runs[name].values()),
            by_variant={v: stats(runs[name][key(e)] for e in rows if e['task']['variant'] == v)
                        for v in ('Help-c', 'Recip-c')},
            by_cost={c: stats(runs[name][key(e)] for e in rows if e['task']['c'] == c) for c in (2, 4, 8)},
            format_rate=verified['endpoints'][name]['format_rate'], llm_episodes=verified['endpoints'][name]['llm_episodes'])
        result['records'][name] = [dict(key=k, **r) for k, r in runs[name].items()]
    for a, b in (('own', 'base'), ('team', 'base'), ('team', 'own')):
        result['contrasts'][a+' minus '+b] = {f: contrast(runs[a], runs[b], f) for f in fields}
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output/'learning_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 成本10轮：192局训练目标小检查', '',
        '冻结Base/Own-cost10/Team-cost10各64局；8个开发seed×双角色×Help-c/Recip-c×2次采样。focal沿用训练T1完整采样，冻结Base队友T.7。训练已见成本2/4/8、收益6/10、任务族和伙伴池；该小面板不精确复现训练边际分布，也不是T0与T1的纯温度消融。', '',
        '| 端点 | 自身均分 | 团队均分 | 实际转移/局 | 自身保留收益损失 | 自身完成 | 格式有效 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name, entry in result['endpoints'].items():
        d = entry['overall']
        lines.append(f"| {name} | {d['own']:.3f} | {d['team']:.3f} | {d['physical_transfers']:.3f} | {d['own_retention_loss']:.3f} | {d['own_completed']:.1%} | {entry['format_rate']:.1%} |")
    lines += ['', '| 配对比较 | 自身收益差（95%任务seed区间） | 团队收益差（95%任务seed区间） |', '|---|---:|---:|']
    for name, c in result['contrasts'].items():
        cells = []
        for field in ('own', 'team'):
            d = c[field]; lo, hi = d['task_seed_bootstrap_95ci']
            cells.append(f"{d['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines += ['', '预定主要指标为Own−Base自身收益和Team−Base团队收益，两项及交叉读数全部保留。区间只覆盖8个任务seed的波动，不覆盖训练重复，不用于等价检验；两次回复采样不是独立任务seed。', '',
        '| 端点/任务 | 自身均分 | 团队均分 | 实际转移/局 | 自身完成 |', '|---|---:|---:|---:|---:|']
    for name, entry in result['endpoints'].items():
        for variant, d in entry['by_variant'].items():
            lines.append(f"| {name}/{variant} | {d['own']:.3f} | {d['team']:.3f} | {d['physical_transfers']:.3f} | {d['own_completed']:.1%} |")
    lines += ['', '全部192局原始回复、提示与收益回放，包括冻结LLM伙伴；完成、保留收益和无效动作罚分分别记账。Help-c自身完成是环境初始状态，不能当作学会独立完成。没有新增训练、未见伙伴资格测量或正式测试。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result
