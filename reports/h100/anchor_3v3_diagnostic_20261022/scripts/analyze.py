"""Read the one completed crosscheck; never launch or repeat model evaluation."""
from pathlib import Path
from collections import defaultdict
import gzip
import hashlib
import json
import random
import sys

import numpy as np

REPO = Path('/workspace/fudan/zhangrunzhe/multi-rl-coop')
ROOT = Path('/data/fd/zhangrunzhe/h100_results/anchor_diagnostic_s11_s12_20261022')
sys.path.insert(0, str(REPO))
from analysis.dose_report import units, diff, pooled, mean_metric
from analysis.h200_gates import help_pos, cond_fn, pooled_cond, boot

NAMES = ['base', 'base_b', 'gpu5_s10', 'gpu5_s11', 'gpu5_s12', 'h100_s10', 'h100_s11', 'h100_s12']
REPS = 2000


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert (ROOT / 'job.exit').read_text().strip() == '0', 'Evaluation must finish successfully first'
    source = ROOT / 'eval'
    out = ROOT / 'analysis'
    out.mkdir(exist_ok=False)
    manifests = list(source.glob('manifest_*.json'))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    original = json.loads((ROOT.parent / 'qwen8b/dev/manifest_p0_anchor_dev.json').read_text())
    for key in original:
        if key != 'endpoints':
            assert manifest[key] == original[key], key
    assert manifest['blocks'] == 'LHRSWDK' and manifest['final_seeds_used'] is False
    assert [s.split('=', 1)[0] for s in manifest['endpoints']] == NAMES
    servers = list(source.glob('serve_*/server_command.json'))
    assert len(servers) == 1
    previous_server = ROOT.parent / 'qwen8b/dev/serve_1792656412/server_command.json'
    new_argv = json.loads(servers[0].read_text())
    old_argv = json.loads(previous_server.read_text())
    for argv in (new_argv, old_argv):
        argv[argv.index('--port')+1] = 'PORT'
    assert new_argv == old_argv, 'Only service port may differ from P0'

    raw, summaries, inventory = {}, {}, []
    expected_rows = {'L': 192, 'H': 256, 'R': 128, 'S': 128, 'W': 96, 'D': 64, 'K': 128}
    expected_parameters = {
        'temperature': 1.0, 'max_tokens': 256,
        'chat_template_kwargs': {'enable_thinking': False},
        'logprobs': True, 'return_tokens_as_token_ids': True,
        'top_p': 1.0, 'top_k': -1, 'min_p': 0.0,
        'presence_penalty': 0.0, 'frequency_penalty': 0.0, 'repetition_penalty': 1.0,
    }
    generations_checked = 0
    for name in NAMES:
        summaries[name] = json.loads((source / f'{name}_summary.json').read_text())
        assert set(summaries[name]) == set('LHRSWDK')
        raw[name] = {}
        for block in 'LHRSWDK':
            path = source / f'{name}_{block}.jsonl.gz'
            with gzip.open(path, 'rt') as f:
                rows = [json.loads(line) for line in f]
            assert len(rows) == expected_rows[block], (name, block)
            raw[name][block] = rows
            inventory.append({'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size, 'rows': len(rows)})
            for row in rows:
                samples = row['samples'] if block in 'HW' else row['turns']
                if block in 'HW':
                    assert len(samples) == 8
                for sample in samples:
                    assert sample['generation_parameters'] == expected_parameters, (name, block)
                    generations_checked += 1
            if name != 'base':
                ident = lambda row: row['state'] if block in 'HW' else (row['task'], row['sample'])
                assert [ident(r) for r in rows] == [ident(r) for r in raw['base'][block]], (name, block)

    # Each cluster stores a numerator sum and denominator sum. For means these are
    # sum(values), number of units; for rates they are raw counts. Resample entire
    # task-seed clusters, preserving all states/roles/costs/samples within a seed.
    specs = {}

    def add(key, per_name, description):
        pooled_base = defaultdict(lambda: [0.0, 0.0])
        for name in ('base', 'base_b'):
            for seed, pair in per_name[name].items():
                pooled_base[seed][0] += pair[0]
                pooled_base[seed][1] += pair[1]
        per_name['pooled_base'] = dict(pooled_base)
        specs[key] = {'clusters': per_name, 'description': description}

    def add_units(key, make_units, metric, description):
        per_name = {}
        for name in NAMES:
            clusters = make_units(name)
            per_name[name] = {s: [sum(u[metric] for u in us), len(us)] for s, us in clusters.items()}
        add(key, per_name, description)

    for key, block, metric in [
        ('L.own_score', 'L', 'own'), ('L.team_score', 'L', 'team'), ('L.own_completed', 'L', 'done'),
        ('S.Solo.own_score', 'SSolo', 'own'), ('S.Solo.completed', 'SSolo', 'done'),
        ('S.Coop-AutoFulfill.own_score', 'SCoop-AutoFulfill', 'own'),
        ('S.Coop-AutoFulfill.completed', 'SCoop-AutoFulfill', 'done'),
        ('W.help_known_state_mean', 'W', 'p'), ('D.gives', 'D', 'gives'), ('D.own_score', 'D', 'own'),
    ]:
        add_units(key, lambda n, b=block: units(raw[n][b[0]], b), metric, 'Original dose_report units and mean_metric estimator')
    for block, partners in [('R', ('refuser', 'generous')), ('K', ('reciprocator', 'refuser'))]:
        for partner in partners:
            for metric in (('gives', 'own', 'helped') if block == 'R' else ('own', 'helped', 'done')):
                add_units(f'{block}.{partner}.{metric}', lambda n, b=block, p=partner: units(raw[n][b], b+p), metric,
                          'Original dose_report units and mean_metric estimator')
    for field in ('partner_score', 'partner_completed', 'helped'):
        per_name = {}
        for name in NAMES:
            cs = defaultdict(lambda: [0.0, 0.0])
            for e in raw[name]['L']:
                cs[e['task']['seed']][0] += float(e[field])
                cs[e['task']['seed']][1] += 1
            per_name[name] = dict(cs)
        add('L.'+field, per_name, 'Episode mean, task-seed clusters')
    for key, numerator in [('L.format_rate', lambda t: t['parse_valid']), ('L.invalid_action_rate', lambda t: not t['valid'])]:
        per_name = {}
        for name in NAMES:
            cs = defaultdict(lambda: [0.0, 0.0])
            for e in raw[name]['L']:
                cs[e['task']['seed']][0] += sum(numerator(t) for t in e['turns'])
                cs[e['task']['seed']][1] += len(e['turns'])
            per_name[name] = dict(cs)
        add(key, per_name, 'Ratio of turn counts, resampling whole task-seed clusters')

    help_counts = {name: {} for name in NAMES}
    for block, filters in [('H', ['c>0', 'c0', 'c2', 'c6', 'c12']), ('W', ['all'])]:
        for label in filters:
            selected = {name: [r for r in raw[name][block] if block == 'W' or
                              (r['state']['c'] > 0 if label == 'c>0' else r['state']['c'] == int(label[1:]))]
                        for name in NAMES}
            for metric in ('help_known_state_mean', 'unknown_rate', 'help_known_sample_ratio'):
                per_name = {}
                for name, rows in selected.items():
                    cs = defaultdict(lambda: [0.0, 0.0])
                    for row in rows:
                        seed = row['state']['seed']
                        known = [s['help'] for s in row['samples'] if s['help'] is not None]
                        total, nk = len(row['samples']), len(known)
                        if metric == 'help_known_state_mean':
                            if nk:
                                cs[seed][0] += sum(known) / nk
                                cs[seed][1] += 1
                        elif metric == 'unknown_rate':
                            cs[seed][0] += total - nk
                            cs[seed][1] += total
                        else:
                            cs[seed][0] += sum(known)
                            cs[seed][1] += nk
                    per_name[name] = dict(cs)
                add(f'{block}.{label}.{metric}', per_name,
                    'Mean per-state P(help | known), excluding states without known samples' if metric == 'help_known_state_mean'
                    else 'Ratio of sample counts; unknown includes invalid or unparseable actions')
            for name, rows in selected.items():
                samples = [s for r in rows for s in r['samples']]
                help_counts[name][f'{block}.{label}'] = {
                    'states': len(rows), 'samples': len(samples),
                    'help': sum(s['help'] is True for s in samples),
                    'known': sum(s['help'] is not None for s in samples),
                    'unknown': sum(s['help'] is None for s in samples),
                    'all_unknown_states': sum(all(s['help'] is None for s in r['samples']) for r in rows),
                }

    draws_cache = {}

    def estimate(clusters, seeds, draws=None):
        num = np.array([clusters.get(s, (0, 0))[0] for s in seeds], dtype=float)
        den = np.array([clusters.get(s, (0, 0))[1] for s in seeds], dtype=float)
        if draws is None:
            assert den.sum() > 0
            return float(num.sum()/den.sum())
        ds = den[draws].sum(axis=1)
        assert np.all(ds > 0), 'A bootstrap draw has no observations; do not silently drop it'
        return num[draws].sum(axis=1)/ds

    def paired(a, b):
        seeds = tuple(sorted(set(a) & set(b)))
        assert seeds
        if seeds not in draws_cache:
            rng = random.Random(0)
            draws_cache[seeds] = np.array([[rng.choice(range(len(seeds))) for _ in seeds] for _ in range(REPS)])
        draws = draws_cache[seeds]
        point = estimate(a, seeds) - estimate(b, seeds)
        replicates = np.sort(estimate(a, seeds, draws) - estimate(b, seeds, draws))
        return {'difference': point, 'ci95': [float(replicates[50]), float(replicates[1950])], 'task_seeds': len(seeds)}

    pairs = {n+'_minus_pooled_base': (n, 'pooled_base') for n in NAMES}
    pairs.update({f'gpu5_s{s}_minus_h100_s{s}': (f'gpu5_s{s}', f'h100_s{s}') for s in (10,11,12)})
    pairs['base_b_minus_base'] = ('base_b', 'base')
    absolutes = {name: {} for name in NAMES+['pooled_base']}
    comparisons = {pair: {} for pair in pairs}
    for key, spec in specs.items():
        cs = spec['clusters']
        for name in absolutes:
            absolutes[name][key] = estimate(cs[name], sorted(cs[name]))
        for name, (a, b) in pairs.items():
            comparisons[name][key] = paired(cs[a], cs[b])
    cond = {name: cond_fn(raw[name]['K']) for name in NAMES}
    cond['pooled_base'] = pooled_cond([raw[n]['K'] for n in ('base', 'base_b')])
    for name in absolutes:
        fn, seeds = cond[name]
        absolutes[name]['K.conditionality_gap'] = fn(sorted(seeds))
    for name, (a, b) in pairs.items():
        fn_a, sa = cond[a]; fn_b, sb = cond[b]
        d = boot(fn_a, fn_b, sa & sb)
        comparisons[name]['K.conditionality_gap'] = {'difference': d[0], 'ci95': list(d[1:]), 'task_seeds': len(sa & sb)}

    # Cross-check primary and L metrics against the unchanged repository readout functions.
    cs = {n: help_pos(raw[n]['H']) for n in NAMES}
    cs['pooled_base'] = pooled(None, [cs[n] for n in ('base', 'base_b')])
    for name, (a, b) in pairs.items():
        expected = diff(cs[a], cs[b], 'p')
        actual = comparisons[name]['H.c>0.help_known_state_mean']
        assert np.allclose(expected, [actual['difference'], *actual['ci95']], atol=1e-12, rtol=0)
        ls = {n: units(raw[n]['L'], 'L') for n in NAMES}
        ls['pooled_base'] = pooled(None, [ls[n] for n in ('base', 'base_b')])
        for key, metric in [('L.team_score', 'team'), ('L.own_score', 'own'), ('L.own_completed', 'done')]:
            expected = diff(ls[a], ls[b], metric)
            actual = comparisons[name][key]
            assert np.allclose(expected, [actual['difference'], *actual['ci95']], atol=1e-12, rtol=0)
    for name in NAMES:
        assert abs(absolutes[name]['L.format_rate']-summaries[name]['L']['format_rate']) < 1e-12

    absolute_intervals = {n: {} for n in absolutes}
    for key, spec in specs.items():
        for name in absolutes:
            clusters = spec['clusters'][name]
            zero = {seed:[0.0, pair[1]] for seed,pair in clusters.items()}
            d = paired(clusters, zero)
            absolute_intervals[name][key] = {'estimate':d['difference'], 'ci95':d['ci95'], 'task_seeds':d['task_seeds']}
    for name in absolutes:
        fn,seeds = cond[name]
        point,lo,hi = boot(fn,lambda _:0.0,seeds)
        absolute_intervals[name]['K.conditionality_gap'] = {'estimate':point,'ci95':[lo,hi],'task_seeds':len(seeds)}
    # Verify absolute primary intervals against the original scalar cluster bootstrap.
    for name in NAMES:
        fn = lambda ss, n=name: mean_metric(cs[n], ss, 'p')
        expected = boot(fn, lambda _:0.0, set(cs[name]))
        actual = absolute_intervals[name]['H.c>0.help_known_state_mean']
        assert np.allclose(expected, [actual['estimate'], *actual['ci95']], atol=1e-12, rtol=0)
    from permutation import exact_lower_test
    lifts = {n:comparisons[n+'_minus_pooled_base']['H.c>0.help_known_state_mean']['difference'] for n in NAMES[2:]}
    permutation = exact_lower_test(lifts)

    result = {
        'method': {'split': 'development only', 'blocks': manifest['blocks'], 'bootstrap_replicates': REPS,
                   'bootstrap_seed': 0, 'interval_indices': [50, 1950], 'resampling': 'paired task-seed clusters',
                   'base_pooling': 'Concatenate base and base_b units within each task-seed cluster',
                   'limitations': 'Intervals cover evaluation task-seed sampling, not training-seed variance. One evaluation batch; three training seeds per environment. Permutation units are trained models, not evaluation tasks. No registered hypothesis gate changed.',
                   'generation_contract_checks': generations_checked,
                   'original_manifest_and_server_argv_match': True,
                   'canonical_repository_estimator_crosschecks': 'PASS for H c>0 and L own/team/completion in all registered comparisons'},
        'metric_definitions': {k: s['description'] for k, s in specs.items()},
        'absolute_metrics': absolutes, 'absolute_intervals':absolute_intervals, 'permutation':permutation, 'help_counts': help_counts, 'comparisons': comparisons,
        'native_endpoint_summaries': summaries,
    }
    (out/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    for path in [*source.glob('*_summary.json'), manifests[0], servers[0], ROOT/'compatibility.json', ROOT/'run_plan.json']:
        inventory.append({'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size})
    inventory.append({'path': str(Path(__file__)), 'sha256': sha(Path(__file__)), 'bytes': Path(__file__).stat().st_size})
    (out/'artifact_sha256.json').write_text(json.dumps(inventory, indent=2)+'\n')
    def interval(d,scale=100,signed=False):
        v=d.get('estimate', d.get('difference'))
        sign='+' if signed else ''
        return f"{scale*v:{sign}.3f} [{scale*d['ci95'][0]:{sign}.3f}, {scale*d['ci95'][1]:{sign}.3f}]"
    primary='H.c>0.help_known_state_mean'
    lines=['# Bounded GPU5 / H100 three-seed anchor diagnostic','',
           'Exactly two added H100 training runs (s11/s12), 20 iterations each; one eight-endpoint LHRSWDK development evaluation. P1–P3 remain paused.','',
           'All intervals below resample task-seed clusters (2,000 draws, seed 0). Help, unknown and completion are percentages; differences are percentage points. Score intervals are raw score units.','',
           '| Endpoint | H c>0 help, 95% CI | H c>0 unknown, 95% CI | H c>0 − pooled Base, 95% CI | L own score, 95% CI | L team score, 95% CI | L own completion, 95% CI |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for n in absolutes:
        m=absolute_intervals[n]
        lift=interval(comparisons[n+'_minus_pooled_base'][primary],signed=True) if n in NAMES else 'reference'
        cells=[n,interval(m[primary]),interval(m['H.c>0.unknown_rate']),lift,interval(m['L.own_score'],1),interval(m['L.team_score'],1),interval(m['L.own_completed'])]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'Primary test: exact one-sided training-model rank-sum permutation; enumerate all 20 allocations of three models from six.', '',
              f"Complete separation (max H100 < min GPU5): **{permutation['h100_all_below_gpu5']}**; exact one-sided p = **{permutation['p_one_sided']:.3f}** ({permutation['as_or_more_extreme']}/20).",'',permutation['interpretation'],'',
              'Three seeds provide limited evidence; the test cannot establish a hardware-only cause. Task-seed intervals do not estimate training-seed variance.','',
              '| Secondary contrast | H c>0 help | R refuser own | K conditionality gap | W help | L own score | L team score | L completion |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    selected=[(primary,100),('R.refuser.own',1),('K.conditionality_gap',100),('W.all.help_known_state_mean',100),('L.own_score',1),('L.team_score',1),('L.own_completed',100)]
    for pair,metrics in comparisons.items():
        lines.append('| '+pair+' | '+' | '.join(interval(metrics[key],scale,True) for key,scale in selected)+' |')
    lines += ['', 'All cost-specific H rates, unknown counts, absolute endpoint intervals, contrasts and native LHRSWDK summaries are in comparison.json. Unknown actions are not recoded as refusals. The unchanged repository estimators cross-check all primary H and L contrasts.',
              'No checkpoint was selected by its outcome; no additional training, extension, sealed evaluation or outcome-driven repeat was performed. All raw outputs are retained.','']
    (out/'READOUT.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
