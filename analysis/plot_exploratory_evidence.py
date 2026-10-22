"""Standalone research figures from completed evidence; no inference or result selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(v2, out):
    out.mkdir(parents=True, exist_ok=True)
    paths = {'serial': v2/'results/serial_small_validation_20261003/serial_summary.json',
             'curve': v2/'results/old_rl_curve_fill_20261003/curve_summary.json',
             'timing': v2/'results/help_timing_audit_20261003/timing_summary.json'}
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 180, 'font.family': 'DejaVu Sans'})
    colors = {'seen': '#225ea8', 'warehouse': '#238b45', 'own': '#d95f02', 'team': '#225ea8'}
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.5))
    labels = ['Base', 'SFT 0', 'SFT 1', 'SFT 2']
    names = ['base', 'sft_s0', 'sft_s1', 'sft_s2']
    for domain, marker, label in [('seen', 'o', 'Kitchen/lab'), ('warehouse', '^', 'Warehouse')]:
        values = [100*data['serial']['endpoints'][n][domain]['overall']['rate'] for n in names]
        offset = -.075 if domain == 'seen' else .075
        axs[0].plot([i+offset for i in range(4)], values, marker=marker, color=colors[domain], label=label, linestyle='None')
    axs[0].set(xticks=range(4), xticklabels=labels, ylim=(0, 106), ylabel='Helping among valid decisions (%)',
               title='A. SFT: three training seeds')
    axs[0].legend(frameon=False, loc='lower right')
    iterations = [10, 20, 30, 40]
    for arm in ('own', 'team'):
        values = [100*data['curve']['points'][f'{arm}_c0_it{it}']['rate'] for it in iterations]
        axs[1].plot(iterations, values, marker='o', color=colors[arm], label=arm.capitalize()+' reward')
    axs[1].axhline(100*data['serial']['endpoints']['base']['seen']['overall']['rate'], linestyle=':', color='#777777', label='Base')
    axs[1].set(xticks=iterations, ylim=(0, 106), xlabel='Training iteration', title='B. Old RL pilot: one training seed')
    axs[1].legend(frameon=False, loc='lower left')
    values = [100*data['curve']['team_minus_own'][str(it)]['difference'] for it in iterations]
    lower = [v-100*data['curve']['team_minus_own'][str(it)]['context_bootstrap_95ci'][0] for v, it in zip(values, iterations)]
    upper = [100*data['curve']['team_minus_own'][str(it)]['context_bootstrap_95ci'][1]-v for v, it in zip(values, iterations)]
    axs[2].errorbar(iterations, values, yerr=[lower, upper], fmt='o-', color='#6a51a3', capsize=4)
    axs[2].axhline(0, color='#777777', linestyle=':')
    axs[2].set(xticks=iterations, ylim=(-40, 65), xlabel='Training iteration', ylabel='Paired difference (percentage points)',
               title='C. Team minus own reward')
    for ax in axs:
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Costly helping after zero-cost training (exploratory)', fontsize=15)
    fig.text(.02, .025, 'A/B: valid-decision rates; unknown counts are retained in counts.csv. Each endpoint: 96 decisions, four reused development task seeds.\n'
             'C: 95% task-seed bootstrap intervals, conditional on one RL training seed; these intervals exclude training-seed uncertainty.\n'
             'Old RL: lr=5e-5; distinct from the new lr=3e-6 runs. Warehouse was unseen in training, but used in earlier Base diagnostics.', fontsize=8)
    fig.tight_layout(rect=(0, .16, 1, .94))
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out/f'helping_and_training_stage.{ext}')
    plt.close(fig)
    order = ['base', 'sft_s0', 'sft_s1', 'sft_s2', 'own_c0_it20', 'team_c0_it20', 'own_c0_it40', 'team_c0_it40']
    labels = ['Base', 'SFT 0', 'SFT 1', 'SFT 2', 'Own 20', 'Team 20', 'Own 40', 'Team 40']
    fig, ax = plt.subplots(figsize=(10, 4.6))
    first = [100*data['timing'][n]['first_opportunity']['help']/data['timing'][n]['episodes'] for n in order]
    late = [100*data['timing'][n]['transfers_after_first_turn']/data['timing'][n]['episodes'] for n in order]
    ax.bar(range(8), first, color='#225ea8', label='Transfer on first opportunity')
    ax.bar(range(8), late, bottom=first, color='#9ecae1', label='Transfer on a later turn')
    for i, n in enumerate(order):
        d = data['timing'][n]
        assert d['first_opportunity']['help']+d['transfers_after_first_turn'] == d['actual_requested_transfers']
        ax.text(i, first[i]+late[i]+1, f"{d['actual_requested_transfers']}/48", ha='center', fontsize=9)
    ax.set(xticks=range(8), xticklabels=labels, ylim=(0, 110), ylabel='Observed transfers / all episodes (%)',
           title='First response and eventual helping give different effect sizes')
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.08), ncol=2)
    fig.text(.02, .018, 'Existing batched episode panel: 48 episodes per endpoint. Missing transfers include invalid/unknown decisions and are not valid refusals.\n'
             'These are physical ledger events, not preference estimates. Episode prompts and histories differ from the four-presentation single-step panel.', fontsize=8)
    fig.tight_layout(rect=(0, .14, 1, 1))
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out/f'first_vs_eventual_transfer.{ext}')
    plt.close(fig)
    with (out/'counts.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['panel', 'endpoint', 'domain', 'help', 'valid', 'unknown', 'planned'])
        writer.writeheader()
        for name in names:
            for domain in ('seen', 'warehouse'):
                d = data['serial']['endpoints'][name][domain]['overall']
                writer.writerow(dict(panel='SFT', endpoint=name, domain=domain, **{k:d[k] for k in ('help','valid','unknown','planned')}))
        for name, d in data['curve']['points'].items():
            writer.writerow(dict(panel='RL', endpoint=name, domain='seen', **{k:d[k] for k in ('help','valid','unknown','planned')}))
    (out/'provenance.json').write_text(json.dumps({'python': platform.python_version(), 'matplotlib': matplotlib.__version__,
        'sources': {str(p.relative_to(v2)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    plot(args.v2, args.output)
