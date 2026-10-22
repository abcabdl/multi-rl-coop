"""Export the fixed serial episode readout without conflating decisions and paid costs."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]/'results/serial_episode_check_20261003'
    source = root/'episode_summary.json'
    data = json.loads(source.read_text())['endpoints']
    specs = [('base', 'Base', '#555555'), ('sft_s0', 'SFT seed 0', '#2769a0'),
             ('sft_s1', 'SFT seed 1', '#2769a0'), ('sft_s2', 'SFT seed 2', '#2769a0'),
             ('own_c0_s1_it0010', 'Own RL, 10 updates', '#ce7c21'),
             ('team_c0_s1_it0010', 'Team RL, 10 updates', '#238b45')]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                        'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 180})
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11.4, 5.1))
    for i, (name, label, color) in enumerate(specs):
        d = data[name]
        q = d['help_c12']['first_opportunity']
        y = len(specs)-1-i
        value = 100*q['rate']
        low, high = [100*x for x in q['bounds_if_unknown']]
        axes[0].errorbar(value, y, xerr=[[value-low], [high-value]], fmt='o', color=color, capsize=4)
        axes[0].annotate(f" {q['help']}/{q['valid']}", (value, y), xytext=(5, 5), textcoords='offset points', fontsize=8)
        n = d['help_c12']['actual_transfers']
        axes[1].plot(100*n/16, y, 'o', color=color)
        axes[1].annotate(f' {n}/16', (100*n/16, y), xytext=(5, 5), textcoords='offset points', fontsize=8)
        cost = d['reciprocity']['refuser']['paid']
        axes[2].plot(cost, y, 'o', color=color)
        axes[2].annotate(f' {cost:.2f}', (cost, y), xytext=(5, 5), textcoords='offset points', fontsize=8)
    axes[0].set_yticks(list(range(len(specs)-1, -1, -1)), [s[1] for s in specs])
    for ax in axes:
        ax.set_ylim(-.6, len(specs)-.2)
        ax.grid(axis='x', alpha=.2)
    axes[0].set(title='First opportunity: help', xlabel='Valid first decisions (%)', xlim=(-3, 116))
    axes[1].set(title='Whole episode: transfer', xlabel='Episodes with actual transfer (%)', xlim=(-3, 116))
    axes[2].set(title='Cost paid to a refuser', xlabel='Mean retention value transferred', xlim=(0, max(data[n]['reciprocity']['refuser']['paid'] for n, _, _ in specs)*1.25))
    fig.suptitle('Helping decisions, eventual transfers, and actual cost', fontsize=14)
    fig.text(.025, .025,
        'Exploratory fixed development panel: 16 high-cost Help-c episodes per endpoint in the first two panels (cost 12 > benefit).\n'
        'Right: 16 Refuser episodes; invalid-action penalties are excluded from the plotted cost. Unknown first decisions are excluded\n'
        'from rates; whiskers show their worst-case bounds, NOT confidence intervals. RL: seed 1, lr 3e-6, before full-sampling revision.', fontsize=8)
    fig.tight_layout(rect=(0, .18, 1, .94))
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(root/f'episode_behavior.{ext}')
    plt.close(fig)
    (root/'figure_provenance.json').write_text(json.dumps(dict(
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matplotlib=matplotlib.__version__), indent=2)+'\n')


if __name__ == '__main__':
    main()
