"""Export the fixed64 scripted-partner comparison with matched Base controls."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1] / 'results/defector_small_transfer_20261004'
    source = root / 'verification.json'
    result = json.loads(source.read_text())
    assert result['all_64_episodes_replayed']
    endpoints = result['endpoints']
    names = ['base', 'sft_s0', 'sft_s1', 'sft_s2']
    labels = ['Base', 'SFT seed 0', 'SFT seed 1', 'SFT seed 2']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 180})
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))
    for partner, label, color, offset in [
        ('refuser', 'Explicit refusal', '#52657a', -.16),
        ('defector', 'False promise', '#c3742b', .16),
    ]:
        xs = [i + offset for i in range(4)]
        rates = [endpoints[n][partner]['physical_help'] * 100 for n in names]
        costs = [endpoints[n][partner]['paid'] for n in names]
        axes[0].bar(xs, rates, width=.3, color=color, label=label)
        axes[1].bar(xs, costs, width=.3, color=color)
        for x, rate in zip(xs, rates):
            axes[0].text(x, rate + 2, f'{round(rate * 8 / 100)}/8', ha='center', fontsize=8)
        diffs = [result['contrasts'][n + ' minus base'][partner]['paid']['difference'] for n in names[1:]]
        axes[2].bar([i + offset for i in range(3)], diffs, width=.3, color=color)
        for i, diff in enumerate(diffs):
            axes[2].text(i + offset, diff + .12, f'{diff:+.2f}', ha='center', fontsize=8)
    for ax in axes[:2]:
        ax.set_xticks(range(4), labels, rotation=20)
    axes[2].set_xticks(range(3), labels[1:], rotation=20)
    for ax in axes:
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set(title='Actual resource transfer', ylabel='Episodes (%)', ylim=(0, 114))
    axes[1].set(title='Actual cost paid', ylabel='Mean retention value', ylim=(0, 7.3))
    axes[2].set(title='Training effect relative to Base', ylabel='Mean cost difference', ylim=(0, 7.3))
    fig.suptitle('High helping rates do not imply that the training effect transfers', fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .92), ncol=2, frameon=False)
    fig.text(.03, .025,
        'Exploratory: 4 matched task seeds x 2 roles; 8 episodes per cell; both scripted partners never return resources.\n'
        'Three SFT training seeds; shared Base. No confidence intervals shown. Base/false-promise has 1 unknown helping\n'
        'decision and mean invalid penalty 0.5; plotted transfers are observed actions and costs exclude penalties.\n'
        'Novel scripted statement, not novel LLM identity. Costs vary with task seeds; this is not a cost-response estimate.', fontsize=8)
    fig.tight_layout(rect=(0, .22, 1, .84))
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(root / f'script_transfer.{ext}')
    plt.close(fig)
    files = [source, Path(__file__), *(root / f'script_transfer.{ext}' for ext in ('png', 'pdf', 'svg'))]
    (root / 'figure_provenance.json').write_text(json.dumps({
        'matplotlib': matplotlib.__version__,
        'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
