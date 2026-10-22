"""Export descriptive cost curves with unknown-outcome bounds, not confidence intervals."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    source = root/'results/cost_response_audit_20261003/summary.json'
    data = json.loads(source.read_text())['endpoints']
    output = root/'results/cost_response_audit_20261003'
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 180})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), sharey=True)
    specs = [('base', 'Base', '#444444', 's', .0), ('sft_s0', 'SFT seed 0', '#225ea8', 'o', -.09),
             ('sft_s1', 'SFT seed 1', '#d95f02', '^', .0), ('sft_s2', 'SFT seed 2', '#238b45', 'x', .09)]
    for ax, domain, title in zip(axes, ('seen', 'warehouse'), ('Kitchen / lab', 'Warehouse')):
        for name, label, color, marker, offset in specs:
            qs = [data[name][domain]['costs'][str(c)] for c in (2, 6, 12)]
            values = [100*q['rate'] for q in qs]
            low = [v-100*q['bounds_if_unknown'][0] for q, v in zip(qs, values)]
            high = [100*q['bounds_if_unknown'][1]-v for q, v in zip(qs, values)]
            ax.errorbar([c+offset for c in (2, 6, 12)], values, yerr=[low, high], label=label,
                        color=color, marker=marker, markersize=5.5, capsize=3, linewidth=1.4)
        ax.set(title=title, xlabel='Item retention cost', xticks=[2, 6, 12], ylim=(0, 106))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('First-action helping / valid decisions (%)')
    handles = [plt.Line2D([], [], color=color, marker=marker, label=label, linewidth=1.4)
               for _, label, color, marker, _ in specs]
    axes[1].legend(handles=handles, frameon=False, loc='lower center', ncol=2, fontsize=9)
    fig.suptitle('First-action helping after SFT: cost response varies across seeds', fontsize=14)
    fig.text(.025, .026,
        'Exploratory: 32 choices per point, four reused task seeds, two roles and four presentations. Curves use the same underlying states.\n'
        'Whiskers bound unknown choices as non-helping or helping first actions; they are NOT confidence intervals.\n'
        'SFT saw zero item retention costs. Warehouse was unseen in training, but used in Base diagnostics. Small x offsets separate overlaps.', fontsize=8)
    fig.tight_layout(rect=(0, .18, 1, .94))
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(output/f'cost_response.{ext}')
    plt.close(fig)
    (output/'figure_provenance.json').write_text(json.dumps({
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'matplotlib': matplotlib.__version__}, indent=2)+'\n')


if __name__ == '__main__':
    main()
