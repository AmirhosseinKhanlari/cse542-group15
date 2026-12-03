"""Plot the fixed-budget experiment A enrichment grid."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, pop in result['populations'].items():
        rows = [r for r in pop['records']
                if r['policy'] == 'fixed_budget_ranking' and r['tail'] == 'high']
        rows.sort(key=lambda r: r['nominal_coverage'])
        ax.plot([r['coverage'] * 100 for r in rows],
                [r['enrichment'] for r in rows], marker='o', label=name.replace('_', ' '))
    ax.axhline(1, color='grey', linestyle='--', linewidth=1)
    ax.axhline(1.5, color='grey', linestyle=':', linewidth=1)
    ax.set(xscale='log', xlabel='Selected flows (%)', ylabel='Error enrichment',
           title='Familiarity ranking at matched budgets (exploratory)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
