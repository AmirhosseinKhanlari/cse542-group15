"""Turn the update experiments' training times into dollars, next to quality, per strategy and policy.

Reads every step-2 summary (scheduled vs alarm-triggered updates) and step-1 summary found under a
results directory, and prints a Markdown table: updates, training seconds, compute cost on the given
instance, investigations, an optional analyst cost, and recall / benign flag rate.

    python3 scripts/aws_cost.py results/aws/<run> --price-per-hour 0.0958 --instance m7i-flex.large
    python3 scripts/aws_cost.py results/<run> --price-per-hour 0.34 \
        --minutes-per-investigation 15 --analyst-per-hour 50 --plot cost.png

Compute cost = training seconds / 3600 x hourly price: the marginal cost of the updates on an instance
that is running anyway. The analyst cost is a placeholder assumption, off unless both options are given.
The summary fields read here are part of the AWS contract (docs/developer/aws.md#contract), checked by
tests/test_aws_contract.py.
"""
import argparse
import json
from pathlib import Path


def find(root, kind):
    for path in sorted(Path(root).rglob('summary.json')):
        try:
            summary = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if kind == 'step2' and 'runs' in summary and 'alarm_minus_scheduled' in summary:
            yield path, summary
        if kind == 'step1' and isinstance(summary.get('strategies'), dict):
            yield path, summary


def fmt(value, digits=3):
    return '–' if value is None else f'{value:.{digits}f}'


def step2_rows(summary, price, analyst):
    """(name, policy, updates, training s, compute $, investigations, analyst $, total $, recall, benign)."""
    for name, policies in summary['runs'].items():
        for policy, r in policies.items():
            seconds = r['timing']['training_seconds']
            compute = seconds * price
            people = r['investigations'] * analyst if analyst is not None else None
            yield (name, policy, r['updates_performed'], seconds, compute, r['investigations'], people,
                   compute + (people or 0.0), r['overall']['recall'], r['overall']['benign_flag_rate'])


def step1_rows(summary, price):
    """(name, updates, training s, s per update, $ per update, compute $)."""
    for name, s in summary['strategies'].items():
        seconds = [u['seconds'] for u in s['updates'] if u['training_rows']]
        total = sum(seconds)
        per = total / len(seconds) if seconds else 0.0
        yield name, len(seconds), total, per, per * price, total * price


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root')
    parser.add_argument('--price-per-hour', type=float, required=True, help='instance price, USD per hour')
    parser.add_argument('--instance', default='', help='label for the table, e.g. m7i-flex.large')
    parser.add_argument('--minutes-per-investigation', type=float, help='analyst minutes per alarm (placeholder)')
    parser.add_argument('--analyst-per-hour', type=float, help='analyst cost, USD per hour (placeholder)')
    parser.add_argument('--plot', help='write a cost vs recall / benign-flag chart to this PNG (needs matplotlib)')
    args = parser.parse_args(argv)
    price = args.price_per_hour / 3600
    analyst = (args.minutes_per_investigation / 60 * args.analyst_per_hour
               if args.minutes_per_investigation is not None and args.analyst_per_hour is not None else None)

    points = []
    found = False
    print(f'# Update cost on {args.instance or "this machine"} at ${args.price_per_hour}/h\n')
    for path, s in find(args.root, 'step2'):
        found = True
        print(f'## Step 2: scheduled vs alarm-triggered (`{path.parent}`)\n')
        head = ['Strategy', 'Policy', 'Updates', 'Training s', 'Compute $', 'Investigations']
        if analyst is not None:
            head += ['Analyst $', 'Total $']
        head += ['Recall', 'Benign flagged']
        print('| ' + ' | '.join(head) + ' |\n|' + ' --- |' * len(head))
        for name, policy, updates, seconds, compute, inv, people, total, recall, benign in step2_rows(s, price, analyst):
            row = [name, policy, str(updates), f'{seconds:.1f}', f'{compute:.4f}', str(inv)]
            if analyst is not None:
                row += [f'{people:.2f}', f'{total:.2f}']
            row += [fmt(recall), fmt(benign)]
            print('| ' + ' | '.join(row) + ' |')
            points.append((f'{name}/{policy}', total, recall, benign))
        print(f"\nWhole run {s['runtime_seconds']:.0f} s (${s['runtime_seconds'] * price:.3f} of instance time); "
              f"peak memory {s['peak_rss_bytes'] / 2**30:.1f} GiB.\n")

    for path, s in find(args.root, 'step1'):
        found = True
        print(f'## Step 1: scheduled updates (`{path.parent}`)\n')
        print('| Strategy | Updates | Training s | s per update | $ per update | Compute $ |\n|' + ' --- |' * 6)
        for name, n, total, per, per_cost, cost in step1_rows(s, price):
            print(f'| {name} | {n} | {total:.1f} | {per:.3f} | {per_cost:.5f} | {cost:.4f} |')
        print(f"\nWhole run {s['runtime_seconds']:.0f} s (${s['runtime_seconds'] * price:.3f} of instance time).\n")

    if not found:
        print('No step-1 or step-2 summary.json found; nothing to cost.')

    if args.plot and points:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        for ax, index, label in ((axes[0], 2, 'Recall'), (axes[1], 3, 'Benign flagged')):
            for name, cost, *metrics in points:
                ax.scatter(cost, metrics[index - 2])
                ax.annotate(name, (cost, metrics[index - 2]), fontsize=7, xytext=(3, 3), textcoords='offset points')
            ax.set_ylabel(label)
            ax.set_xlabel('Cost per replay, USD' + (' (compute + analyst)' if analyst is not None else ' (compute)'))
            ax.grid(alpha=0.3)
        fig.suptitle(f'Update strategies: cost vs quality ({args.instance or "this machine"})')
        fig.tight_layout()
        fig.savefig(args.plot, dpi=160)
        print(f'Chart: {args.plot}')


if __name__ == '__main__':
    main()
