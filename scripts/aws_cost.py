"""Turn the update experiments' training times into dollars, next to quality, per strategy and policy.

Reads every step-2 summary (scheduled vs alarm-triggered updates) and step-1 summary found under a
results directory, and prints a Markdown table: updates, training seconds, compute cost on the given
instance, investigations, an optional analyst cost, and recall / benign flag rate.

    python3 scripts/aws_cost.py results/aws_c6i.2xlarge_<stamp> --price-per-hour 0.34
    python3 scripts/aws_cost.py results/update_experiments_<stamp> --price-per-hour 0.34 \
        --minutes-per-investigation 15 --analyst-per-hour 50 --plot cost.png

Compute cost = training seconds / 3600 x hourly price: the marginal cost of the updates on an instance
that is running anyway. The analyst cost is a placeholder assumption, off unless both options are given.
"""
import argparse
import json
from pathlib import Path


def find(root, kind):
    for path in sorted(Path(root).rglob('summary.json')):
        summary = json.loads(path.read_text())
        if kind == 'step2' and 'runs' in summary and 'alarm_minus_scheduled' in summary:
            yield path, summary
        if kind == 'step1' and 'strategies' in summary:
            yield path, summary


def fmt(value, digits=3):
    return '–' if value is None else f'{value:.{digits}f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root')
    parser.add_argument('--price-per-hour', type=float, required=True, help='instance price, USD per hour')
    parser.add_argument('--instance', default='', help='label for the table, e.g. c6i.2xlarge')
    parser.add_argument('--minutes-per-investigation', type=float, help='analyst minutes per alarm (placeholder)')
    parser.add_argument('--analyst-per-hour', type=float, help='analyst cost, USD per hour (placeholder)')
    parser.add_argument('--plot', help='write a cost vs recall / benign-flag chart to this PNG (needs matplotlib)')
    args = parser.parse_args()
    price = args.price_per_hour / 3600
    analyst = (args.minutes_per_investigation / 60 * args.analyst_per_hour
               if args.minutes_per_investigation is not None and args.analyst_per_hour is not None else None)

    points = []
    print(f'# Update cost on {args.instance or "this machine"} at ${args.price_per_hour}/h\n')
    for path, s in find(args.root, 'step2'):
        print(f'## Step 2: scheduled vs alarm-triggered (`{path.parent}`)\n')
        head = ['Strategy', 'Policy', 'Updates', 'Training s', 'Compute $', 'Investigations']
        if analyst is not None:
            head += ['Analyst $', 'Total $']
        head += ['Recall', 'Benign flagged']
        print('| ' + ' | '.join(head) + ' |\n|' + ' --- |' * len(head))
        for name, policies in s['runs'].items():
            for policy, r in policies.items():
                seconds = r['timing']['training_seconds']
                compute = seconds * price
                row = [name, policy, str(r['updates_performed']), f'{seconds:.1f}', f'{compute:.4f}',
                       str(r['investigations'])]
                total = compute
                if analyst is not None:
                    total = compute + r['investigations'] * analyst
                    row += [f"{r['investigations'] * analyst:.2f}", f'{total:.2f}']
                row += [fmt(r['overall']['recall']), fmt(r['overall']['benign_flag_rate'])]
                print('| ' + ' | '.join(row) + ' |')
                points.append((f'{name}/{policy}', total, r['overall']['recall'], r['overall']['benign_flag_rate']))
        print(f"\nWhole run {s['runtime_seconds']:.0f} s (${s['runtime_seconds'] * price:.3f} of instance time); "
              f"peak memory {s['peak_rss_bytes'] / 2**30:.1f} GiB.\n")

    for path, s in find(args.root, 'step1'):
        print(f'## Step 1: scheduled updates (`{path.parent}`)\n')
        print('| Strategy | Updates | Training s | s per update | $ per update | Compute $ |\n|' + ' --- |' * 6)
        for name, st in s['strategies'].items():
            seconds = [u['seconds'] for u in st['updates'] if u['training_rows']]
            total = sum(seconds)
            per = total / len(seconds) if seconds else 0.0
            print(f'| {name} | {len(seconds)} | {total:.1f} | {per:.3f} | {per * price:.5f} | {total * price:.4f} |')
        print(f"\nWhole run {s['runtime_seconds']:.0f} s (${s['runtime_seconds'] * price:.3f} of instance time).\n")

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
