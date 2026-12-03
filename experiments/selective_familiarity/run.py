"""Run the retrospective analyses using previously prepared local caches only."""
import argparse
from pathlib import Path

from experiments.selective_familiarity import experiment_a, experiment_b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='existing workload, artifact and cache root')
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    parser.add_argument('--experiment', choices=('A', 'B'), required=True)
    parser.add_argument('--primary-bootstrap', type=int, default=2000)
    parser.add_argument('--secondary-bootstrap', type=int, default=500)
    parser.add_argument('--permutations', type=int, default=200)
    args = parser.parse_args()
    if args.experiment == 'A':
        result = experiment_a.run(args.root, primary_boot=args.primary_bootstrap,
                                  secondary_boot=args.secondary_bootstrap)
        experiment_a.write_outputs(result, args.out)
    else:
        result = experiment_b.run(args.root, primary_boot=args.primary_bootstrap,
                                  secondary_boot=args.secondary_bootstrap, n_cmi_perm=args.permutations)
        experiment_b.write_outputs(result, args.out)
    print(f"{args.experiment}: {result['decision']['status']}; outputs: {args.out}")


if __name__ == '__main__':
    main()
