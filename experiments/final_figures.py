"""Draft figures for docs/results/ from the committed curated CSVs only (docs/results/tables; no S3 access needed).

These are working figures for reading the results; restyle freely for the report (every input column is documented in
docs/results/08-artifact-index.md). Needs the opt-in dependency group `analysis`: `uv sync --frozen --group analysis`.

    .venv/bin/python -m experiments.final_figures --tables docs/results/tables --out docs/results/figures
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _plt():
    from pipeline.optional import require
    matplotlib = require('matplotlib', 'analysis', 'figure generation')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.dpi': 120, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def memory_frontier(t, out, plt):
    d = pd.read_csv(t / 'memory_frontier_cells.csv')
    d = d[d.matrix.str.startswith('e2-memory-budget')]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, arm in enumerate(['B0', 'B1', 'B3', 'B4']):
        g = d[d.arm == arm]
        x = g.job_memory_limit_mib + (i - 1.5) * 8
        ok = g.outcome.isin(['verified', 'envelope_verified'])
        ax.scatter(x[ok], g.job_peak_memory_mib[ok], marker='o', label=f'{arm} completed', color=f'C{i}')
        ax.scatter(x[~ok], g.job_memory_limit_mib[~ok], marker='x', color=f'C{i}', label=f'{arm} OOM (at cap)')
    caps = sorted(d.job_memory_limit_mib.unique())
    ax.plot(caps, caps, ls=':', color='grey', lw=1, label='cap')
    ax.set(xlabel='enforced job memory limit (MiB, cgroup memory.max)', ylabel='job-slice memory.peak (MiB)',
           title='E2b memory frontier (S0, TRAIN 160K; x = OOM-killed at cap)')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / 'e2b_memory_frontier.png')
    plt.close(fig)


def retrieval_scaling(t, out, plt):
    d = pd.read_csv(t / 'retrieval_scaling.csv')
    d = d[d.experiment == 'R12']
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True)
    for col, fs in enumerate(['A', 'B']):
        for arm, g in d[d.feature_set == fs].groupby('arm'):
            g = g.sort_values('reference_rows')
            axes[0, col].errorbar(g.reference_rows, g.qps_mean, yerr=[g.qps_mean - g.qps_ci95_lo, g.qps_ci95_hi - g.qps_mean],
                                  marker='o', ms=3, label=arm, capsize=2)
            axes[1, col].plot(g.reference_rows, g.peak_mib_mean, marker='o', ms=3, label=arm)
        axes[0, col].set(title=f'feature set {fs}', yscale='log', ylabel='queries / s')
        axes[1, col].set(xscale='log', yscale='log', xlabel='reference rows', ylabel='peak MiB (VmHWM)', xlim=(3.5e5, 6.5e6))
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('R1/R2 exact retrieval scalability (447K-5M rows, mean and t-CI95 over 3 repeats)')
    fig.tight_layout()
    fig.savefig(out / 'r12_retrieval_scaling.png')
    plt.close(fig)


def e5_effectiveness(t, out, plt):
    d = pd.read_csv(t / 'e5_claims_vs_frozen.csv')
    d = d[d.metric == 'd_macro_f1'].copy()
    d['label'] = d.matrix.str.replace('e5-', '') + ' ' + d.workload_id.str[:6] + ' ' + d.arm
    d = d.sort_values(['matrix', 'workload_id', 'arm'])
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(d) + 1))
    y = np.arange(len(d))
    ax.errorbar(d.point_mean, y, xerr=[d.point_mean - d.ci_lo_min, d.ci_hi_max - d.point_mean], fmt='o', ms=3, capsize=2)
    ax.axvline(0, color='grey', lw=1)
    ax.axvline(-0.01, color='grey', lw=1, ls=':')
    ax.set_yticks(y, d.label, fontsize=7)
    ax.set(xlabel='paired Δ macro-F1 vs frozen B0 (evaluation-only rows; widest per-seed CI95)',
           title='E5 retraining effect vs frozen (S0: 3 seeds; S1: per fold)')
    fig.tight_layout()
    fig.savefig(out / 'e5_effect_vs_frozen.png')
    plt.close(fig)


def psi_knn(t, out, plt):
    d = pd.read_csv(t / 'psi_knn_batch.csv')
    d = d[(d.status == 'ok') & (d.with_maxprob.astype(str) == 'True')]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    models = ['maxprob', 'psi', 'knn', 'psi+knn']
    for i, (wid, g) in enumerate(d.groupby('workload_id', sort=False)):
        g = g.set_index('model').reindex(models)
        ax.plot(models, g.auroc_oof, marker='o', label=f"{g.scenario.dropna().iloc[0]} {wid[:6]}")
    ax.set(ylabel='out-of-fold AUROC (LODO)', title='PSI + kNN (pre-registered): each set with the uncertainty share')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'psi_knn_auroc.png')
    plt.close(fig)


def spark(t, out, plt):
    d = pd.read_csv(t / 'spark_scaling.csv')
    d = d[d.superseded_by.isna() & (d.outcome == 'verified')].sort_values('nodes')
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.bar(d.nodes.astype(str) + ' nodes\n(1+' + (d.nodes - 1).astype(str) + ')', d.throughput_flows_per_s)
    for x, v in enumerate(d.throughput_flows_per_s):
        ax.text(x, v, f'{v:,.0f}', ha='center', va='bottom', fontsize=8)
    ax.set(ylabel='flows / s', title='P2 Spark B1d gang (5,000-flow batches)')
    fig.tight_layout()
    fig.savefig(out / 'p2_spark_gangs.png')
    plt.close(fig)


def e1(t, out, plt):
    d = pd.read_csv(t / 'e1_ingestion.csv')
    d['strategy'] = d.axes_no_seed.str.extract(r'strategy": "([a-z_]+)')
    d = d.sort_values('throughput_flows_per_s_mean')
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.barh(d.strategy, d.throughput_flows_per_s_mean,
            xerr=[d.throughput_flows_per_s_mean - d.throughput_flows_per_s_ci95_lo,
                  d.throughput_flows_per_s_ci95_hi - d.throughput_flows_per_s_mean], capsize=2)
    ax.set(xlabel='steady throughput (flows / s, mean and t-CI95 over 5 repeats)', title='E1 ingestion strategy (B0)')
    fig.tight_layout()
    fig.savefig(out / 'e1_ingestion.png')
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', default='docs/results/tables')
    ap.add_argument('--out', default='docs/results/figures')
    a = ap.parse_args(argv)
    t, out = Path(a.tables), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    for fn in (memory_frontier, retrieval_scaling, e5_effectiveness, psi_knn, spark, e1):
        fn(t, out, plt)
    print(sorted(p.name for p in out.glob('*.png')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
