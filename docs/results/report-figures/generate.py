"""Plot independently reviewed figure values without running experiments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VALUES = ROOT / "docs/reviews/independent-numerical-20261204/figure_values.csv"
COLORS = {"B-orc": "#7665a8", "B2": "#0072b2", "B3": "#d55e00",
          "ck": "#0072b2", "ck-stream": "#009e73", "plain": "#cc79a7",
          "packed": "#e69f00", "rrr": "#d55e00", "B0": "#0072b2",
          "B1": "#009e73", "B4": "#7665a8"}
MARKERS = {"ck": "o", "ck-stream": "s", "plain": "^", "packed": "D", "rrr": "v"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with VALUES.open(newline="") as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + ".png"), dpi=400, metadata={"Software": "matplotlib"})
        fig.savefig(out / (name + ".pdf"), metadata={"Creator": "report-figures/generate.py",
                    "CreationDate": None, "ModDate": None})
        plt.close(fig)

    r1 = [r for r in rows if r["figure"] == "R1 retraining"]
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    for arm, offset, label in (("B-orc", -.20, "One post-onset refit"),
                               ("B2", 0, "Daily schedule"), ("B3", .20, "Drift-triggered")):
        for i in range(5):
            r = next(r for r in r1 if r["series"] == arm and r["x"] == f"S1 fold {i}")
            if not r["y"]:
                ax.annotate("refused", (i+offset, -.019), ha="center", fontsize=8, rotation=90)
                continue
            y, lo, hi = map(float, (r["y"], r["y_lo"], r["y_hi"]))
            ax.errorbar(i+offset, y, yerr=[[y-lo], [hi-y]], marker="o", markersize=4,
                        capsize=2, color=COLORS[arm], label=label if i == 0 else None)
    ax.axhline(0, color="black", lw=.7)
    ax.set(xticks=range(5), xticklabels=[f"Fold {i}" for i in range(5)],
           ylabel="Δ macro-F1 versus frozen B0", xlabel="Injected-drift workload")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    save(fig, "retraining_effect")

    r2 = [r for r in rows if r["figure"] == "R2 retrieval"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True)
    for col, fs in enumerate(("A", "B")):
        for arm in ("ck", "ck-stream", "plain", "packed", "rrr"):
            for row, metric in enumerate(("throughput", "peak memory")):
                data = sorted((r for r in r2 if r["series"] == arm and r["panel"] == f"{metric} FS-{fs}"),
                              key=lambda r: int(r["x"]))
                x = [int(r["x"])/1e6 for r in data]
                y = np.array([float(r["y"]) for r in data])
                if row == 0:
                    lo, hi = (np.array([float(r[k]) for r in data]) for k in ("y_lo", "y_hi"))
                    axes[row, col].errorbar(x, y, yerr=[y-lo, hi-y], capsize=1.5,
                                            marker=MARKERS[arm], markersize=3, linewidth=1,
                                            color=COLORS[arm], label=arm)
                else:
                    axes[row, col].plot(x, y, marker=MARKERS[arm], markersize=3, linewidth=1,
                                        color=COLORS[arm], label=arm)
        axes[0, col].set_title(f"FS-{fs}: {22 if fs == 'A' else 110} features")
        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.set_yscale("log")
        axes[1, col].set_xlabel("Reference rows (millions)")
    axes[0, 0].set_ylabel("Queries / second")
    axes[1, 0].set_ylabel("Peak VmHWM (MiB)")
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "retrieval_scaling")

    r3 = [r for r in rows if r["figure"] == "R3 memory frontier"]
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    for arm, off in zip(("B0", "B1", "B3", "B4"), (-9, -3, 3, 9)):
        for typ in ("completed", "OOM (marker at the cap)"):
            subset = [r for r in r3 if r["series"] == arm and r["panel"] == typ]
            if not subset:
                continue
            ax.scatter([float(r["x"])+off for r in subset], [float(r["y"]) for r in subset],
                       marker="o" if typ == "completed" else "x", s=28, color=COLORS[arm],
                       label=f"{arm} {'complete' if typ == 'completed' else 'OOM'}")
    ax.plot([128, 1024], [128, 1024], color="grey", ls=":", lw=.8, label="Cap")
    ax.set(xlabel="Enforced job memory cap (MiB)", ylabel="Peak job memory (MiB)")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    save(fig, "memory_frontier")

    r4 = [r for r in rows if r["figure"] == "R4 familiarity"]
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    order = ["S0", "S1 fold 0", "S1 fold 1", "S1 fold 2", "S1 fold 3", "S1 fold 4", "S1 mean of folds"]
    for i, name in enumerate(order):
        r = next(r for r in r4 if r["x"] == name)
        val = float(r["y"])
        if r["y_lo"]:
            lo, hi = float(r["y_lo"]), float(r["y_hi"])
            ax.errorbar(i, val, yerr=[[val-lo], [hi-val]], fmt="o", capsize=3, color="#0072b2")
        else:
            ax.plot(i, val, "o", color="#d55e00", markersize=4)
    ax.axhline(0, color="black", lw=.7)
    ax.set(xticks=range(len(order)), xticklabels=order, ylabel="Δ OOF AUROC: full − (PSI + uncertainty)")
    ax.tick_params(axis="x", labelrotation=35)
    save(fig, "familiarity_increment")


if __name__ == "__main__":
    main()
