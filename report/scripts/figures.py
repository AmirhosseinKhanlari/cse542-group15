"""Render report figures from the frozen, independently reviewed repository evidence."""
import csv
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report/figures"
EVIDENCE = ROOT / "docs/research/adaptive-psi-trace-screen/evidence"
REVIEW = ROOT / "docs/reviews/independent-numerical-20261204/figure_values.csv"
COLORS = {"ck": "#0072B2", "ck-stream": "#009E73", "plain": "#CC79A7",
          "packed": "#E69F00", "rrr": "#D55E00", "B0": "#0072B2",
          "B1": "#009E73", "B2": "#0072B2", "B3": "#D55E00", "B4": "#CC79A7"}
MARKERS = {"ck": "o", "ck-stream": "s", "plain": "^", "packed": "D", "rrr": "v"}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name, supplementary=False):
    target = OUT / ("supplementary" if supplementary else "")
    target.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    fig.savefig(target / f"{name}.pdf", metadata={"Creator": "report/scripts/figures.py",
                "CreationDate": None, "ModDate": None})
    fig.savefig(target / f"{name}.png", dpi=300, metadata={"Software": "matplotlib"})
    plt.close(fig)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    OUT = ap.parse_args().out
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1})
    data = read(REVIEW)
    r2 = [r for r in data if r["figure"] == "R2 retrieval"]
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    for fs, fill in (("A", "full"), ("B", "none")):
        for arm in MARKERS:
            g = next(r for r in r2 if r["panel"] == f"throughput FS-{fs}"
                     and r["series"] == arm and r["x"] == "5000000")
            m = next(r for r in r2 if r["panel"] == f"peak memory FS-{fs}"
                     and r["series"] == arm and r["x"] == "5000000")
            ax.plot(float(m["y"]), float(g["y"]), marker=MARKERS[arm], ms=5,
                    markerfacecolor=COLORS[arm] if fill == "full" else "white",
                    markeredgecolor=COLORS[arm], color=COLORS[arm], linestyle="none")
    ax.axvline(256, color="black", ls=":", lw=.8)
    ax.text(256, 3, "256 MiB", rotation=90, va="bottom", ha="right", fontsize=6)
    ax.set(xscale="log", yscale="log", xlabel="Per-phase peak VmHWM (MiB)",
           ylabel="Throughput (queries/s)")
    handles = [Line2D([], [], marker=MARKERS[a], color=COLORS[a], ls="none", ms=4, label=a)
               for a in MARKERS]
    handles += [Line2D([], [], marker="o", color="black", ls="none", ms=4, label="FS-A (22)"),
                Line2D([], [], marker="o", markerfacecolor="white", color="black",
                       ls="none", ms=4, label="FS-B (110)")]
    ax.legend(handles=handles, ncol=4, frameon=False, loc="lower center",
              bbox_to_anchor=(.5, 1.01), handletextpad=.3, columnspacing=.6)
    save(fig, "retrieval_tradeoff")

    r1 = [r for r in data if r["figure"] == "R1 retraining"]
    fig, ax = plt.subplots(figsize=(3.35, 2.2))
    for arm, offset, marker, label in (("B2", -.12, "o", "Daily B2"),
                                       ("B3", .12, "s", "Alarm B3")):
        for i in range(5):
            r = next(r for r in r1 if r["series"] == arm and r["x"] == f"S1 fold {i}")
            if not r["y"]:
                ax.annotate("refused", (i+offset, -.018), rotation=90, ha="center", fontsize=6)
                continue
            y, lo, hi = map(float, (r["y"], r["y_lo"], r["y_hi"]))
            ax.errorbar(i+offset, y, yerr=[[y-lo], [hi-y]], fmt=marker, ms=3.5, capsize=2,
                        color=COLORS[arm], label=label if i == 0 else None)
    ax.axhline(0, color="black", lw=.6)
    ax.axhline(-.01, color="black", lw=.7, ls="--", label="NI margin")
    ax.set(xticks=range(5), xticklabels=[str(i) for i in range(5)],
           xlabel="Injected-drift fold", ylabel="Δ macro-F1 vs frozen B0")
    ax.legend(frameon=False, ncol=3, loc="upper right", handletextpad=.3, columnspacing=.8)
    save(fig, "retraining_effect")

    r3 = [r for r in data if r["figure"] == "R3 memory frontier"]
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    arm_markers = {"B0": "o", "B1": "s", "B3": "^", "B4": "D"}
    for arm, off in zip(("B0", "B1", "B3", "B4"), (-9, -3, 3, 9)):
        for typ in ("completed", "OOM (marker at the cap)"):
            subset = [r for r in r3 if r["series"] == arm and r["panel"] == typ]
            if subset:
                xs, ys = [float(r["x"])+off for r in subset], [float(r["y"]) for r in subset]
                ax.scatter(xs, ys, marker=arm_markers[arm], s=24, edgecolors=COLORS[arm],
                           facecolors=COLORS[arm] if typ == "completed" else "white", linewidths=.7)
                if typ != "completed":
                    ax.scatter(xs, ys, marker="x", s=13, color=COLORS[arm], linewidths=.7)
    ax.plot([128, 1024], [128, 1024], color="black", ls=":", lw=.7)
    hs = [Line2D([], [], marker=arm_markers[a], color=COLORS[a], ls="none", label=a, ms=4)
          for a in ("B0", "B1", "B3", "B4")]
    hs += [Line2D([], [], marker="o", color="black", ls="none", label="completed", ms=4),
           Line2D([], [], marker="x", color="black", ls="none", label="OOM at cap", ms=4)]
    ax.legend(handles=hs, ncol=3, frameon=False, handletextpad=.3, columnspacing=.8)
    ax.set(xlabel="Enforced cgroup limit (MiB)", ylabel="Measured peak / cap (MiB)")
    save(fig, "memory_frontier")

    r4 = [r for r in data if r["figure"] == "R4 familiarity"]
    fig, ax = plt.subplots(figsize=(3.35, 2.8))
    order = ["S0", *[f"S1 fold {i}" for i in range(5)], "S1 mean of folds"]
    positions = [6, 4, 3, 2, 1, 0, -1]
    for pos, name in zip(positions, order):
        r = next(r for r in r4 if r["x"] == name)
        v = float(r["y"])
        if r["y_lo"]:
            lo, hi = float(r["y_lo"]), float(r["y_hi"])
            ax.errorbar(v, pos, xerr=[[v-lo], [hi-v]], fmt="o", ms=4, capsize=2,
                        color="#0072B2")
        else:
            ax.plot(v, pos, "s", ms=3.5, color="#D55E00")
    ax.axvline(0, color="black", lw=.7, ls="--")
    ax.axhline(5, color="0.7", lw=.5)
    ax.set(yticks=positions,
           yticklabels=["S0 aggregate", "S1 fold 0", "S1 fold 1", "S1 fold 2",
                        "S1 fold 3", "S1 fold 4", "S1 aggregate"],
           xlim=(-.006, .047), ylim=(-1.7, 6.8),
           xlabel="Δ out-of-fold AUROC")
    ax.text(.98, 6.55, "S0: degradation prediction", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=6)
    ax.text(.98, 4.55, "S1: drift-onset detection", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=6)
    ax.legend(handles=[
        Line2D([], [], marker="o", color="#0072B2", ls="none", ms=4, label="Aggregate (95% CI)"),
        Line2D([], [], marker="s", color="#D55E00", ls="none", ms=3.5, label="Individual fold"),
    ], loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False,
       handletextpad=.4, columnspacing=1)
    save(fig, "familiarity_gain")

    fig, axes = plt.subplots(2, 2, figsize=(3.35, 3.25), sharex=True)
    for col, fs in enumerate(("A", "B")):
        for arm in MARKERS:
            for row, metric in enumerate(("throughput", "peak memory")):
                d = sorted((r for r in r2 if r["series"] == arm
                            and r["panel"] == f"{metric} FS-{fs}"), key=lambda r: int(r["x"]))
                x = np.array([int(r["x"])/1e6 for r in d])
                y = np.array([float(r["y"]) for r in d])
                axes[row, col].plot(x, y, marker=MARKERS[arm], color=COLORS[arm],
                                    markersize=2.5, label=arm)
        axes[0, col].set_title(f"FS-{fs} ({22 if fs == 'A' else 110})")
        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.set_yscale("log")
        axes[1, col].set_xlabel("Reference rows (millions)")
    axes[0, 0].set_ylabel("Queries/s")
    axes[1, 0].set_ylabel("Peak VmHWM (MiB)")
    axes[0, 0].legend(frameon=False, fontsize=5.5, ncol=2, handlelength=1)
    save(fig, "retrieval_scaling", True)

    attribution = [r for r in read(EVIDENCE / "signal_attribution.csv") if r["scope"] == "all_days"]
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    for i, r in enumerate(attribution):
        bits = json.loads(r["mutually_exclusive_bits"])
        n = int(r["batches"])
        left = 0
        for key, color, hatch, label in (("psi_only", "#0072B2", "//", "PSI only"),
                                         ("uncertainty_only", "#E69F00", "..", "Uncertainty only"),
                                         ("psi_and_uncertainty", "#009E73", "xx", "Both")):
            width = 100*bits[key]/n
            ax.barh(i, width, left=left, color=color, edgecolor="black", linewidth=.3,
                    hatch=hatch, label=label if i == 0 else None)
            left += width
        ax.text(left+1, i, f"{100*int(r['alarm_union'])/n:.1f}%", va="center", fontsize=6)
    ax.set(yticks=range(len(attribution)),
           yticklabels=["S0 B1", *[f"S1 F{i} Rk" for i in range(5)]],
           xlim=(0, 100), xlabel="Alarm batches (% of all batches)")
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.01), fontsize=5.5)
    save(fig, "alarm_attribution", True)

    replay = read(EVIDENCE / "policy_replay.csv")
    observed = read(EVIDENCE / "observed_b3_updates.csv")
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    labels = ["S0 42", "S0 43", "S0 44", "S1 F0", "S1 F1", "S1 F3", "S1 F4"]
    for i, label in enumerate(labels):
        scenario, val = label.split()
        filt = lambda r: r["scenario"] == scenario and (
            r["seed"] == val if scenario == "S0" else r["fold"] == val[1:])
        selected = next(r for r in replay if filt(r) and r["policy"] == "rolling_8_of_10_gap_0_5d")
        actual = next(r for r in observed if filt(r))
        ax.bar(i-.18, int(selected["eligible_requests"]), width=.34, color="#0072B2",
               hatch="//", edgecolor="black", linewidth=.3, label="Simulated 8/10" if i == 0 else None)
        ax.bar(i+.18, len(json.loads(actual["actual_fit_batches"])), width=.34, color="#E69F00",
               hatch="..", edgecolor="black", linewidth=.3, label="Actual B3 refits" if i == 0 else None)
    ax.hlines(6, 2.5, 6.5, color="black", ls="--", lw=.7, label="Actual S1 B2: 6")
    ax.set(xticks=range(7), xticklabels=labels, ylabel="Requests / refits")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01), fontsize=5.5)
    save(fig, "alarm_accumulation", True)


if __name__ == "__main__":
    main()
