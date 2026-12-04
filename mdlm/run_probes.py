"""Run the two probes across the headline configs and emit a figure + table.

Counting: running-count decodability vs denoising iteration (in-dist climbs, OOD
flat) — the mechanistic signature of iteration-as-recurrence.
Geometry: DFA-state decodability train/short/long for generalizing vs collapsing
configs, showing the state stays decodable where the *readout* collapses.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mdlm.probe import counting_iteration_probe, geometry_probe

RUNS = Path(__file__).resolve().parent.parent / "runs"
FIG = Path(__file__).resolve().parent.parent / "figures"
TMLR_FIG = Path(__file__).resolve().parent.parent / "tmlr_source" / "figures"
ANALYSIS = Path(__file__).resolve().parent.parent / "analysis"
SEEDS = (1337, 1338, 1339)


def _dev():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def run_counting(device):
    """Average acc-by-iteration over seeds for parity & mod_3, rope k16."""
    results = {}
    for task in ("parity", "mod_3_count_a"):
        per_seed_train, per_seed_long = [], []
        for s in SEEDS:
            rd = RUNS / task / f"mdlm_small_rope_append_label_only_k16_dense_s{s}"
            if not (rd / "checkpoint.pt").exists():
                continue
            r = counting_iteration_probe(rd, device)
            per_seed_train.append(r["acc_by_iter"]["train"])
            per_seed_long.append(r["acc_by_iter"].get("test_long", []))
        if not per_seed_train:
            continue
        L = min(len(x) for x in per_seed_train)
        train_m = [statistics.mean(x[i] for x in per_seed_train) for i in range(L)]
        long_m = [statistics.mean(x[i] for x in per_seed_long if len(x) > i) for i in range(L)]
        results[task] = {"train": train_m, "test_long": long_m, "n_seeds": len(per_seed_train)}
    return results


def run_geometry(device):
    configs = [
        ("ends_with_101", "suffix", "mdlm_small_rope_append_label_only"),     # generalizes
        ("ends_with_101", "suffix", "mdlm_small_rope_prepend_label_only"),    # collapses (A/B)
        ("ends_with_101", "suffix", "mdlm_small_learned_append_label_only"),  # collapses (learned)
        ("starts_with_101", "prefix", "mdlm_small_rope_append_label_only"),   # collapses
        ("starts_with_101", "prefix", "mdlm_small_rope_prepend_label_only"),  # generalizes (A)
        ("no_three_zeros", "sink", "mdlm_small_rope_append_label_only"),      # generalizes
    ]
    rows = []
    for task, cls, stem in configs:
        accs = {"train_acc": [], "test_short_acc": [], "test_long_acc": [], "behavior_test_long": []}
        for s in SEEDS:
            rd = RUNS / task / f"{stem}_s{s}"
            if not (rd / "checkpoint.pt").exists():
                continue
            r = geometry_probe(rd, device)
            for kk in accs:
                if kk in r:
                    accs[kk].append(r[kk])
        if not accs["train_acc"]:
            continue
        rows.append({
            "task": task, "class": cls, "config": stem.replace("mdlm_small_", "").replace("_label_only", ""),
            **{kk: round(statistics.mean(v), 3) for kk, v in accs.items() if v},
        })
    return rows


def plot_counting(results):
    FIG.mkdir(exist_ok=True)
    TMLR_FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    # task colors shared with plot_counting.py
    colors = {"parity": "#b85c38", "mod_3_count_a": "#1d4e89"}
    short = {"parity": "parity", "mod_3_count_a": "mod-3"}
    for task, d in results.items():
        it = list(range(1, len(d["train"]) + 1))
        c = colors.get(task, "C0")
        name = short.get(task, task)
        ax.plot(it, d["train"], "-o", color=c, lw=1.4, markersize=3.5,
                label=f"{name} train (in-dist)")
        ax.plot(it, d["test_long"], "--s", color=c, lw=1.1, alpha=0.7, markersize=3.5,
                label=f"{name} test-long (OOD)")
    ax.axhline(0.5, color="#888888", ls=":", lw=0.8)
    ax.set_xlabel("denoising iteration")
    ax.set_ylabel("running-count decodability")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    out = FIG / "counting_probe_iterations.png"
    fig.savefig(out, dpi=160)
    shutil.copy2(out, TMLR_FIG / out.name)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true",
                    help="redraw the counting figure from analysis/probe_results.json")
    args = ap.parse_args()
    if args.replot:
        cached = json.loads((ANALYSIS / "probe_results.json").read_text())
        plot_counting(cached["counting"])
        return
    device = _dev()
    counting = run_counting(device)
    plot_counting(counting)
    geom = run_geometry(device)
    ANALYSIS.mkdir(exist_ok=True)
    (ANALYSIS / "probe_results.json").write_text(json.dumps({"counting": counting, "geometry": geom}, indent=2))
    print("\n=== geometry probe (DFA-state decodability, mean over seeds) ===")
    print(f"{'task':16} {'class':7} {'config':18} {'train':>6} {'short':>6} {'long':>6}")
    for r in geom:
        print(f"{r['task']:16} {r['class']:7} {r['config']:18} "
              f"{r.get('train_acc', 0):6.3f} {r.get('test_short_acc', 0):6.3f} {r.get('test_long_acc', 0):6.3f}")


if __name__ == "__main__":
    main()
