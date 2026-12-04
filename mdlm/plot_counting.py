"""Plot recognition accuracy vs number of loop iterations k, the counting
probe's entire result. One line per (task, pe), val (in-dist) solid and
test-long dashed, mean over seeds with min/max band.

    uv run python -m mdlm.plot_counting
"""

from __future__ import annotations

import statistics
from collections import defaultdict
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from mdlm.aggregate import DEFAULT_RUNS_ROOT, load_rows

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "figures"
TMLR_FIG = REPO / "tmlr_source" / "figures"

# Same task colors as the probe figure in run_probes.
TASK_COLOR = {"parity": "#b85c38", "mod_3_count_a": "#1d4e89", "mod_5_count_a": "#2d6a4f"}
TASK_SHORT = {"parity": "parity", "mod_3_count_a": "mod-3", "mod_5_count_a": "mod-5"}


def main():
    # Main sweep only: the weight-tied loop at the default block width. Excludes
    # the param-matched width-override controls (width > 0) and the large-block
    # scale check (size == "large"), which would otherwise be averaged into the
    # same (task, pe) lines.
    rows = [r for r in load_rows(DEFAULT_RUNS_ROOT)
            if r["k"] > 0 and r["dense"] and r["width"] == 0 and r["udepth"] == 0
            and r["size"] == "small"]
    if not rows:
        print("no looped/dense counting runs found")
        return
    # group: (task, pe) -> k -> list of (val, long)
    groups: dict[tuple, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["task"], r["pe"])][r["k"]].append((r["val"], r["long"]))

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    for (task, pe), byk in sorted(groups.items()):
        ks = sorted(byk)
        val_m = [statistics.mean(v for v, _ in byk[k]) for k in ks]
        long_m = [statistics.mean(l for _, l in byk[k]) for k in ks]
        c = TASK_COLOR[task]
        mfc = c if pe == "rope" else "white"
        ax.plot(ks, val_m, "-o", color=c, lw=1.4, markersize=4, markerfacecolor=mfc)
        ax.plot(ks, long_m, "--s", color=c, lw=1.1, alpha=0.7, markersize=3.5, markerfacecolor=mfc)
    ax.axhline(0.5, color="#888888", ls=":", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("loop iterations k")
    ax.set_ylabel("recognition accuracy")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [Line2D([], [], color=TASK_COLOR[t], lw=1.4, label=TASK_SHORT[t])
               for t in ("parity", "mod_3_count_a", "mod_5_count_a")]
    handles += [
        Line2D([], [], color="#444444", marker="o", lw=0, markersize=4, label="RoPE"),
        Line2D([], [], color="#444444", marker="o", lw=0, markersize=4,
               markerfacecolor="white", label="NoPE"),
        Line2D([], [], color="#444444", ls="--", lw=1.1, label="test-long"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=1.2)
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    TMLR_FIG.mkdir(exist_ok=True)
    out = FIG_DIR / "counting_vs_k.png"
    fig.savefig(out, dpi=160)
    shutil.copy2(out, TMLR_FIG / out.name)
    print(f"wrote {out}")

    # also print the table
    print(f"\n{'task':14} {'pe':6} {'k':>3} {'n':>2} {'val':>13} {'long':>13}")
    for (task, pe), byk in sorted(groups.items()):
        for k in sorted(byk):
            vals = byk[k]
            vm = statistics.mean(v for v, _ in vals)
            vs = statistics.pstdev([v for v, _ in vals]) if len(vals) > 1 else 0.0
            lm = statistics.mean(l for _, l in vals)
            ls = statistics.pstdev([l for _, l in vals]) if len(vals) > 1 else 0.0
            print(f"{task:14} {pe:6} {k:>3} {len(vals):>2} {vm:.3f}±{vs:.3f}   {lm:.3f}±{ls:.3f}")


if __name__ == "__main__":
    main()
