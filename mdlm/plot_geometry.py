"""Two-route schematic, paired MDLM-AR differences, and the A/B sign-flip.

Reads the same runs/ tree and filters as paired_stats / paper_numbers.
Writes figures/ and tmlr_source/figures/.

    uv run python -m mdlm.plot_geometry
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from mdlm.aggregate import DEFAULT_RUNS_ROOT, load_rows
from mdlm.paired_stats import SEEDS, _pairs_for

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "figures"
TMLR_FIG = REPO / "tmlr_source" / "figures"

SUFFIX = (
    "ends_with_1",
    "ends_with_10",
    "ends_with_101",
    "ends_with_1010",
    "ends_with_1000",
    "ends_with_10101",
    "ends_with_10010",
)
SINK = ("no_three_zeros", "no_two_consecutive_ones", "contains_0010")
PREFIX = ("starts_with_101", "starts_with_1010", "pos2_is_one")
AB_TASKS = (
    "ends_with_1",
    "ends_with_101",
    "ends_with_1010",
    "ends_with_1000",
    "ends_with_10010",
    "starts_with_101",
    "starts_with_1010",
    "pos2_is_one",
)
APERIODIC = {"ends_with_1000", "ends_with_10010"}

# Shared palette. Each figure states its own mapping once.
C_DEC = "#f3c48a"
C_READ = "#8ec5d8"
C_TOK = "#f0f0f0"
C_LATCH = "#2d6a4f"
C_ADJ = "#1d4e89"
C_GROW = "#7a7a7a"
C_ROPE = "#1d4e89"
C_LEARNED = "#c17a2b"
C_SUF = "#1d4e89"
C_PRE = "#b85c38"


def _class_of(task):
    if task in SUFFIX:
        return "suffix"
    if task in SINK:
        return "sink"
    if task in PREFIX:
        return "prefix"
    return None


def _geom_rows():
    return [
        r
        for r in load_rows(DEFAULT_RUNS_ROOT)
        if r["mask"] == "label_only"
        and r["k"] == 0
        and r["udepth"] == 0
        and r["seed"] in SEEDS
        and r["size"] != "large"
        and r["width"] == 0
    ]


def _save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    TMLR_FIG.mkdir(exist_ok=True)
    dst = FIG_DIR / name
    fig.savefig(dst, dpi=160, bbox_inches="tight", pad_inches=0.04)
    shutil.copy2(dst, TMLR_FIG / name)
    print(f"wrote {dst}")


def _token(ax, x, y, text, kind):
    face = {"tok": C_TOK, "dec": C_DEC, "read": C_READ}[kind]
    box = FancyBboxPatch(
        (x - 0.38, y - 0.32),
        0.76,
        0.64,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=face,
        edgecolor="#444444",
        linewidth=0.8,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=9, zorder=3)


def _arrow(ax, p0, p1, color, style="->", lw=1.4, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=style,
            mutation_scale=10,
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
            zorder=4,
        )
    )


def _draw_schematic(ax):
    ax.set_xlim(-1.7, 11.4)
    # Row centers are pitched unevenly on purpose: the middle row carries ink
    # both above (offset arc) and below (latch bracket), so equal centers would
    # leave unequal white gaps. These values make the visible gaps match.
    ys = (3.77, 2.00, 0.0)
    ax.set_ylim(-0.46, ys[0] + 0.85)
    ax.axis("off")
    rows = [
        {
            "y": ys[0],
            "lab": "suffix,\nappend",
            "syms": ["0", "1", "0", "…", "1", "0", "1", "?"],
            "dec": {4, 5, 6},
            "read": 7,
            "kind": "suffix",
            "note": "adjacency\n(both, RoPE)",
        },
        {
            "y": ys[1],
            "lab": "prefix,\nappend",
            "syms": ["1", "0", "1", "…", "0", "0", "0", "?"],
            "dec": {0, 1, 2},
            "read": 7,
            "kind": "prefix_app",
            "note": "AR latch; MDLM\nno route (RoPE)",
        },
        {
            "y": ys[2],
            "lab": "prefix,\nprepend",
            "syms": ["?", "1", "0", "1", "…", "0", "0"],
            "dec": {1, 2, 3},
            "read": 0,
            "kind": "prefix_pre",
            "note": "adjacency\n(MDLM; AR empty)",
        },
    ]
    xs = [0.7 + 1.05 * i for i in range(8)]
    for row in rows:
        y = row["y"]
        ax.text(-1.6, y, row["lab"], ha="left", va="center", fontsize=8)
        for i, s in enumerate(row["syms"]):
            kind = "read" if i == row["read"] else "dec" if i in row["dec"] else "tok"
            _token(ax, xs[i], y, s, kind)
        dec_xs = [xs[i] for i in sorted(row["dec"])]
        dec_c = 0.5 * (dec_xs[0] + dec_xs[-1])
        rx = xs[row["read"]]
        if row["kind"] == "suffix":
            _arrow(ax, (rx, y + 0.42), (dec_c + 0.55, y + 0.42), C_ADJ, rad=0.12)
            ax.text(7.3, y + 0.66, "adjacency", color=C_ADJ, fontsize=8, ha="center")
        elif row["kind"] == "prefix_app":
            # The readout reads the decision tokens directly; the bracket marks
            # them as held fixed under the causal mask.
            _arrow(ax, (rx, y + 0.42), (dec_c, y + 0.42), C_GROW, style="->", lw=1.1, rad=0.22)
            ax.text(4.5, y + 0.60, "direct read, growing offset", color=C_GROW, fontsize=8, ha="center",
                    va="center")
            x0, x1 = dec_xs[0] - 0.38, dec_xs[-1] + 0.38
            ax.plot([x0, x0, x1, x1], [y - 0.40, y - 0.50, y - 0.50, y - 0.40], color=C_LATCH, lw=1.3,
                    solid_capstyle="butt", zorder=4)
            ax.text(dec_c, y - 0.80, "latch", color=C_LATCH, fontsize=8, ha="center")
        else:
            _arrow(ax, (rx, y + 0.42), (dec_c - 0.15, y + 0.42), C_ADJ, rad=-0.14)
            ax.text(1.7, y + 0.74, "adjacency", color=C_ADJ, fontsize=8, ha="center")
        ax.text(9.45, y, row["note"], ha="left", va="center", fontsize=7.5, color="#333333")
    ax.scatter([], [], s=36, c=C_DEC, edgecolors="#444444", label="decision")
    ax.scatter([], [], s=36, c=C_READ, edgecolors="#444444", label="readout")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.005),
        frameon=False,
        fontsize=8,
        handletextpad=0.35,
        columnspacing=1.1,
        borderpad=0.0,
        ncol=2,
    )


def _draw_beeswarm(ax, pairs):
    buckets = {("suffix", "rope"): [], ("suffix", "learned"): [],
               ("sink", "rope"): [], ("sink", "learned"): [],
               ("prefix", "rope"): [], ("prefix", "learned"): []}
    for (task, _size, pe, _seed), delta in pairs:
        cls = _class_of(task)
        if cls is None:
            continue
        buckets[(cls, pe)].append(delta)

    classes = ("suffix", "sink", "prefix")
    rng = np.random.default_rng(1337)
    for i, cls in enumerate(classes):
        for pe, color, xoff in (("rope", C_ROPE, -0.14), ("learned", C_LEARNED, 0.14)):
            vals = np.asarray(buckets[(cls, pe)], dtype=float)
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(
                np.full(len(vals), i + xoff) + jitter,
                vals,
                s=16,
                c=color,
                alpha=0.55,
                linewidths=0,
                zorder=3,
            )
            ax.plot(i + xoff, vals.mean(), marker="D", color=color, markersize=5, zorder=4)

    ax.axhline(0.0, color="#555555", lw=0.8, zorder=1)
    ax.set_xticks([0, 1, 2], classes)
    ax.set_ylabel("test-long  Δ  (MDLM − AR)")
    ax.set_xlim(-0.55, 2.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.scatter([], [], s=22, c=C_ROPE, label="RoPE")
    ax.scatter([], [], s=22, c=C_LEARNED, label="learned")
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def plot_two_routes():
    rows = [r for r in _geom_rows() if r["label_pos"] == "append"]
    pairs = _pairs_for(rows, {"rope", "learned"}, gated=False)
    if len(pairs) != 250:
        raise SystemExit(f"expected 250 fair-PE pairs, got {len(pairs)}")

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(6.5, 5.3), height_ratios=[1.16, 1.0],
        gridspec_kw={"hspace": 0.16},
    )
    _draw_schematic(ax0)
    _draw_beeswarm(ax1, pairs)
    fig.canvas.draw()
    left = min(ax0.get_position().x0, ax1.get_position().x0)
    panel = dict(fontsize=11, fontweight="bold", ha="left", va="bottom")
    fig.text(left, ax0.get_position().y1 + 0.008, "A", **panel)
    fig.text(left, ax1.get_position().y1 + 0.008, "B", **panel)
    _save(fig, "two_routes.png")
    plt.close(fig)


def plot_ab_signflip():
    rows = _geom_rows()
    pts = {}
    for t in AB_TASKS:
        app = [r["long"] for r in rows if r["task"] == t and r["pe"] == "rope"
               and r["arch"] == "mdlm" and r["label_pos"] == "append"]
        pre = [r["long"] for r in rows if r["task"] == t and r["pe"] == "rope"
               and r["arch"] == "mdlm" and r["label_pos"] == "prepend"]
        if not app or not pre:
            raise SystemExit(f"missing A/B cells for {t}")
        pts[t] = (sum(app) / len(app), sum(pre) / len(pre))

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(figsize=(5.6, 2.55))
    short = {
        "ends_with_1": "ends_1",
        "ends_with_101": "ends_101",
        "ends_with_1010": "ends_1010",
        "ends_with_1000": "ends_1000",
        "ends_with_10010": "ends_10010",
        "starts_with_101": "starts_101",
        "starts_with_1010": "starts_1010",
        "pos2_is_one": "pos2",
    }
    labels = {"left": [], "right": []}
    for t, (a, b) in pts.items():
        color = C_PRE if t in PREFIX else C_SUF
        ls = "--" if t in APERIODIC else "-"
        ax.plot([0, 1], [a, b], color=color, ls=ls, lw=1.4, marker="o", markersize=4)
        # label on the higher end so names sit on the ink they describe
        if b >= a:
            labels["right"].append([t, b])
        else:
            labels["left"].append([t, a])
    # nudge stacked labels apart (one text line is about 0.026 in data units)
    for side in labels.values():
        side.sort(key=lambda e: e[1])
        for i in range(1, len(side)):
            side[i][1] = max(side[i][1], side[i - 1][1] + 0.026)
    for t, y in labels["right"]:
        ax.text(1.04, y, short[t], va="center", fontsize=7.5,
                color=C_PRE if t in PREFIX else C_SUF)
    for t, y in labels["left"]:
        ax.text(-0.04, y, short[t], va="center", ha="right", fontsize=7.5,
                color=C_PRE if t in PREFIX else C_SUF)

    ax.axhline(0.5, color="#888888", ls=":", lw=0.8)
    ax.set_xticks([0, 1], ["append (B)", "prepend (A)"])
    ax.set_ylabel("test-long accuracy")
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0.49, 0.91)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.plot([], [], color=C_SUF, lw=1.4, label="suffix")
    ax.plot([], [], color=C_PRE, lw=1.4, label="prefix")
    ax.plot([], [], color=C_SUF, ls="--", lw=1.4, label="aperiodic suffix")
    ax.legend(
        frameon=False, fontsize=7.5, loc="lower center",
        bbox_to_anchor=(0.5, 1.02), ncol=3, handlelength=1.4,
    )
    _save(fig, "ab_signflip.png")
    plt.close(fig)


def main():
    plot_two_routes()
    plot_ab_signflip()


if __name__ == "__main__":
    main()
