"""Task-level uncertainty for the paired MDLM-vs-AR comparison.

The sign test in ``mdlm.paired_stats`` treats every (task, PE, size, seed) pair
as independent. Here tasks are the clusters and seeds the replicates: per-task
means with seed-bootstrap intervals, a two-level (task, then seed) bootstrap of
the equal-weight mean over tasks, and a sign test over tasks.

    uv run python -m mdlm.task_stats
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from mdlm.aggregate import DEFAULT_RUNS_ROOT, load_rows
from mdlm.paired_stats import SEEDS, SEEDS_EXTENDED, _binom_two_sided_p, _pairs_for

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "task_stats_results.json"

PREFIX = ("starts_with_101", "starts_with_1010", "pos2_is_one")
DRAWS = 10_000
BAND = 0.02


def _rows(extended: bool) -> list[dict]:
    if extended:
        pool = [r for r in load_rows(DEFAULT_RUNS_ROOT) if r["seed"] in (1337, 1338, 1339)]
        pool += load_rows(DEFAULT_RUNS_ROOT.parent / "runs_ext")
        seeds = SEEDS_EXTENDED
    else:
        pool = load_rows(DEFAULT_RUNS_ROOT)
        seeds = SEEDS
    return [r for r in pool
            if r["label_pos"] == "append" and r["mask"] == "label_only"
            and r["k"] == 0 and r["udepth"] == 0 and r["seed"] in seeds
            and r["size"] != "large"]


def _by_task_seed(pairs) -> dict[str, dict[int, list[float]]]:
    """task -> seed -> differences over that seed's (PE, size) cells."""
    out: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (task, _size, _pe, seed), d in pairs:
        out[task][seed].append(d)
    return out


def _task_mean(seeds: dict[int, list[float]], pick=None) -> float:
    keys = list(seeds) if pick is None else pick
    return float(np.mean([d for s in keys for d in seeds[s]]))


def _clustered(data, tasks, rng) -> dict:
    point = float(np.mean([_task_mean(data[t]) for t in tasks]))
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        chosen = rng.choice(tasks, size=len(tasks), replace=True)
        means = []
        for t in chosen:
            keys = list(data[t])
            means.append(_task_mean(data[t], rng.choice(keys, size=len(keys), replace=True)))
        draws[i] = np.mean(means)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    below = sum(_task_mean(data[t]) < -BAND for t in tasks)
    above = sum(_task_mean(data[t]) > BAND for t in tasks)
    return {
        "n_tasks": len(tasks),
        "mean": round(point, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "share_draws_ge_0": round(float(np.mean(draws >= 0)), 4),
        "tasks_below": below,
        "tasks_above": above,
        "task_sign_p": round(_binom_two_sided_p(above, below + above), 6),
    }


def analyze(extended: bool) -> dict:
    pairs = _pairs_for(_rows(extended), {"rope", "learned"})
    data = _by_task_seed(pairs)
    rng = np.random.default_rng(0)
    per_task = {}
    for t in sorted(data):
        keys = list(data[t])
        boot = [_task_mean(data[t], rng.choice(keys, size=len(keys), replace=True)) for _ in range(DRAWS)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        per_task[t] = {
            "n_pairs": sum(len(v) for v in data[t].values()),
            "n_seeds": len(keys),
            "mean": round(_task_mean(data[t]), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
    tasks = sorted(data)
    return {
        "n_pairs": len(pairs),
        "per_task": per_task,
        "all": _clustered(data, tasks, rng),
        "prefix": _clustered(data, [t for t in tasks if t in PREFIX], rng),
        "non_prefix": _clustered(data, [t for t in tasks if t not in PREFIX], rng),
    }


def cell_spread() -> dict:
    """SD over the runs pooled into each Table 1 cell (sizes x seeds, main set)."""
    cells = defaultdict(list)
    for r in load_rows(DEFAULT_RUNS_ROOT):
        if (r["mask"] == "label_only" and r["k"] == 0 and r["udepth"] == 0
                and r["seed"] in SEEDS and r["size"] != "large" and r["pe"] in ("rope", "learned")):
            cells[f"{r['task']}/{r['pe']}/{r['arch']}_{r['label_pos']}"].append(r["long"])
    return {k: {"n": len(v), "mean": round(statistics.mean(v), 4), "sd": round(statistics.pstdev(v), 4)}
            for k, v in sorted(cells.items())}


def main():
    res = {"main": analyze(False), "ten_seed": analyze(True), "cell_spread": cell_spread()}
    OUT.write_text(json.dumps(res, indent=2))
    for name in ("main", "ten_seed"):
        r = res[name]
        print(f"{name}: n={r['n_pairs']}")
        for part in ("all", "prefix", "non_prefix"):
            print(f"  {part:10} {json.dumps(r[part])}")
        for t, v in r["per_task"].items():
            print(f"    {t:24} {v['mean']:+.3f}  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  pairs={v['n_pairs']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
