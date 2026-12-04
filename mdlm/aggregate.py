"""Aggregate runs/*/metrics.json into a flat table for inspection.

Usage:
    uv run python -m mdlm.aggregate            # all runs
    uv run python -m mdlm.aggregate --task ends_with_101
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs"


def load_rows(runs_root: Path, task: str | None = None) -> list[dict]:
    rows = []
    for metrics in sorted(runs_root.glob("*/*/metrics.json")):
        data = json.loads(metrics.read_text())
        cfg = data["config"]
        if task and cfg["task"] != task:
            continue
        final = data["final"]
        rows.append(
            {
                "task": cfg["task"],
                "arch": cfg.get("arch", "mdlm"),
                "size": cfg["model_size"],
                "pe": cfg["pos_encoding"],
                "label_pos": cfg["label_position"],
                "mask": cfg["mask_mode"],
                "k": cfg.get("num_loops", 0),
                "dense": cfg.get("dense_supervision", False),
                "width": cfg.get("block_width", 0),
                "udepth": cfg.get("untied_depth", 0),
                "seed": cfg["seed"],
                "val": final["val"],
                "short": final["test_short"],
                "long": final["test_long"],
                "iters": data["iters_run"],
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict[tuple, dict]:
    """Mean/std over seeds, keyed by (task, arch, size, pe, label_pos, mask)."""
    import statistics

    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["task"], r["arch"], r["size"], r["pe"], r["label_pos"], r["mask"], r["k"], r["dense"],
               r["width"], r["udepth"])
        groups.setdefault(key, []).append(r)
    out = {}
    for key, rs in groups.items():
        def ms(field):
            vals = [x[field] for x in rs]
            return (statistics.mean(vals), statistics.pstdev(vals) if len(vals) > 1 else 0.0)
        out[key] = {"n": len(rs), "val": ms("val"), "short": ms("short"), "long": ms("long")}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default=None)
    p.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    p.add_argument("--summary", action="store_true", help="mean +/- std over seeds")
    a = p.parse_args()
    rows = load_rows(Path(a.runs_root), a.task)
    if not rows:
        print("no runs found")
        return
    if a.summary:
        hdr = f"{'task':16} {'arch':5} {'size':7} {'pe':8} {'labelpos':9} {'k':>2} {'w':>4} {'uD':>3} {'dns':>3} {'n':>2} {'val':>13} {'short':>13} {'long':>13}"
        print(hdr)
        print("-" * len(hdr))
        for key, s in sorted(summarize(rows).items()):
            task, arch, size, pe, lp, mask, k, dense, width, udepth = key
            def fmt(m):
                return f"{m[0]:.3f}±{m[1]:.3f}"
            print(f"{task:16} {arch:5} {size:7} {pe:8} {lp:9} {k:>2} {width:>4} {udepth:>3} {str(dense)[0]:>3} {s['n']:>2} "
                  f"{fmt(s['val']):>13} {fmt(s['short']):>13} {fmt(s['long']):>13}")
        return
    hdr = f"{'task':16} {'arch':5} {'size':7} {'pe':8} {'labelpos':9} {'mask':11} {'seed':5} {'val':>6} {'short':>6} {'long':>6} {'iters':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['task']:16} {r['arch']:5} {r['size']:7} {r['pe']:8} {r['label_pos']:9} {r['mask']:11} "
            f"{r['seed']:5} {r['val']:6.3f} {r['short']:6.3f} {r['long']:6.3f} {r['iters']:6}"
        )


if __name__ == "__main__":
    main()
