"""Parallel cell runner. Cells are independent, so a grid is embarrassingly
parallel. On the M4 Pro, many *small* models finish faster spread across CPU
cores (each worker pinned to a couple of threads) than serialized on the single
MPS device; for `medium`/`deeper` or the 5090, prefer device=mps/cuda with a
small worker count.

Usage:
    # CPU fan-out (good for small models on the Mac):
    uv run python scripts/run_parallel.py --device cpu --workers 6 --preset gate
    # single-GPU, modest concurrency:
    uv run python scripts/run_parallel.py --device mps --workers 1 --preset gate
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from scripts.run_cells import PRESETS, _norm, parse_cells


def _run_one(args):
    (task, arch, pe, lp, mask, seed, k, dense, width, udepth,
     device, max_iters, threads, size, patience, runs_root) = args
    import torch

    torch.set_num_threads(threads)
    from mdlm.train import TrainConfig, run_dir, train

    cfg = TrainConfig(
        task=task, model_size=size, arch=arch, pos_encoding=pe, label_position=lp, mask_mode=mask,
        num_loops=k, dense_supervision=dense, block_width=width, untied_depth=udepth,
        seed=seed, max_iters=max_iters, device=device, early_stop_patience=patience,
    )
    tag = f"{task}/{arch}/{pe}/{lp}/{mask}/k{k}/w{width}/uD{udepth}/d{int(dense)}/s{seed}"
    done = run_dir(Path(runs_root), cfg) / "metrics.json"
    if done.exists():
        f = json.loads(done.read_text())["final"]
        return (tag, f["val"], f["test_short"], f["test_long"], -1, None)
    try:
        res = train(cfg, runs_root=Path(runs_root), verbose=False)
        f = res["final"]
        return (tag, f["val"], f["test_short"], f["test_long"], res["iters_run"], None)
    except Exception as e:  # noqa: BLE001
        import traceback

        return (tag, None, None, None, None, traceback.format_exc() or str(e))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default=None)
    p.add_argument("--preset", default=None, choices=list(PRESETS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--max-iters", type=int, default=2000)
    p.add_argument("--model-size", default="small", choices=["tiny", "small", "medium", "deeper", "large"])
    p.add_argument("--seeds", type=int, nargs="*", default=None,
                   help="replace the seed of every preset cell with each of these")
    p.add_argument("--early-stop-patience", type=int, default=None,
                   help="override TrainConfig.early_stop_patience; 0 disables early stopping")
    p.add_argument("--runs-root", default=None, help="defaults to the repo's runs/")
    a = p.parse_args()
    from mdlm.train import DEFAULT_RUNS_ROOT, TrainConfig

    cells = PRESETS[a.preset] if a.preset else parse_cells(a.cells or "")
    if a.seeds:
        base = {(*_norm(c)[:5], *_norm(c)[6:]) for c in cells}
        cells = [(*b[:5], s, *b[5:]) for b in sorted(base) for s in a.seeds]
    if not cells:
        raise SystemExit("no cells specified")

    runs_root = a.runs_root or str(DEFAULT_RUNS_ROOT)
    patience = a.early_stop_patience
    if patience is None:
        patience = TrainConfig.early_stop_patience
    elif patience == 0:
        patience = 10**9
    jobs = [(*_norm(c), a.device, a.max_iters, a.threads_per_worker, a.model_size, patience, runs_root)
            for c in cells]
    print(f"running {len(jobs)} cells on {a.device} with {a.workers} workers", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_run_one, j): j for j in jobs}
        for fut in as_completed(futs):
            tag, val, short, long, it, err = fut.result()
            if it == -1:
                print(f"skip {tag} (metrics.json present)", flush=True)
                continue
            if err:
                print(f"FAIL {tag}\n{err}", flush=True)
            else:
                print(f"OK   {tag:55} val {val:.3f} short {short:.3f} long {long:.3f} it{it}", flush=True)
            results.append((tag, val, short, long, it, err))

    ok = sum(1 for r in results if r[5] is None)
    print(f"\n==== {ok}/{len(results)} cells succeeded ====")


if __name__ == "__main__":
    main()
