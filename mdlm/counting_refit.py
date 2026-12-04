"""Is the running count linearly present at test-long length?

The counting probe in ``probe.counting_iteration_probe`` is fit on train-length
hidden states and scored at test-long length. A failure there could mean the
count is absent, or that it is present in a code that shifts with length. Here
the probe is refit on test-long states themselves: sequences are split in two
halves, the probe is fit on one and scored on the other, then the halves swap.
Splitting by sequence keeps positions of one input out of both halves.

Runs on the k=16 looped denoisers behind the counting probe figure.

    uv run python -m mdlm.counting_refit
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from mdlm.data import STATE_PAD, TOKEN_MASK, collate, load_splits, num_states
from mdlm.probe import _ols_acc, _ols_fit, load_model
from mdlm.train import _eval_split

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "analysis" / "counting_refit_results.json"

TASKS = ("parity", "mod_3_count_a")
SEEDS = (1337, 1338, 1339)
POS_BINS = ((0, 32), (33, 64), (65, 128))
MAX_SAMPLES = 1000


@torch.no_grad()
def _states_by_iteration(model, samples, device, batch_size=128):
    """Hidden state after each loop at every symbol position, with the exact
    DFA state, the absolute position, and the index of the source sequence."""
    Hs, ys, pos, seq = None, [], [], []
    samples = samples[:MAX_SAMPLES]
    for start in range(0, len(samples), batch_size):
        batch = collate(samples[start : start + batch_size], device)
        ids = batch["clean_ids"]
        noised = torch.where(batch["label_mask"], torch.full_like(ids, TOKEN_MASK), ids)
        _, hidden = model(noised, attention_mask=batch["attention_mask"], return_hidden=True)
        keep = (batch["states"] != STATE_PAD).reshape(-1).cpu().numpy()
        if Hs is None:
            Hs = [[] for _ in hidden]
        for i, h in enumerate(hidden):
            Hs[i].append(h.reshape(-1, h.shape[-1]).float().cpu().numpy()[keep])
        B, T = ids.shape
        ys.append(batch["states"].reshape(-1).cpu().numpy()[keep])
        pos.append(np.tile(np.arange(T), B)[keep])
        seq.append(np.repeat(np.arange(start, start + B), T)[keep])
    return [np.concatenate(h) for h in Hs], np.concatenate(ys), np.concatenate(pos), np.concatenate(seq)


def _heldout(H, y, seq, K, scored, rng):
    """Two-fold accuracy with folds split by sequence; ``scored`` picks the rows
    that count toward the score (fitting uses every row of the other fold)."""
    ids = np.unique(seq)
    rng.shuffle(ids)
    half = set(ids[: len(ids) // 2].tolist())
    a = np.fromiter((s in half for s in seq), bool, len(seq))
    accs = []
    for fit, ev in ((a, ~a), (~a, a)):
        ev = ev & scored
        if ev.any():
            accs.append(_ols_acc(_ols_fit(H[fit], y[fit], K), H[ev], y[ev]))
    return float(np.mean(accs))


def run_one(run_dir: Path, device) -> dict:
    model, cfg = load_model(run_dir, device)
    K = num_states(cfg["task"])
    splits = load_splits(cfg["task"], cfg["label_position"], seed=cfg["seed"])
    tr = _states_by_iteration(model, splits["train"], device)
    te = _states_by_iteration(model, splits["test_long"], device)
    rng = np.random.default_rng(cfg["seed"])
    iters = []
    for i in range(len(tr[0])):
        H_tr, y_tr, _, s_tr = tr[0][i], tr[1], tr[2], tr[3]
        H_te, y_te, p_te, s_te = te[0][i], te[1], te[2], te[3]
        W = _ols_fit(H_tr, y_tr, K)
        row = {
            "train_heldout": round(_heldout(H_tr, y_tr, s_tr, K, np.ones(len(y_tr), bool), rng), 4),
            "test_long_transfer": round(_ols_acc(W, H_te, y_te), 4),
            "test_long_refit": round(_heldout(H_te, y_te, s_te, K, np.ones(len(y_te), bool), rng), 4),
        }
        for lo, hi in POS_BINS:
            m = (p_te >= lo) & (p_te <= hi)
            row[f"transfer_{lo}-{hi}"] = round(_ols_acc(W, H_te[m], y_te[m]), 4)
            row[f"refit_{lo}-{hi}"] = round(_heldout(H_te, y_te, s_te, K, m, rng), 4)
        iters.append(row)
    behavior = {s: round(_eval_split(model, splits[s], device, batch_size=256), 4) for s in ("valid", "test_long")}
    return {"task": cfg["task"], "seed": cfg["seed"], "K": K, "behavior": behavior, "by_iteration": iters}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    runs, summary = [], {}
    for task in TASKS:
        rows = [run_one(RUNS / task / f"mdlm_small_rope_append_label_only_k16_dense_s{s}", device) for s in SEEDS]
        runs.extend(rows)
        n_iter = len(rows[0]["by_iteration"])
        summary[task] = {
            "behavior": {s: round(statistics.mean(r["behavior"][s] for r in rows), 3) for s in ("valid", "test_long")},
            "by_iteration": [
                {k: round(statistics.mean(r["by_iteration"][i][k] for r in rows), 3) for k in rows[0]["by_iteration"][i]}
                for i in range(n_iter)
            ],
        }
        print(task, json.dumps(summary[task]["behavior"]), json.dumps(summary[task]["by_iteration"][-1]), flush=True)
    OUT.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
