"""Where does the readout get a committed prefix decision from?

Two measurements on trained prefix / fixed-position checkpoints, append readout:

* Decision probe. At every symbol position where the DFA has already entered
  an accept or reject sink, fit a linear (OLS) probe for the decision on
  train-length hidden states, one probe per layer, and score it on test-long
  positions binned by absolute position. A decision that is carried forward
  stays decodable at positions far past the decisive tokens.
* Attention knockouts. Mask chosen query/key pairs in every layer and re-score
  test-long recognition accuracy:
    - ``readout_to_decision``: the label slot cannot attend to the decisive
      tokens, so the decision can reach it only through other positions;
    - ``only_readout_sees_decision``: no other symbol position may attend to
      them, so the label slot's own attention is the only path left (in the
      bidirectional model this includes the positions before them);
    - ``nobody_sees_decision``: both of the above (should fall to chance);
    - ``readout_to_random``: the label slot loses as many random non-decisive
      positions as there are decisive tokens (a size-matched control);
    - ``readout_to_train_range``: the label slot cannot attend to any position
      inside the training length range (0-32), decisive or not.

Also recorded: the share of the label slot's attention, averaged over heads,
that lands on the decisive tokens in each layer (no knockout).

The probe is also refit on test-long positions themselves (two-fold, per bin).
A train-fit probe can fail past the training range because the representation
shifts there; the refit separates a decision that is absent from one that is
present but encoded differently.

    uv run python -m mdlm.latch_probe
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

import mdlm.model as model_mod
from mdlm.data import LABEL_TOKENS, TOKEN_MASK, collate, load_splits
from mdlm.diffusion import recognition_logits
from mdlm.extra_tasks import EXTRA_DFAS
from mdlm.probe import _ols_acc, _ols_fit, load_model

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "analysis" / "latch_probe_results.json"

# Absolute positions of the tokens that decide each task.
DECISIVE = {"pos2_is_one": (2,), "starts_with_101": (0, 1, 2)}
STEMS = [f"{arch}_small_{pe}_append_label_only" for arch in ("ar", "mdlm") for pe in ("learned", "rope")]
SEEDS = (1337, 1338, 1339, 1340, 1341)
POS_BINS = ((3, 32), (33, 64), (65, 128))
KNOCKOUTS = ("none", "readout_to_decision", "only_readout_sees_decision", "nobody_sees_decision",
             "readout_to_random", "readout_to_train_range")
TRAIN_MAX_POS = 32


@contextlib.contextmanager
def _attention_edit(extra_mask: torch.Tensor | None, record: list | None = None):
    """Swap the attention kernel used by mdlm.model for one that also applies
    ``extra_mask`` (B, T, T; True = may attend). If ``record`` is a list, each
    layer's softmax weights (B, H, T, T) are appended to it. Restores the
    kernel on exit."""
    original = model_mod.scaled_dot_product_attention

    def masked(Q, K, V, mask=None, **kw):
        if extra_mask is not None:
            m = extra_mask[:, None, :, :]
            mask = m if mask is None else (mask & m)
        if record is not None:
            scores = Q @ K.transpose(-1, -2) / Q.shape[-1] ** 0.5
            if mask is not None:
                scores = scores.masked_fill(~mask, -1e4)
            record.append(scores.softmax(-1))
        return original(Q, K, V, mask=mask, **kw)

    model_mod.scaled_dot_product_attention = masked
    try:
        yield
    finally:
        model_mod.scaled_dot_product_attention = original


def _knockout_mask(kind: str, batch: dict, decisive: tuple[int, ...], rng: np.random.Generator):
    if kind == "none":
        return None
    B, T = batch["clean_ids"].shape
    keep = torch.ones(B, T, T, dtype=torch.bool, device=batch["clean_ids"].device)
    rows = torch.arange(B, device=keep.device)
    label = batch["label_pos"]
    dec = torch.tensor(decisive, device=keep.device)
    if kind in ("readout_to_decision", "nobody_sees_decision"):
        keep[rows[:, None], label[:, None], dec[None, :]] = False
    if kind in ("only_readout_sees_decision", "nobody_sees_decision"):
        q = torch.arange(T, device=keep.device)
        others = ~torch.isin(q, dec)[None, :] & (q[None, :] != label[:, None])  # (B, T) queries
        for d in decisive:
            keep[:, :, d] &= ~others
    if kind == "readout_to_train_range":
        keep[rows, label, : TRAIN_MAX_POS + 1] = False
    if kind == "readout_to_random":
        lengths = batch["lengths"].tolist()
        for i, n in enumerate(lengths):
            pool = [p for p in range(n) if p not in decisive]
            pick = rng.choice(pool, size=min(len(pool), len(decisive)), replace=False)
            keep[i, label[i], torch.as_tensor(pick, device=keep.device)] = False
    return keep


@torch.no_grad()
def knockout_accuracy(model, samples, device, decisive, kind, seed, batch_size=256) -> float:
    rng = np.random.default_rng(seed)
    correct = total = 0
    for start in range(0, len(samples), batch_size):
        batch = collate(samples[start : start + batch_size], device)
        with _attention_edit(_knockout_mask(kind, batch, decisive, rng)):
            logits = recognition_logits(model, batch)
        pred = torch.tensor(LABEL_TOKENS, device=device)[logits.argmax(-1)]
        correct += int((pred == batch["label_id"]).sum())
        total += len(pred)
    return correct / max(total, 1)


@torch.no_grad()
def readout_attention_to_decision(model, samples, device, decisive, batch_size=256) -> list[float]:
    sums, n = None, 0
    for start in range(0, len(samples), batch_size):
        batch = collate(samples[start : start + batch_size], device)
        rec: list = []
        with _attention_edit(None, rec):
            recognition_logits(model, batch)
        rows = torch.arange(len(batch["label_pos"]), device=device)
        per_layer = [w.mean(1)[rows, batch["label_pos"]][:, list(decisive)].sum(-1).sum().item() for w in rec]
        sums = per_layer if sums is None else [a + b for a, b in zip(sums, per_layer)]
        n += len(rows)
    return [round(s / n, 4) for s in sums]


@torch.no_grad()
def _committed_states(model, samples, device, sinks, max_samples=1500, batch_size=128):
    """Per-layer hidden states at positions already inside a sink, with the
    decision (1 = accept sink) and the absolute position of each row."""
    accept_sink, reject_sink = sinks
    Hs, ys, ps = None, [], []
    for start in range(0, min(len(samples), max_samples), batch_size):
        batch = collate(samples[start : start + batch_size], device)
        ids = batch["clean_ids"]
        noised = torch.where(batch["label_mask"], torch.full_like(ids, TOKEN_MASK), ids)
        _, hidden = model(noised, attention_mask=batch["attention_mask"], return_hidden=True)
        st = batch["states"]
        sel = (st == accept_sink) | (st == reject_sink)
        flat = sel.reshape(-1).cpu().numpy()
        if Hs is None:
            Hs = [[] for _ in hidden]
        for li, h in enumerate(hidden):
            Hs[li].append(h.reshape(-1, h.shape[-1]).float().cpu().numpy()[flat])
        ys.append((st == accept_sink).reshape(-1).cpu().numpy()[flat].astype(int))
        pos = torch.arange(ids.shape[1], device=device).expand_as(ids)
        ps.append(pos.reshape(-1).cpu().numpy()[flat])
    return [np.concatenate(h) for h in Hs], np.concatenate(ys), np.concatenate(ps)


def _refit_acc(H: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    idx = np.random.default_rng(seed).permutation(len(y))
    half = len(idx) // 2
    accs = []
    for fit, ev in ((idx[:half], idx[half:]), (idx[half:], idx[:half])):
        W = _ols_fit(H[fit], y[fit], 2)
        accs.append(_ols_acc(W, H[ev], y[ev]))
    return float(np.mean(accs))


def decision_probe(model, splits, device, task) -> dict:
    dfa = EXTRA_DFAS[task]
    sinks = (next(iter(dfa.accept_sink_states)), next(iter(dfa.reject_states)))
    tr_H, tr_y, _ = _committed_states(model, splits["train"], device, sinks)
    te_H, te_y, te_p = _committed_states(model, splits["test_long"], device, sinks)
    out = {}
    for li in range(len(tr_H)):
        W = _ols_fit(tr_H[li], tr_y, 2)
        row = {"train": round(_ols_acc(W, tr_H[li], tr_y), 4)}
        for lo, hi in POS_BINS:
            m = (te_p >= lo) & (te_p <= hi)
            if m.any():
                row[f"{lo}-{hi}"] = round(_ols_acc(W, te_H[li][m], te_y[m]), 4)
                row[f"{lo}-{hi}_refit"] = round(_refit_acc(te_H[li][m], te_y[m]), 4)
        out[f"layer{li + 1}"] = row
    return out


def run_one(run_dir: Path, device) -> dict:
    model, cfg = load_model(run_dir, device)
    task = cfg["task"]
    splits = load_splits(task, cfg["label_position"], seed=cfg.get("seed", 1337))
    decisive = DECISIVE[task]
    ko = {k: round(knockout_accuracy(model, splits["test_long"], device, decisive, k, cfg["seed"]), 4)
          for k in KNOCKOUTS}
    ko_val = {k: round(knockout_accuracy(model, splits["valid"], device, decisive, k, cfg["seed"]), 4)
              for k in KNOCKOUTS}
    attn = {split: readout_attention_to_decision(model, splits[split], device, decisive)
            for split in ("valid", "test_long")}
    return {"task": task, "arch": cfg["arch"], "pe": cfg["pos_encoding"], "seed": cfg["seed"],
            "knockout_test_long": ko, "knockout_valid": ko_val, "readout_attention": attn,
            "probe": decision_probe(model, splits, device, task)}


def _mean_nested(dicts: list[dict]) -> dict:
    out = {}
    for k, v in dicts[0].items():
        if isinstance(v, dict):
            out[k] = _mean_nested([d[k] for d in dicts])
        else:
            out[k] = round(statistics.mean(d[k] for d in dicts), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tasks", nargs="*", default=list(DECISIVE))
    args = ap.parse_args()
    device = torch.device(args.device)
    per_run, summary = [], {}
    for task in args.tasks:
        for stem in STEMS:
            rows = []
            for s in SEEDS:
                rd = RUNS / task / f"{stem}_s{s}"
                if (rd / "checkpoint.pt").exists():
                    rows.append(run_one(rd, device))
            if not rows:
                continue
            per_run.extend(rows)
            summary[f"{task}/{stem}"] = {"n_seeds": len(rows), **_mean_nested(
                [{k: r[k] for k in ("knockout_test_long", "knockout_valid", "probe")} for r in rows])}
            summary[f"{task}/{stem}"]["readout_attention"] = {
                split: [round(statistics.mean(r["readout_attention"][split][li] for r in rows), 3)
                        for li in range(len(rows[0]["readout_attention"][split]))]
                for split in ("valid", "test_long")}
            print(f"{task}/{stem}: {json.dumps(summary[f'{task}/{stem}'])}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "runs": per_run}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
