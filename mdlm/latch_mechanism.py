"""Why the AR readout still finds the decisive tokens at test-long length.

Patches act on the readout's attention only, in every layer; every other
position sees the unmodified sequence.

* ``own``: the readout's keys and values at the decisive positions come from a
  donor run on the same sample cut to its first 32 symbols. In a causal model
  this is a no-op, since those states depend only on earlier tokens. In the
  bidirectional model it removes any length-dependent drift in them.
* ``flip``: the same, but the donor's decisive symbols give the opposite label.
  The follow rate is the share of predictions that match the donor's label.
* ``remap`` (RoPE only): the readout is given position id 32, so its offset to
  the decisive tokens is back inside the training range.
* ``own_remap``: both.

    uv run python -m mdlm.latch_mechanism
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path

import torch

import mdlm.model as model_mod
from mdlm.data import (
    FSM_VOCAB,
    LABEL_TOKENS,
    STATE_PAD,
    TOKEN_MASK,
    RecognitionSample,
    collate,
    load_splits,
)
from mdlm.probe import load_model

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "analysis" / "latch_mechanism_results.json"

DECISIVE = {"pos2_is_one": (2,), "starts_with_101": (0, 1, 2)}
SEEDS = (1337, 1338, 1339, 1340, 1341)
DONOR_LEN = 32
ACCEPT, REJECT = LABEL_TOKENS
ZERO, ONE = FSM_VOCAB["0"], FSM_VOCAB["1"]


def _donor(sample: RecognitionSample, task: str, flip: bool) -> RecognitionSample:
    syms = list(sample.seq[:DONOR_LEN])
    label = sample.label_id
    if flip:
        if task == "pos2_is_one":
            syms[2] = ONE if syms[2] == ZERO else ZERO
        else:
            syms[:3] = [ONE, ZERO, ZERO] if label == ACCEPT else [ONE, ZERO, ONE]
        label = REJECT if label == ACCEPT else ACCEPT
    return RecognitionSample(seq=syms + [label], states=[STATE_PAD] * (len(syms) + 1),
                             label_pos=len(syms), label_id=label, length=len(syms))


@contextlib.contextmanager
def _kernel(record: list | None = None, donor_kv: list | None = None, label_pos=None, decisive=()):
    """Record per-layer (K, V), or splice donor K/V at the decisive positions
    into the readout's attention. Layers are matched by call order."""
    original = model_mod.scaled_dot_product_attention
    layer = [0]
    dec = list(decisive)

    def kernel(Q, K, V, mask=None, **kw):
        out = original(Q, K, V, mask=mask, **kw)
        if record is not None:
            record.append((K.detach(), V.detach()))
        if donor_kv is not None:
            Kd, Vd = donor_kv[layer[0]]
            K2, V2 = K.clone(), V.clone()
            K2[:, :, dec] = Kd[:, :, dec]
            V2[:, :, dec] = Vd[:, :, dec]
            patched = original(Q, K2, V2, mask=mask, **kw)
            rows = torch.arange(Q.shape[0], device=Q.device)
            out = out.clone()
            out[rows, :, label_pos] = patched[rows, :, label_pos]
        layer[0] += 1
        return out

    model_mod.scaled_dot_product_attention = kernel
    try:
        yield
    finally:
        model_mod.scaled_dot_product_attention = original


def _label_preds(model, batch, positions=None):
    ids = batch["clean_ids"]
    noised = torch.where(batch["label_mask"], torch.full_like(ids, TOKEN_MASK), ids)
    logits = model(noised, token_positions=positions, attention_mask=batch["attention_mask"])
    rows = torch.arange(ids.shape[0], device=ids.device)
    label_logits = logits[rows, batch["label_pos"]][:, list(LABEL_TOKENS)]
    return torch.tensor(LABEL_TOKENS, device=ids.device)[label_logits.argmax(-1)]


@torch.no_grad()
def run_one(run_dir: Path, device, batch_size=256) -> dict:
    model, cfg = load_model(run_dir, device)
    task = cfg["task"]
    decisive = DECISIVE[task]
    rope = cfg["pos_encoding"] == "rope"
    samples = load_splits(task, "append", seed=cfg["seed"])["test_long"]
    conds = ["base", "own", "flip"] + (["remap", "own_remap"] if rope else [])
    hits = {c: 0 for c in conds}
    follow = 0
    n = 0
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        batch = collate(chunk, device)
        truth = batch["label_id"]
        T = batch["clean_ids"].shape[1]
        remap_pos = None
        if rope:
            remap_pos = torch.arange(T, device=device).repeat(len(chunk), 1)
            remap_pos[torch.arange(len(chunk), device=device), batch["label_pos"]] = DONOR_LEN
            remap_pos = remap_pos[:, None, :]  # broadcasts over heads inside RoPE

        donor_kv = {}
        for kind, flip in (("own", False), ("flip", True)):
            rec: list = []
            with _kernel(record=rec):
                _label_preds(model, collate([_donor(s, task, flip) for s in chunk], device))
            donor_kv[kind] = rec

        preds = {"base": _label_preds(model, batch)}
        for kind in ("own", "flip"):
            with _kernel(donor_kv=donor_kv[kind], label_pos=batch["label_pos"], decisive=decisive):
                preds[kind] = _label_preds(model, batch)
        if rope:
            preds["remap"] = _label_preds(model, batch, remap_pos)
            with _kernel(donor_kv=donor_kv["own"], label_pos=batch["label_pos"], decisive=decisive):
                preds["own_remap"] = _label_preds(model, batch, remap_pos)

        for c in conds:
            hits[c] += int((preds[c] == truth).sum())
        follow += int((preds["flip"] != truth).sum())  # the donor label is the opposite of the truth
        n += len(chunk)
    acc = {c: round(hits[c] / n, 4) for c in conds}
    return {"task": task, "arch": cfg["arch"], "pe": cfg["pos_encoding"], "seed": cfg["seed"],
            "acc": acc, "flip_follow": round(follow / n, 4), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    runs, summary = [], {}
    for task in DECISIVE:
        for arch in ("ar", "mdlm"):
            for pe in ("rope", "learned"):
                rows = []
                for s in SEEDS:
                    rd = RUNS / task / f"{arch}_small_{pe}_append_label_only_s{s}"
                    if (rd / "checkpoint.pt").exists():
                        rows.append(run_one(rd, device))
                runs.extend(rows)
                key = f"{task}/{arch}_{pe}"
                summary[key] = {
                    "n_seeds": len(rows),
                    "acc": {c: round(statistics.mean(r["acc"][c] for r in rows), 3) for c in rows[0]["acc"]},
                    "flip_follow": round(statistics.mean(r["flip_follow"] for r in rows), 3),
                }
                print(key, json.dumps(summary[key]), flush=True)
    OUT.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
