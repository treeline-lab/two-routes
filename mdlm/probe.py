"""Linear (OLS) probes for the exact DFA state, reusing the base suite's protocol.

The probe target is the *provably correct* DFA state at each position (computed
from the input, not estimated), so probe failure means the state is not linearly
decodable from that representation — exactly the claim we want. We fit a linear
map by ordinary least squares on training-length hidden states (closed form) and
report argmax classification accuracy.

Two probes:
* ``geometry_probe`` — DFA-state decodability per position at train vs test length.
  For a generalizing config the state stays decodable at the readout's
  relative/absolute neighborhood OOD; for a collapsing config it does not.
* ``counting_iteration_probe`` — for the weight-tied looped denoiser, decode the
  running count after each denoising iteration. Tests whether the counter *forms
  across iterations* (decodability sharpens with the loop index) — the mechanistic
  signature of iteration-as-recurrence — and whether it extends to OOD lengths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mdlm.data import STATE_PAD, TOKEN_MASK, VOCAB_SIZE, collate, load_splits, num_states
from mdlm.looped_model import build_looped_model
from mdlm.model import build_model
from mdlm.train import CONTEXT_LENGTH, _eval_split


def load_model(run_dir: Path, device: torch.device):
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("num_loops", 0) > 0:
        model = build_looped_model(
            cfg["model_size"], cfg["pos_encoding"], VOCAB_SIZE, CONTEXT_LENGTH, cfg["num_loops"], device
        )
    else:
        model = build_model(
            cfg["model_size"], cfg["pos_encoding"], VOCAB_SIZE, CONTEXT_LENGTH, device,
            causal=(cfg.get("arch") == "ar"),
        )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def _ols_fit(H: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    Hb = np.concatenate([H, np.ones((len(H), 1), dtype=H.dtype)], axis=1)
    Y = np.eye(K, dtype=H.dtype)[y]
    W, *_ = np.linalg.lstsq(Hb, Y, rcond=None)
    return W


def _ols_acc(W: np.ndarray, H: np.ndarray, y: np.ndarray) -> float:
    Hb = np.concatenate([H, np.ones((len(H), 1), dtype=H.dtype)], axis=1)
    pred = (Hb @ W).argmax(axis=1)
    return float((pred == y).mean())


@torch.no_grad()
def _collect(model, samples, device, *, depth: str, max_samples=1500, batch_size=128):
    """Run the recognition forward (label masked) and gather, per depth index,
    the hidden state and the exact DFA state at every symbol position.

    Returns (Hs, ys, dist_to_label): Hs is a list over depth of (N, d) arrays;
    ys is (N,) DFA states; dist_to_label is (N,) |position - label position|."""
    Hs: list[list[np.ndarray]] = None  # type: ignore
    ys: list[np.ndarray] = []
    dists: list[np.ndarray] = []
    n = 0
    for start in range(0, len(samples), batch_size):
        if n >= max_samples:
            break
        chunk = samples[start : start + batch_size]
        batch = collate(chunk, device)
        noised = torch.where(batch["label_mask"], torch.full_like(batch["clean_ids"], TOKEN_MASK), batch["clean_ids"])
        _, hidden = model(noised, attention_mask=batch["attention_mask"], return_hidden=True)
        if depth == "loops" and not isinstance(hidden, list):
            raise ValueError("model did not return per-loop hidden states")
        valid = batch["states"] != STATE_PAD  # (B,T) symbol positions
        states = batch["states"]
        dist = (torch.arange(states.shape[1], device=device).unsqueeze(0) - batch["label_pos"].unsqueeze(1)).abs()
        if Hs is None:
            Hs = [[] for _ in hidden]
        vflat = valid.reshape(-1).cpu().numpy().astype(bool)
        for d, h in enumerate(hidden):
            Hd = h.reshape(-1, h.shape[-1]).float().cpu().numpy()[vflat]
            Hs[d].append(Hd)
        ys.append(states.reshape(-1).cpu().numpy()[vflat])
        dists.append(dist.reshape(-1).cpu().numpy()[vflat])
        n += len(chunk)
    Hs = [np.concatenate(h, axis=0) for h in Hs]
    return Hs, np.concatenate(ys), np.concatenate(dists)


def geometry_probe(run_dir: Path, device: torch.device, seed: int = 1337) -> dict:
    """DFA-state decodability (last layer) at train vs test length."""
    model, cfg = load_model(run_dir, device)
    splits = load_splits(cfg["task"], cfg["label_position"], seed=cfg.get("seed", seed))
    K = num_states(cfg["task"])
    tr_H, tr_y, _ = _collect(model, splits["train"], device, depth="layers")
    W = _ols_fit(tr_H[-1], tr_y, K)  # last layer
    out = {"task": cfg["task"], "pe": cfg["pos_encoding"], "arch": cfg.get("arch"),
           "label_pos": cfg["label_position"], "K": K, "train_acc": _ols_acc(W, tr_H[-1], tr_y)}
    for split in ("test_short", "test_long"):
        if splits[split]:
            H, y, _ = _collect(model, splits[split], device, depth="layers")
            out[split + "_acc"] = _ols_acc(W, H[-1], y)
    # Behavior of this same checkpoint, so a probe value is never paired with
    # accuracy from a different training run.
    out["behavior_test_long"] = _eval_split(model, splits["test_long"], device, batch_size=256)
    return out


def counting_iteration_probe(run_dir: Path, device: torch.device) -> dict:
    """Running-count decodability after each denoising iteration, train vs test."""
    model, cfg = load_model(run_dir, device)
    assert cfg.get("num_loops", 0) > 0, "counting_iteration_probe needs a looped model"
    splits = load_splits(cfg["task"], cfg["label_position"], seed=cfg.get("seed", 1337))
    K = num_states(cfg["task"])
    tr_Hs, tr_y, _ = _collect(model, splits["train"], device, depth="loops")
    # fit one probe per iteration on train-length, eval on train + test-long
    ev = {}
    for split in ("train", "test_long"):
        if not splits[split]:
            continue
        Hs, y, _ = _collect(model, splits[split], device, depth="loops") if split != "train" else (tr_Hs, tr_y, None)
        accs = []
        for d in range(len(tr_Hs)):
            W = _ols_fit(tr_Hs[d], tr_y, K)
            accs.append(round(_ols_acc(W, Hs[d], y), 3))
        ev[split] = accs
    return {"task": cfg["task"], "pe": cfg["pos_encoding"], "k": cfg["num_loops"], "K": K, "acc_by_iter": ev}


def _cli():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["geometry", "counting"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    dev = torch.device(a.device) if a.device else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    rd = Path(a.run_dir)
    if a.mode == "geometry":
        print(geometry_probe(rd, dev))
    else:
        print(counting_iteration_probe(rd, dev))


if __name__ == "__main__":
    _cli()
