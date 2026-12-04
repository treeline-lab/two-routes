"""Train one MDLM recognizer on one task / size / positional-encoding / label
position / seed cell, in the same evaluation pipeline as the base suite AR baseline.

Gate on in-distribution first: we trust no OOD number until validation
recognition accuracy is ~100% (for non-counting tasks). Optimizer and schedule
match the base suite (AdamW, cosine 3e-4 -> 3e-5, 2000 iters, 200 warmup, bs 64,
wd 0.01, grad clip 1.0).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from blocksmith_lm.adamw import AdamW
from blocksmith_lm.gradient_clipping import gradient_clipping
from blocksmith_lm.learning_rate_scheduler import get_lr_cosine_schedule

from mdlm.data import (
    STATE_PAD,
    TOKEN_ACCEPT,
    TOKEN_PAD,
    TOKEN_REJECT,
    VOCAB_SIZE,
    collate,
    dfa_accept_states,
    load_splits,
    num_states,
)
from mdlm.diffusion import MaskingConfig, make_training_batch, mdlm_loss, recognition_accuracy
from mdlm.looped_model import build_looped_model
from mdlm.model import build_model

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs"

# Test length bands (mirrors the base suite).
CONTEXT_LENGTH = 160  # >= 128 (max test length) + 1 label slot


@dataclass
class TrainConfig:
    task: str
    model_size: str = "small"
    pos_encoding: str = "rope"  # rope | learned | nope
    arch: str = "mdlm"  # mdlm = bidirectional ; ar = causal (matched baseline, same harness)
    label_position: str = "append"  # append=Condition B (AR analog); prepend=Condition A
    mask_mode: str = "mdlm"  # mdlm | label_only
    num_loops: int = 0  # 0 = stacked model; >0 = weight-tied looped denoiser (counting probe, k = num_loops)
    block_width: int = 0  # >0 = widen the looped block's d_model (param-matched control)
    untied_depth: int = 0  # >0 = stacked (untied) D-block denoiser, depth control (mutually exclusive with num_loops)
    dense_supervision: bool = False  # supervise running ACCEPT/REJECT at each symbol position
    seed: int = 1337
    max_iters: int = 2000
    warmup_iters: int = 200
    batch_size: int = 64
    lr_max: float = 3e-4
    lr_min: float = 3e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 50
    eval_batches: int = 16  # batches per split at eval time (None-> all)
    early_stop_patience: int = 6  # consecutive val=100% checks
    device: str | None = None


def _resolve_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _dense_loss(logits, batch, accept_states: torch.Tensor) -> torch.Tensor:
    """Auxiliary cross-entropy supervising the running ACCEPT/REJECT label at
    every symbol position (target = ACCEPT iff the exact DFA state after that
    prefix is accepting). Separates 'iteration rescues counting' from the base suite's
    sparse-supervision artifact."""
    states = batch["states"]
    dense_mask = states != STATE_PAD  # symbol positions only (label slot / pad are STATE_PAD)
    is_acc = torch.isin(states, accept_states)
    targets = torch.where(is_acc, torch.full_like(states, TOKEN_ACCEPT), torch.full_like(states, TOKEN_REJECT))
    vocab = logits.shape[-1]
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, vocab), targets.reshape(-1), reduction="none"
    ).reshape(states.shape)
    denom = dense_mask.sum().clamp_min(1)
    return (ce * dense_mask).sum() / denom


def _eval_split(model, samples, device, batch_size, max_batches=None) -> float:
    model.eval()
    correct = total = 0
    for b, start in enumerate(range(0, len(samples), batch_size)):
        if max_batches is not None and b >= max_batches:
            break
        chunk = samples[start : start + batch_size]
        if not chunk:
            break
        batch = collate(chunk, device, pad_to=None)
        c, n = recognition_accuracy(model, batch)
        correct += c
        total += n
    model.train()
    return correct / max(total, 1)


def run_dir(runs_root: Path, cfg: TrainConfig) -> Path:
    suffix = f"_k{cfg.num_loops}" if cfg.num_loops > 0 else ""
    suffix += f"_w{cfg.block_width}" if cfg.block_width > 0 else ""
    suffix += f"_uD{cfg.untied_depth}" if cfg.untied_depth > 0 else ""
    suffix += "_dense" if cfg.dense_supervision else ""
    return (
        runs_root
        / cfg.task
        / f"{cfg.arch}_{cfg.model_size}_{cfg.pos_encoding}_{cfg.label_position}_{cfg.mask_mode}{suffix}_s{cfg.seed}"
    )


def train(cfg: TrainConfig, runs_root: Path = DEFAULT_RUNS_ROOT, verbose: bool = True) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    gen = torch.Generator(device="cpu")  # noise generator (CPU for cross-device reproducibility)
    gen.manual_seed(cfg.seed + 1)
    device = _resolve_device(cfg.device)

    splits = load_splits(cfg.task, cfg.label_position, seed=cfg.seed)
    train_samples = splits["train"]
    mask_cfg = MaskingConfig(mode=cfg.mask_mode)

    if cfg.arch == "ar" and cfg.label_position != "append":
        raise ValueError("AR (causal) readout requires label_position='append' (readout at the end).")
    if cfg.arch == "ar" and cfg.mask_mode != "label_only":
        raise ValueError("AR baseline uses mask_mode='label_only' (predict the appended label from left context).")
    if cfg.num_loops > 0:
        if cfg.arch != "mdlm":
            raise ValueError("looped denoiser (num_loops>0) is only defined for arch='mdlm'.")
        model = build_looped_model(
            cfg.model_size, cfg.pos_encoding, VOCAB_SIZE, CONTEXT_LENGTH, cfg.num_loops, device,
            d_model_override=(cfg.block_width or None),
        )
    elif cfg.untied_depth > 0:
        if cfg.arch != "mdlm":
            raise ValueError("untied-depth denoiser is only defined for arch='mdlm'.")
        model = build_model(
            cfg.model_size, cfg.pos_encoding, VOCAB_SIZE, CONTEXT_LENGTH, device,
            causal=False, num_layers=cfg.untied_depth,
        )
    else:
        model = build_model(
            cfg.model_size, cfg.pos_encoding, VOCAB_SIZE, CONTEXT_LENGTH, device, causal=(cfg.arch == "ar")
        )
    model.train()
    accept_states_t = torch.tensor(sorted(dfa_accept_states(cfg.task)), device=device, dtype=torch.long)
    optim = AdamW(model.parameters(), lr=cfg.lr_max, weight_decay=cfg.weight_decay)

    rng = np.random.default_rng(cfg.seed)
    n_train = len(train_samples)
    history: list[dict] = []
    best_val = 0.0
    streak = 0
    t0 = time.time()

    for it in range(1, cfg.max_iters + 1):
        lr = get_lr_cosine_schedule(it, cfg.lr_max, cfg.lr_min, cfg.warmup_iters, cfg.max_iters)
        for g in optim.param_groups:
            g["lr"] = lr

        idx = rng.integers(0, n_train, size=cfg.batch_size)
        chunk = [train_samples[i] for i in idx]
        batch = collate(chunk, device, pad_to=None)
        noised = make_training_batch(batch, mask_cfg, generator=gen)

        # token positions: arange (handled inside model for learned/rope; nope ignores)
        logits = model(noised["noised_ids"], attention_mask=batch["attention_mask"])
        loss = mdlm_loss(logits, batch["clean_ids"], noised["masked"], noised["weight"])
        if cfg.dense_supervision:
            loss = loss + _dense_loss(logits, batch, accept_states_t)

        optim.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), cfg.grad_clip)
        optim.step()

        if it % cfg.eval_every == 0 or it == cfg.max_iters:
            val = _eval_split(model, splits["valid"], device, cfg.batch_size, cfg.eval_batches)
            ts = _eval_split(model, splits["test_short"], device, cfg.batch_size, cfg.eval_batches)
            tl = _eval_split(model, splits["test_long"], device, cfg.batch_size, cfg.eval_batches)
            history.append({"iter": it, "loss": float(loss.item()), "val": val, "test_short": ts, "test_long": tl})
            if verbose:
                print(
                    f"[{cfg.task} {cfg.arch}/{cfg.model_size}/{cfg.pos_encoding}/{cfg.label_position}/{cfg.mask_mode} "
                    f"s{cfg.seed}] it{it} loss {loss.item():.4f} val {val:.3f} short {ts:.3f} long {tl:.3f}",
                    flush=True,
                )
            best_val = max(best_val, val)
            streak = streak + 1 if val >= 0.999 else 0
            if streak >= cfg.early_stop_patience:
                if verbose:
                    print(f"  early stop at it{it} (val=100% x{streak})", flush=True)
                break

    # Final full-split evaluation (all batches).
    final = {
        "val": _eval_split(model, splits["valid"], device, cfg.batch_size),
        "test_short": _eval_split(model, splits["test_short"], device, cfg.batch_size),
        "test_long": _eval_split(model, splits["test_long"], device, cfg.batch_size),
    }
    out_dir = run_dir(runs_root, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "config": asdict(cfg),
        "num_states": num_states(cfg.task),
        "device": str(device),
        "iters_run": it,
        "wall_seconds": time.time() - t0,
        "best_val": best_val,
        "final": final,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, out_dir / "checkpoint.pt")
    if verbose:
        print(f"  -> {out_dir}/metrics.json  final {final}", flush=True)
    return result


def _cli():
    import argparse

    p = argparse.ArgumentParser(description="Train one MDLM recognizer cell.")
    p.add_argument("--task", required=True)
    p.add_argument("--model-size", default="small")
    p.add_argument("--pos-enc", default="rope", choices=["rope", "learned", "nope"])
    p.add_argument("--arch", default="mdlm", choices=["mdlm", "ar"])
    p.add_argument("--label-position", default="append", choices=["append", "prepend"])
    p.add_argument("--mask-mode", default="mdlm", choices=["mdlm", "label_only"])
    p.add_argument("--num-loops", type=int, default=0, help="0=stacked; >0=weight-tied looped denoiser (k)")
    p.add_argument("--dense-supervision", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--max-iters", type=int, default=2000)
    p.add_argument("--device", default=None)
    p.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    a = p.parse_args()
    cfg = TrainConfig(
        task=a.task,
        model_size=a.model_size,
        pos_encoding=a.pos_enc,
        arch=a.arch,
        label_position=a.label_position,
        mask_mode=a.mask_mode,
        num_loops=a.num_loops,
        dense_supervision=a.dense_supervision,
        seed=a.seed,
        max_iters=a.max_iters,
        device=a.device,
    )
    train(cfg, runs_root=Path(a.runs_root))


if __name__ == "__main__":
    _cli()
