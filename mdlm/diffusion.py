"""Masked-diffusion (MDLM) objective and recognition denoising.

Absorbing-state forward process (Austin et al. 2021; Sahoo et al. 2024): with a
linear schedule alpha(t) = 1 - t, each maskable token is independently replaced
by the absorbing ``<MASK>`` token with probability ``t``, for ``t ~ U(0,1)``.
The Rao-Blackwellized continuous-time NELBO reduces to a *weighted masked-LM
loss*: for the linear schedule the per-masked-token weight is ``1/t``
(``-alpha'(t)/(1-alpha(t))`` with ``alpha'(t) = -1``). We average the weighted
per-token cross-entropy over the batch.

Two masking scopes:
* ``mode="mdlm"``       — genuine diffusion LM: symbols *and* the label slot are
  maskable. This is the model we train. Recognition is read out as a single
  denoise of the label slot (clean symbols, label masked) — exactly the t->0
  regime where only the label is absorbing.
* ``mode="label_only"`` — ablation/control: only the label slot is ever masked
  (always, weight 1). A minimal bidirectional recognizer; used to check the
  headline is not an artifact of the symbol-denoising auxiliary loss.

There is deliberately no full ancestral sampler here: recognition needs a single
denoise, not iterative generation (see the counting axis in
:mod:`mdlm.looped_model` for the bounded, opt-in multi-step refinement test).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from mdlm.data import LABEL_TOKENS, TOKEN_MASK, TOKEN_PAD

EPS = 1e-3  # clamp on t to bound the 1/t loss weight


@dataclass
class MaskingConfig:
    mode: str = "mdlm"  # "mdlm" | "label_only"
    t_min: float = EPS
    t_max: float = 1.0


def sample_t(batch_size: int, cfg: MaskingConfig, device: torch.device, generator=None) -> Tensor:
    # Draw on CPU (MPS does not accept a CPU generator) then move.
    t = torch.rand(batch_size, generator=generator).to(device)
    return t * (cfg.t_max - cfg.t_min) + cfg.t_min


def apply_noise(
    clean_ids: Tensor,
    maskable: Tensor,
    t: Tensor,
    *,
    generator=None,
) -> tuple[Tensor, Tensor]:
    """Absorbing forward process. Returns (noised_ids, masked) where ``masked``
    marks positions replaced by ``<MASK>`` (a subset of ``maskable``)."""
    mask_prob = t.unsqueeze(-1)  # (B,1); P(mask) = t for the linear schedule
    u = torch.rand(clean_ids.shape, generator=generator).to(clean_ids.device)
    masked = maskable & (u < mask_prob)
    noised = torch.where(masked, torch.full_like(clean_ids, TOKEN_MASK), clean_ids)
    return noised, masked


def make_training_batch(batch: dict, cfg: MaskingConfig, generator=None) -> dict:
    """Produce the noised input and per-token loss weights for one MDLM step."""
    clean = batch["clean_ids"]
    device = clean.device
    bsz = clean.shape[0]

    if cfg.mode == "label_only":
        # Always mask the label slot only; plain (unit-weight) cross-entropy.
        noised = torch.where(batch["label_mask"], torch.full_like(clean, TOKEN_MASK), clean)
        masked = batch["label_mask"].clone()
        weight = torch.ones(bsz, device=device)
    elif cfg.mode == "mdlm":
        t = sample_t(bsz, cfg, device, generator)
        noised, masked = apply_noise(clean, batch["maskable_mask"], t, generator=generator)
        weight = 1.0 / t  # Rao-Blackwellized weight for the linear schedule
    else:
        raise ValueError(f"unknown masking mode {cfg.mode!r}")

    return {
        "noised_ids": noised,
        "masked": masked,
        "weight": weight,  # (B,) per-sequence loss weight
    }


def mdlm_loss(logits: Tensor, clean_ids: Tensor, masked: Tensor, weight: Tensor) -> Tensor:
    """Weighted masked cross-entropy. ``logits`` (B,T,V); supervise only the
    positions in ``masked`` against their clean targets, weighting sequence b by
    ``weight[b]`` and normalizing by the batch size (NELBO convention)."""
    vocab = logits.shape[-1]
    ce = F.cross_entropy(
        logits.reshape(-1, vocab),
        clean_ids.reshape(-1),
        reduction="none",
        ignore_index=TOKEN_PAD,
    ).reshape(clean_ids.shape)
    per_seq = (ce * masked).sum(dim=-1) * weight  # (B,)
    return per_seq.mean()


# ---------------------------------------------------------------------------
# Recognition readout: a single denoise of the masked label slot.
# ---------------------------------------------------------------------------


@torch.no_grad()
def recognition_logits(model, batch: dict) -> Tensor:
    """One denoising forward with clean symbols and the label slot masked.
    Returns the (B, |LABEL_TOKENS|) logits restricted to the ACCEPT/REJECT
    vocabulary at the label slot."""
    clean = batch["clean_ids"]
    noised = torch.where(batch["label_mask"], torch.full_like(clean, TOKEN_MASK), clean)
    # Natural arange positions (model default): the label slot's absolute index is
    # 0 under condition A (prepend, in-range) and L under condition B (append, OOD).
    logits = model(noised, attention_mask=batch["attention_mask"])
    # Gather the label-slot logits, then restrict to the two label tokens.
    idx = batch["label_pos"].view(-1, 1, 1).expand(-1, 1, logits.shape[-1])
    label_logits = logits.gather(1, idx).squeeze(1)  # (B, V)
    return label_logits[:, list(LABEL_TOKENS)]  # (B, 2)


@torch.no_grad()
def recognition_accuracy(model, batch: dict) -> tuple[int, int]:
    """Returns (num_correct, num_total) for one batch."""
    label_logits = recognition_logits(model, batch)
    pred_idx = label_logits.argmax(dim=-1)  # 0 -> ACCEPT, 1 -> REJECT
    pred_token = torch.tensor(LABEL_TOKENS, device=label_logits.device)[pred_idx]
    correct = (pred_token == batch["label_id"]).sum().item()
    return int(correct), int(batch["label_id"].shape[0])
