"""Looped (weight-tied) bidirectional denoiser for the counting probe.

"Iterative denoising as recurrence", made concrete and no-op-free: one shared
``BidirectionalBlock`` is applied ``num_loops`` times, carrying the hidden state
across applications (the universal-transformer / looped-transformer construction,
mirroring blocksmith's causal ``LoopedTransformerLM``). One application is exactly
one denoiser step, so ``num_loops`` is the number of refinement steps ``k``.

The key property for the causal claim: **weight-tying fixes the parameter count
while ``k`` varies**, so if recognition accuracy climbs with ``k`` it can only be
the iteration (effective depth / sequential compute), not added capacity. ``k=1``
reduces to a single-block forward — the chance baseline already measured for
counting.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Bool, Int

from mdlm.model import RMSNorm  # re-exported in model.py's import block
from mdlm.model import BidirectionalBlock, Embedding, Linear, default_d_ff, MODEL_CONFIGS


class LoopedBidirectionalDenoiser(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_loops: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float = 10_000.0,
        pos_encoding: str = "rope",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if num_loops < 1:
            raise ValueError("num_loops must be >= 1")
        self.vocab_size = vocab_size
        self.num_loops = num_loops
        self.pos_encoding = pos_encoding
        self.causal = False
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        if pos_encoding == "learned":
            self.position_embeddings = nn.Embedding(context_length, d_model, device=device, dtype=dtype)
        # single shared block, looped
        self.block = BidirectionalBlock(
            d_model, num_heads, d_ff, context_length, theta, pos_encoding=pos_encoding, causal=False,
            device=device, dtype=dtype,
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def _mask_pad(self, x, attention_mask):
        if attention_mask is None:
            return x
        return x.masked_fill(~attention_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        in_indices: Int[torch.Tensor, " batch seq"],
        token_positions: Int[torch.Tensor, " batch seq"] | None = None,
        attention_mask: Bool[torch.Tensor, " batch seq"] | None = None,
        num_loops: int | None = None,
        return_hidden: bool = False,
    ):
        k = self.num_loops if num_loops is None else num_loops
        x = self.token_embeddings(in_indices)
        if self.pos_encoding == "learned":
            if token_positions is None:
                token_positions = torch.arange(in_indices.shape[-1], device=in_indices.device, dtype=torch.long)
            x = x + self.position_embeddings(token_positions)
        x = self._mask_pad(x, attention_mask)
        hidden: list[torch.Tensor] = []
        for _ in range(k):
            x = self.block(x, token_positions, attention_mask)
            x = self._mask_pad(x, attention_mask)
            if return_hidden:
                hidden.append(x)  # hidden state after each denoising iteration
        x = self.ln_final(x)
        x = self._mask_pad(x, attention_mask)
        logits = self.lm_head(x)
        if return_hidden:
            return logits, hidden
        return logits


def build_looped_model(
    model_size: str,
    pos_encoding: str,
    vocab_size: int,
    context_length: int,
    num_loops: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    d_model_override: int | None = None,
) -> LoopedBidirectionalDenoiser:
    cfg = MODEL_CONFIGS[model_size]
    # Depth here is num_loops, not num_layers, so only d_model/num_heads are read
    # from the size config. Sizes that alias another size's width would silently
    # build the identical network under a different name (small/medium/deeper all
    # share 128/4) — refuse them so a size sweep can't produce duplicated runs.
    if model_size in ("medium", "deeper") and not d_model_override:
        raise ValueError(
            f"model_size='{model_size}' is width-identical to 'small' for the looped "
            "denoiser (num_layers is unused; depth = num_loops). Use 'small', 'large', "
            "or pass d_model_override for a genuinely different looped model."
        )
    d_model = d_model_override if d_model_override else cfg["d_model"]
    num_heads = cfg["num_heads"]
    if d_model % num_heads != 0:
        d_model = ((d_model + num_heads - 1) // num_heads) * num_heads  # round up to a multiple of heads
    return LoopedBidirectionalDenoiser(
        vocab_size=vocab_size,
        context_length=context_length,
        num_loops=num_loops,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=default_d_ff(d_model),
        theta=10_000.0,
        pos_encoding=pos_encoding,
        device=device,
        dtype=dtype,
    )
