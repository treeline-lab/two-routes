"""Bidirectional transformer for the MDLM objective.

We reuse the building blocks from ``blocksmith_lm`` (the same RMSNorm, SwiGLU,
RoPE, Linear and Embedding modules used by the base suite AR transformer) so the
only architectural difference between the MDLM model and the AR baseline is
*bidirectional vs. causal attention* and a denoising vs. next-token head. This
keeps the comparison clean: any gap is attributable to the readout direction,
not to incidental architecture differences.

Three positional encodings, matched to the base suite:
* ``rope``     — rotary applied to Q/K (relative).
* ``learned``  — additive learned absolute position table (untrained beyond the
                 training length range; this is where OOD readout collapses for AR).
* ``nope``     — no explicit positional signal.

There is no causal mask: every position attends to every (non-pad) position.
A masked label slot therefore has no privileged "final position" — the core of
the thesis.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor

from blocksmith_lm.embedding import Embedding
from blocksmith_lm.linear import Linear

try:  # the pinned blocksmith-lm release ships this module as `rnsnorm` (later fixed to `rmsnorm`)
    from blocksmith_lm.rmsnorm import RMSNorm
except ModuleNotFoundError:  # pragma: no cover
    from blocksmith_lm.rnsnorm import RMSNorm
from blocksmith_lm.rotary_positional_embedding import RotaryPositionalEmbedding
from blocksmith_lm.scaled_dot_product_attention import scaled_dot_product_attention
from blocksmith_lm.swiglu import SwiGLU


class BidirectionalSelfAttention(nn.Module):
    """Multi-head self-attention with full (non-causal) attention and an
    optional RoPE relative encoding. Honors a per-position padding mask."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int,
        theta: float,
        pos_encoding: str = "rope",
        causal: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.pos_encoding = pos_encoding
        self.causal = causal
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        if pos_encoding == "rope":
            self.RoPE = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)

    def forward(
        self,
        x: Float[Tensor, " batch seq d_model"],
        token_positions: Int[Tensor, " batch seq"] | None = None,
        attention_mask: Bool[Tensor, " batch seq"] | None = None,
    ) -> Float[Tensor, " batch seq d_model"]:
        Q = rearrange(self.q_proj(x), "... s (h d) -> ... h s d", h=self.num_heads)
        K = rearrange(self.k_proj(x), "... s (h d) -> ... h s d", h=self.num_heads)
        V = rearrange(self.v_proj(x), "... s (h d) -> ... h s d", h=self.num_heads)

        if self.pos_encoding == "rope":
            pos = token_positions
            if pos is None:
                pos = torch.arange(x.shape[-2], device=x.device, dtype=torch.long)
            Q = self.RoPE(Q, pos)
            K = self.RoPE(K, pos)

        mask = None
        if attention_mask is not None:
            pad = attention_mask.unsqueeze(1).unsqueeze(-1)
            Q = Q.masked_fill(~pad, 0.0)
            K = K.masked_fill(~pad, 0.0)
            V = V.masked_fill(~pad, 0.0)
            key_valid = attention_mask.unsqueeze(1).unsqueeze(2)
            query_valid = attention_mask.unsqueeze(1).unsqueeze(3)
            mask = key_valid & query_valid  # padding mask
        if self.causal:
            seq = Q.shape[-2]
            tril = torch.tril(torch.ones(seq, seq, device=Q.device, dtype=torch.bool))
            mask = tril if mask is None else (mask & tril)

        O = scaled_dot_product_attention(Q, K, V, mask=mask)
        O = rearrange(O, "... h s d -> ... s (h d)")
        return self.output_proj(O)


class BidirectionalBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        pos_encoding: str = "rope",
        causal: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = BidirectionalSelfAttention(
            d_model, num_heads, max_seq_len, theta, pos_encoding=pos_encoding, causal=causal, device=device, dtype=dtype
        )
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x, token_positions=None, attention_mask=None):
        x = x + self.attn(self.ln1(x), token_positions, attention_mask)
        x = x + self.ffn(self.ln2(x))
        return x


class BidirectionalTransformer(nn.Module):
    """Encoder-only transformer that emits per-position vocabulary logits, used
    as the denoiser p_theta(x | x_t) for the MDLM objective."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float = 10_000.0,
        pos_encoding: str = "rope",
        causal: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.pos_encoding = pos_encoding
        self.causal = causal
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        if pos_encoding == "learned":
            self.position_embeddings = nn.Embedding(context_length, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                BidirectionalBlock(
                    d_model, num_heads, d_ff, context_length, theta, pos_encoding=pos_encoding, causal=causal,
                    device=device, dtype=dtype
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def _mask_pad(self, x, attention_mask):
        if attention_mask is None:
            return x
        return x.masked_fill(~attention_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        in_indices: Int[Tensor, " batch seq"],
        token_positions: Int[Tensor, " batch seq"] | None = None,
        attention_mask: Bool[Tensor, " batch seq"] | None = None,
        return_hidden: bool = False,
    ):
        x = self.token_embeddings(in_indices)
        if self.pos_encoding == "learned":
            if token_positions is None:
                token_positions = torch.arange(in_indices.shape[-1], device=in_indices.device, dtype=torch.long)
            x = x + self.position_embeddings(token_positions)
        x = self._mask_pad(x, attention_mask)
        hidden: list[Tensor] = []
        for layer in self.layers:
            x = layer(x, token_positions, attention_mask)
            x = self._mask_pad(x, attention_mask)
            if return_hidden:
                hidden.append(x)
        x = self.ln_final(x)
        x = self._mask_pad(x, attention_mask)
        logits = self.lm_head(x)
        if return_hidden:
            return logits, hidden
        return logits


MODEL_CONFIGS: dict[str, dict] = {
    "tiny": {"num_layers": 1, "d_model": 64, "num_heads": 2},
    "small": {"num_layers": 2, "d_model": 128, "num_heads": 4},
    "medium": {"num_layers": 4, "d_model": 128, "num_heads": 4},
    "deeper": {"num_layers": 6, "d_model": 128, "num_heads": 4},
    # ~14.2M params: a scale check (~11x 'deeper') that the geometry effects are
    # not confined to the <=1.28M sweep. Used only for the discriminating-task run.
    "large": {"num_layers": 8, "d_model": 384, "num_heads": 6},
}
MODEL_SIZES = list(MODEL_CONFIGS.keys())
POS_ENCODINGS = ["rope", "learned", "nope"]


def default_d_ff(d_model: int) -> int:
    # Match blocksmith's convention: 8/3 * d_model rounded to a multiple of 64.
    raw = int(8 * d_model / 3)
    return ((raw + 63) // 64) * 64


def build_model(
    model_size: str,
    pos_encoding: str,
    vocab_size: int,
    context_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    causal: bool = False,
    num_layers: int | None = None,
) -> BidirectionalTransformer:
    cfg = MODEL_CONFIGS[model_size]
    return BidirectionalTransformer(
        vocab_size=vocab_size,
        context_length=context_length,
        num_layers=num_layers if num_layers is not None else cfg["num_layers"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        d_ff=default_d_ff(cfg["d_model"]),
        theta=10_000.0,
        pos_encoding=pos_encoding,
        causal=causal,
        device=device,
        dtype=dtype,
    )
