"""L0: equation-first attention references.

The materialized version is intentionally easy to inspect and intentionally
allocates O(S^2) scores. The online version implements the same recurrence as
Triton without requiring a GPU.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


def _repeat_kv(x: torch.Tensor, q_heads: int) -> torch.Tensor:
    if x.shape[-3] == q_heads:
        return x
    return x.repeat_interleave(q_heads // x.shape[-3], dim=-3)


def attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Dense BSHD reference with explicit GQA expansion and FP32 accumulation."""
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    k = _repeat_kv(k, q.shape[1])
    v = _repeat_kv(v, q.shape[1])
    scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
    if causal:
        q_pos = torch.arange(q.shape[-2], device=q.device)[:, None]
        k_pos = torch.arange(k.shape[-2], device=q.device)[None, :]
        offset = k.shape[-2] - q.shape[-2]
        allowed = k_pos <= q_pos + offset
        scores = scores.masked_fill(~allowed, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(lse)[..., None], probs, torch.zeros_like(probs))
    out = torch.einsum("bhqk,bhkd->bhqd", probs, v.float()).to(q.dtype)
    if return_lse:
        return out, lse
    return out


def online_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_n: int = 32,
    causal: bool = True,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """CPU/GPU-agnostic online recurrence; useful before reading Triton code."""
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    k = _repeat_kv(k, q.shape[1])
    v = _repeat_kv(v, q.shape[1])
    b, h, sq, d = q.shape
    sk = k.shape[-2]
    acc = torch.zeros((b, h, sq, d), dtype=torch.float32, device=q.device)
    running_max = torch.full((b, h, sq), -float("inf"), device=q.device)
    normalizer = torch.zeros_like(running_max)
    q_pos = torch.arange(sq, device=q.device)[:, None]
    offset = sk - sq
    for start in range(0, sk, block_n):
        stop = min(start + block_n, sk)
        k_pos = torch.arange(start, stop, device=q.device)[None, :]
        scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k[:, :, start:stop].float()) * scale
        valid = torch.ones_like(scores, dtype=torch.bool)
        if causal:
            valid &= k_pos <= q_pos + offset
        scores = scores.masked_fill(~valid, -float("inf"))
        tile_max = scores.amax(dim=-1)
        new_max = torch.maximum(running_max, tile_max)
        safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
        old_for_exp = torch.where(
            torch.isfinite(running_max), running_max, torch.zeros_like(running_max)
        )
        alpha = torch.exp(old_for_exp - safe_max)
        p = torch.exp(scores - safe_max[..., None])
        normalizer = normalizer * alpha + p.sum(dim=-1)
        acc = acc * alpha[..., None] + torch.einsum(
            "bhqk,bhkd->bhqd", p, v[:, :, start:stop].float()
        )
        running_max = new_max
    out = acc / torch.where(normalizer == 0, 1, normalizer)[..., None]
    return out.to(q.dtype)


def varlen_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    causal: bool = True,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """THD varlen reference. The Python loop is the specification, not an optimization."""
    del max_seqlen_k  # Shape checks belong to the public API; math only needs max_q for LSE.
    outputs = []
    lses = []
    q_cu = cu_seqlens_q.tolist()
    k_cu = cu_seqlens_k.tolist()
    for q0, q1, k0, k1 in zip(q_cu, q_cu[1:], k_cu, k_cu[1:], strict=False):
        qb = q[q0:q1].transpose(0, 1)  # [H, Sq, D]
        kb = k[k0:k1].transpose(0, 1)
        vb = v[k0:k1].transpose(0, 1)
        result = attention_reference(
            qb.unsqueeze(0), kb.unsqueeze(0), vb.unsqueeze(0),
            causal=causal, softmax_scale=softmax_scale, return_lse=return_lse,
        )
        if return_lse:
            ob, lb = result
            padded = torch.full(
                (1, qb.shape[0], max_seqlen_q), -float("inf"),
                dtype=lb.dtype, device=lb.device,
            )
            padded[0, :, : qb.shape[1]] = lb[0]
            lses.append(padded)
        else:
            ob = result
        outputs.append(ob[0].transpose(0, 1))
    out = torch.cat(outputs, dim=0) if outputs else q.new_empty((0, q.shape[1], q.shape[2]))
    if return_lse:
        return out, torch.cat(lses, dim=0)
    return out
