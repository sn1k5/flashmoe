"""L1/L2: one online-softmax Triton kernel for dense and varlen attention.

The kernel is deliberately not hidden behind autotune decorators. Inference
callers select a static config before graph capture.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..contracts import AttentionConfig

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU documentation/reference installations remain usable.
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _fa_online_kernel(
        q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, cu_q_ptr, cu_k_ptr,
        softmax_scale,
        stride_qb, stride_qh, stride_qm,
        stride_kb, stride_kh, stride_kn,
        stride_vb, stride_vh, stride_vn,
        stride_ob, stride_oh, stride_om,
        num_q_heads: tl.constexpr,
        head_group: tl.constexpr,
        max_q,
        CAUSAL: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        RETURN_LSE: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        batch = pid_bh // num_q_heads
        head = pid_bh % num_q_heads
        kv_head = head // head_group

        q_start = tl.load(cu_q_ptr + batch)
        q_stop = tl.load(cu_q_ptr + batch + 1)
        k_start = tl.load(cu_k_ptr + batch)
        k_stop = tl.load(cu_k_ptr + batch + 1)
        q_len = q_stop - q_start
        k_len = k_stop - k_start
        if pid_m * BLOCK_M >= q_len:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        q_mask = (offs_m < q_len)[:, None] & (offs_d < HEAD_DIM)[None, :]
        q_base = q_ptr + batch * stride_qb + q_start * stride_qm + head * stride_qh
        k_base = k_ptr + batch * stride_kb + k_start * stride_kn + kv_head * stride_kh
        v_base = v_ptr + batch * stride_vb + k_start * stride_vn + kv_head * stride_vh
        q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=q_mask, other=0.0)

        running_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
        normalizer = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        causal_offset = k_len - q_len
        if CAUSAL:
            end_n = tl.minimum(k_len, causal_offset + pid_m * BLOCK_M + BLOCK_M)
            end_n = tl.maximum(end_n, 0)
        else:
            end_n = k_len

        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_mask = (offs_n < k_len)[:, None] & (offs_d < HEAD_DIM)[None, :]
            k_tile = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :],
                mask=kv_mask, other=0.0,
            )
            scores = tl.dot(q, tl.trans(k_tile)) * softmax_scale
            valid = (offs_m < q_len)[:, None] & (offs_n < k_len)[None, :]
            if CAUSAL:
                valid &= offs_n[None, :] <= (offs_m + causal_offset)[:, None]
            scores = tl.where(valid, scores, float("-inf"))

            tile_max = tl.max(scores, axis=1)
            new_max = tl.maximum(running_max, tile_max)
            safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
            old_max = tl.where(running_max == float("-inf"), 0.0, running_max)
            alpha = tl.exp(old_max - safe_max)
            p = tl.exp(scores - safe_max[:, None])
            normalizer = normalizer * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_tile = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :],
                mask=kv_mask, other=0.0,
            )
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            running_max = new_max

        denominator = tl.where(normalizer == 0.0, 1.0, normalizer)
        result = acc / denominator[:, None]
        out_base = out_ptr + batch * stride_ob + q_start * stride_om + head * stride_oh
        tl.store(out_base + offs_m[:, None] * stride_om + offs_d[None, :], result.to(out_ptr.dtype.element_ty), mask=q_mask)
        if RETURN_LSE:
            lse = tl.where(normalizer == 0.0, float("-inf"), running_max + tl.log(denominator))
            lse_offsets = (batch * num_q_heads + head) * max_q + offs_m
            tl.store(lse_ptr + lse_offsets, lse, mask=offs_m < q_len)


def _require_triton() -> None:
    if triton is None:
        raise ImportError("Triton backend requires a CUDA PyTorch environment and 'pip install triton'")


def triton_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    causal: bool,
    softmax_scale: Optional[float],
    dense: bool,
    config: AttentionConfig,
    return_lse: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Launch the common kernel. `dense` selects BSHD strides versus THD strides."""
    _require_triton()
    if not q.is_cuda:
        raise ValueError("Triton attention requires CUDA tensors")
    head_dim = q.shape[-1]
    config.validate(head_dim)
    if q.dtype == torch.float32:
        raise TypeError("The optimized Triton path intentionally accepts FP16/BF16 only")
    batch = cu_seqlens_q.numel() - 1
    q_heads = q.shape[-2]
    kv_heads = k.shape[-2]
    if dense:
        out = torch.empty_like(q)
        strides = (
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
        )
    else:
        out = torch.empty_like(q)
        strides = (
            0, q.stride(1), q.stride(0),
            0, k.stride(1), k.stride(0),
            0, v.stride(1), v.stride(0),
            0, out.stride(1), out.stride(0),
        )
    lse = (
        torch.full((batch, q_heads, max_seqlen_q), -float("inf"), device=q.device, dtype=torch.float32)
        if return_lse else q  # Dummy pointer; RETURN_LSE is constexpr false.
    )
    scale = softmax_scale if softmax_scale is not None else head_dim ** -0.5
    grid = (triton.cdiv(max_seqlen_q, config.block_m), batch * q_heads)
    _fa_online_kernel[grid](
        q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, scale,
        *strides,
        num_q_heads=q_heads,
        head_group=q_heads // kv_heads,
        max_q=max_seqlen_q,
        CAUSAL=causal,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        RETURN_LSE=return_lse,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return (out, lse) if return_lse else out
