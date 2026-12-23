"""Public attention API shared by examples, tests and framework adapters."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..contracts import (
    AttentionConfig,
    check_qkv_dense,
    check_qkv_varlen,
    validate_varlen_metadata_host,
)
from .reference import attention_reference, varlen_attention_reference
from .triton_kernels import triton_attention


def _backend(name: str, q: torch.Tensor) -> str:
    if name == "auto":
        return "triton" if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) else "reference"
    if name not in ("reference", "online_reference", "triton"):
        raise ValueError(f"unknown attention backend: {name}")
    return name


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    softmax_scale: Optional[float] = None,
    backend: str = "auto",
    config: Optional[AttentionConfig] = None,
    return_lse: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Dense BSHD attention. GQA/MQA use the same head mapping in every backend."""
    check_qkv_dense(q, k, v, require_contiguous=False)
    selected = _backend(backend, q)
    if selected == "triton":
        check_qkv_dense(q, k, v, require_contiguous=True)
    if selected == "online_reference":
        from .reference import online_attention_reference
        result = online_attention_reference(
            q, k, v, causal=causal, softmax_scale=softmax_scale,
            block_n=(config or AttentionConfig()).block_n,
        )
        if return_lse:
            _, lse = attention_reference(q, k, v, causal=causal, softmax_scale=softmax_scale, return_lse=True)
            return result, lse
        return result
    if selected == "reference":
        return attention_reference(q, k, v, causal=causal, softmax_scale=softmax_scale, return_lse=return_lse)
    batch, _, seq_q, _ = q.shape
    seq_k = k.shape[-2]
    cu_q = torch.arange(0, (batch + 1) * seq_q, seq_q, device=q.device, dtype=torch.int32)
    cu_k = torch.arange(0, (batch + 1) * seq_k, seq_k, device=q.device, dtype=torch.int32)
    return triton_attention(
        q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=seq_q, causal=causal, softmax_scale=softmax_scale,
        dense=True, config=config or AttentionConfig(), return_lse=return_lse,
    )


def flash_attention_varlen(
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
    backend: str = "auto",
    config: Optional[AttentionConfig] = None,
    return_lse: bool = False,
    validate_metadata: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Packed THD varlen attention.

    `validate_metadata=True` synchronizes and is intended for tests/untrusted
    metadata. Trusted inference runners should construct valid metadata once and
    leave it false, matching the no-hidden-sync contract.
    """
    check_qkv_varlen(
        q, k, v, cu_seqlens_q, cu_seqlens_k,
        require_contiguous=False, validate_metadata=validate_metadata,
    )
    selected = _backend(backend, q)
    if selected == "triton":
        check_qkv_varlen(
            q, k, v, cu_seqlens_q, cu_seqlens_k,
            require_contiguous=True, validate_metadata=validate_metadata,
        )
    if validate_metadata:
        validate_varlen_metadata_host(q, k, cu_q=cu_seqlens_q, cu_k=cu_seqlens_k, max_q=max_seqlen_q, max_k=max_seqlen_k)
    elif max_seqlen_q <= 0 or max_seqlen_k <= 0:
        raise ValueError("max_seqlen_q/k must be positive")
    if selected == "online_reference":
        selected = "reference"
    if selected == "reference":
        return varlen_attention_reference(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            causal=causal, softmax_scale=softmax_scale, return_lse=return_lse,
        )
    return triton_attention(
        q, k, v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q, causal=causal, softmax_scale=softmax_scale,
        dense=False, config=config or AttentionConfig(), return_lse=return_lse,
    )
