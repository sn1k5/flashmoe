"""Public local MoE API and the L0 -> L2 composition."""
from __future__ import annotations

import torch

from .grouped import (
    GroupedGemmConfig,
    flat_grouped_ffn,
    permute_tokens,
    unpermute_tokens,
)
from .reference import moe_reference, moe_vectorized


def moe_swiglu(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    *,
    backend: str = "auto",
    deterministic: bool = True,
    config: GroupedGemmConfig | None = None,
) -> torch.Tensor:
    selected = backend
    if selected == "auto":
        selected = "triton" if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) else "reference"
    if selected == "reference":
        return moe_reference(x, topk_ids, topk_weights, w1, w2, w3)
    if selected == "vectorized":
        return moe_vectorized(x, topk_ids, topk_weights, w1, w2, w3)
    if selected != "triton":
        raise ValueError(f"unknown MoE backend: {backend}")
    permutation = permute_tokens(x, topk_ids, topk_weights)
    sorted_y = flat_grouped_ffn(
        permutation.sorted_x, permutation.expert_ids, w1, w2, w3,
        backend="triton", config=config or GroupedGemmConfig(),
    )
    return unpermute_tokens(sorted_y, permutation, deterministic=deterministic)


__all__ = ["moe_swiglu", "moe_reference", "moe_vectorized", "GroupedGemmConfig"]
