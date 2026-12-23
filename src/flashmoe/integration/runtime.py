"""Framework-neutral inference wrapper with fixed config and no autotune."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..attention import AttentionConfig, flash_attention, flash_attention_varlen


class InferenceAttention(nn.Module):
    """Owns static launch parameters, not Q/K/V or KV-cache storage."""

    def __init__(self, *, causal: bool = True, config: Optional[AttentionConfig] = None, backend: str = "auto") -> None:
        super().__init__()
        self.causal = causal
        self.config = config or AttentionConfig()
        self.backend = backend

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: Optional[float] = None) -> torch.Tensor:
        return flash_attention(
            q, k, v, causal=self.causal, softmax_scale=softmax_scale,
            backend=self.backend, config=self.config,
        )

    def varlen(
        self,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int, max_seqlen_k: int,
        softmax_scale: Optional[float] = None,
    ) -> torch.Tensor:
        return flash_attention_varlen(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            causal=self.causal, softmax_scale=softmax_scale,
            backend=self.backend, config=self.config,
        )
