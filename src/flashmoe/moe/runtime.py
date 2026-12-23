"""Small inference-facing module; weights and launch config are owned explicitly."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .api import moe_swiglu
from .grouped import GroupedGemmConfig
from .router import topk_router


class SwiGLUMoE(nn.Module):
    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        *,
        renormalize: bool = True,
        backend: str = "auto",
        deterministic: bool = True,
        config: Optional[GroupedGemmConfig] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.router_weight = nn.Parameter(torch.empty(num_experts, hidden_size, **factory))
        self.w1 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size, **factory))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size, **factory))
        self.w3 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size, **factory))
        nn.init.normal_(self.router_weight, std=0.02)
        for weight in (self.w1, self.w2, self.w3):
            nn.init.normal_(weight, std=0.02)
        self.top_k = top_k
        self.renormalize = renormalize
        self.backend = backend
        self.deterministic = deterministic
        self.config = config or GroupedGemmConfig()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        route = topk_router(F.linear(x, self.router_weight), self.top_k, renormalize=self.renormalize)
        return moe_swiglu(
            x, route.topk_ids, route.topk_weights,
            self.w1, self.w2, self.w3,
            backend=self.backend, deterministic=self.deterministic, config=self.config,
        )
