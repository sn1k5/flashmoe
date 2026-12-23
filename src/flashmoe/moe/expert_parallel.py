"""L4: fixed-shape expert-parallel dispatch/combine with explicit capacity.

The implementation intentionally favors auditability over communication
 efficiency. Every destination chunk has `capacity + 1` rows; the final row is a
trash slot. Static ordinal computation avoids boolean indexing and host-sized
loops, making the tensor shapes CUDA-graph friendly. Default capacity=T*K is
strictly no-drop but can be memory intensive; production implementations should
replace it with tuned capacity and variable-size collective kernels.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

from .api import moe_swiglu
from .grouped import GroupedGemmConfig


class ExpertParallelSwiGLU(nn.Module):
    """Inference-only EP MoE with global router ids and local expert weights.

    Args:
        num_experts: Global expert count, split uniformly over `process_group`.
        hidden_size/intermediate_size: SwiGLU dimensions.
        process_group: An initialized torch.distributed process group.
        capacity: Maximum routes sent to one destination rank. None means the
            worst-case no-drop value tokens*top_k, known inside forward.
        check_capacity: If true, synchronizes only when overflow is possible and
            raises instead of silently dropping routes.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        process_group: Optional[dist.ProcessGroup] = None,
        capacity: Optional[int] = None,
        check_capacity: bool = True,
        backend: str = "auto",
        config: Optional[GroupedGemmConfig] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.process_group = process_group
        self.world_size = dist.get_world_size(process_group)
        self.rank = dist.get_rank(process_group)
        if num_experts % self.world_size:
            raise ValueError("this teaching EP implementation requires uniform expert sharding")
        self.num_experts = num_experts
        self.local_experts = num_experts // self.world_size
        self.capacity = capacity
        self.check_capacity = check_capacity
        self.backend = backend
        self.config = config or GroupedGemmConfig()
        factory = {"device": device, "dtype": dtype}
        self.w1 = nn.Parameter(torch.empty(self.local_experts, intermediate_size, hidden_size, **factory))
        self.w2 = nn.Parameter(torch.empty(self.local_experts, hidden_size, intermediate_size, **factory))
        self.w3 = torch.nn.Parameter(torch.empty(self.local_experts, intermediate_size, hidden_size, **factory))
        for weight in (self.w1, self.w2, self.w3):
            nn.init.normal_(weight, std=0.02)
        self.last_overflow: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        if not dist.is_initialized():
            raise RuntimeError("ExpertParallelSwiGLU requires an initialized process group")
        if x.ndim != 2 or topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != x.shape[0]:
            raise ValueError("expected x[T,H], topk_ids/topk_weights[T,K]")
        # Valid global ids are part of the router contract. Avoid min().item()
        # validation here because it would synchronize every inference step.
        tokens, top_k = topk_ids.shape
        routes = tokens * top_k
        capacity = self.capacity if self.capacity is not None else routes
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        width = capacity + 1  # Last row is a trash slot for static scatter.
        flat_ids = topk_ids.reshape(-1).long()
        flat_weights = topk_weights.reshape(-1)
        source_tokens = torch.arange(tokens, device=x.device).repeat_interleave(top_k)
        flat_x = x[source_tokens]
        destination = torch.div(flat_ids, self.local_experts, rounding_mode="floor")

        # Destination-wise prefix gives each route a stable ordinal. This is
        # entirely tensorized, so no host-sized nonzero result is required.
        destination_one_hot = F.one_hot(destination, self.world_size).transpose(0, 1)
        ordinals_by_destination = destination_one_hot.cumsum(dim=1) - 1
        ordinal = ordinals_by_destination.transpose(0, 1)[
            torch.arange(routes, device=x.device), destination
        ]
        accepted = ordinal < capacity
        safe_ordinal = torch.where(accepted, ordinal, torch.full_like(ordinal, capacity))
        linear_index = destination * width + safe_ordinal
        counts = torch.bincount(destination, minlength=self.world_size)
        overflow = (counts > capacity).any()
        self.last_overflow = overflow
        if self.check_capacity and capacity < routes and bool(overflow.item()):
            raise RuntimeError("EP capacity overflow; increase capacity or implement an explicit drop policy")

        send_x = x.new_zeros((self.world_size * width, x.shape[1]))
        send_expert = torch.zeros(self.world_size * width, dtype=torch.long, device=x.device)
        send_source = torch.full((self.world_size * width,), -1, dtype=torch.long, device=x.device)
        send_weight = topk_weights.new_zeros(self.world_size * width)
        send_x.index_copy_(0, linear_index, flat_x)
        send_expert.index_copy_(0, linear_index, flat_ids.remainder(self.local_experts))
        send_source.index_copy_(0, linear_index, torch.arange(routes, device=x.device))
        send_weight.index_copy_(0, linear_index, flat_weights)
        # Overflow routes share the trash row; make its semantics explicitly
        # empty instead of allowing an arbitrary duplicate write to survive.
        send_source.view(self.world_size, width)[:, capacity] = -1
        send_weight.view(self.world_size, width)[:, capacity] = 0

        received_x = torch.empty_like(send_x)
        received_expert = torch.empty_like(send_expert)
        received_weight = torch.empty_like(send_weight)
        dist.all_to_all_single(received_x, send_x, group=self.process_group)
        dist.all_to_all_single(received_expert, send_expert, group=self.process_group)
        dist.all_to_all_single(received_weight, send_weight, group=self.process_group)

        # Padding rows have weight zero and expert zero. They do extra work in
        # this clear static-shape version, but never affect the final result.
        local_y = moe_swiglu(
            received_x,
            received_expert.reshape(-1, 1),
            received_weight.reshape(-1, 1),
            self.w1, self.w2, self.w3,
            backend=self.backend, deterministic=True, config=self.config,
        )
        returned_y = torch.empty_like(local_y)
        dist.all_to_all_single(returned_y, local_y, group=self.process_group)

        # Chunk order on return matches the original send_source metadata.
        combined = x.new_zeros((routes + 1, x.shape[1]))
        safe_source = torch.where(send_source >= 0, send_source, torch.full_like(send_source, routes))
        combined.index_copy_(0, safe_source, returned_y.to(x.dtype))
        by_slot = combined[:routes].reshape(tokens, top_k, x.shape[1])
        return by_slot.float().sum(dim=1).to(x.dtype)
