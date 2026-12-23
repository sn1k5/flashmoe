"""Router math and capacity semantics, kept separate from expert GEMMs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass(frozen=True)
class RouterOutput:
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    probabilities: torch.Tensor


def topk_router(
    logits: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool = True,
) -> RouterOutput:
    """Stable softmax followed by top-k.

    Renormalization is explicit because it changes the expert output scale.
    """
    if logits.ndim != 2:
        raise ValueError("router logits must be [tokens, experts]")
    if not 1 <= top_k <= logits.shape[1]:
        raise ValueError("top_k must be in [1, num_experts]")
    probabilities = torch.softmax(logits.float(), dim=-1)
    weights, ids = torch.topk(probabilities, top_k, dim=-1, sorted=True)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return RouterOutput(ids, weights.to(logits.dtype), probabilities)


def switch_auxiliary_loss(
    probabilities: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """N * sum(f_e * P_e), a teaching reference for load-balancing loss."""
    _, experts = probabilities.shape
    assignments = torch.nn.functional.one_hot(topk_ids, experts).float().sum(dim=1)
    fraction = assignments.mean(dim=0)
    mean_probability = probabilities.float().mean(dim=0)
    return experts * (fraction * mean_probability).sum()


def apply_expert_capacity(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    capacity: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference capacity filter; overflow routes are dropped in token order.

    Returns updated ids, weights and `dropped[ tokens, top_k ]`. Optimized
    inference should either reserve enough capacity or expose drop statistics;
    silently dropping tokens makes numerical comparisons very confusing.
    """
    if capacity < 0:
        raise ValueError("capacity must be non-negative")
    weights = topk_weights.clone()
    dropped = torch.zeros_like(topk_ids, dtype=torch.bool)
    flat_ids = topk_ids.reshape(-1)
    for expert in range(topk_ids.max().item() + 1 if topk_ids.numel() else 0):
        positions = torch.nonzero(flat_ids == expert, as_tuple=False).flatten()
        overflow = positions[capacity:]
        dropped.reshape(-1)[overflow] = True
        weights.reshape(-1)[overflow] = 0
    return topk_ids, weights, dropped


def routing_statistics(topk_ids: torch.Tensor, num_experts: int) -> dict[str, torch.Tensor | float]:
    counts = torch.bincount(topk_ids.flatten(), minlength=num_experts)
    ideal = counts.float().mean()
    imbalance = counts.max().float() / ideal.clamp_min(1)
    return {
        "expert_counts": counts,
        "max_over_mean": float(imbalance.item()),
        "active_experts": int((counts > 0).sum().item()),
    }
