"""L0/L1 MoE references: expert loop first, then vectorized expert batches."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _check_weights(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor) -> None:
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3 or w3.ndim != 3:
        raise ValueError("x must be [T,H]; w1/w3 [E,I,H]; w2 [E,H,I]")
    experts, intermediate, hidden = w1.shape
    if w3.shape != (experts, intermediate, hidden):
        raise ValueError("w3 must have the same shape as w1")
    if w2.shape != (experts, hidden, intermediate) or x.shape[1] != hidden:
        raise ValueError("incompatible SwiGLU weight shapes")


def expert_swiglu(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    gate = F.linear(x, w1)
    up = F.linear(x, w3)
    return F.linear(F.silu(gate.float()) * up.float(), w2)


def moe_reference(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
) -> torch.Tensor:
    """Equation-first baseline; one expert and one explicit index_add at a time."""
    _check_weights(x, w1, w2, w3)
    if topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != x.shape[0]:
        raise ValueError("topk ids/weights must be [tokens, top_k]")
    out = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(w1.shape[0]):
        token_ids, slot_ids = torch.nonzero(topk_ids == expert, as_tuple=True)
        if token_ids.numel() == 0:
            continue
        selected = x[token_ids]
        y = expert_swiglu(selected.float(), w1[expert].float(), w2[expert].float(), w3[expert].float())
        y = y * topk_weights[token_ids, slot_ids].float().unsqueeze(-1)
        out.index_add_(0, token_ids, y)
    return out.to(x.dtype)


def moe_vectorized(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
) -> torch.Tensor:
    """L1 alternative: dense all-token/all-expert compute, simple but often wasteful.

    It is intentionally not the default: its FLOPs grow with E*T rather than
    the number of routes T*K. It makes the cost of avoiding permutation visible.
    """
    _check_weights(x, w1, w2, w3)
    gate = torch.einsum("th,eih->tei", x.float(), w1.float())
    up = torch.einsum("th,eih->tei", x.float(), w3.float())
    hidden = F.silu(gate) * up
    all_outputs = torch.einsum("tei,ehi->teh", hidden, w2.float())
    route_mask = F.one_hot(topk_ids, w1.shape[0]).to(all_outputs.dtype)
    weighted = all_outputs.unsqueeze(1) * route_mask.unsqueeze(-1) * topk_weights.float().unsqueeze(-1).unsqueeze(-1)
    return weighted.sum(dim=(1, 2)).to(x.dtype)
