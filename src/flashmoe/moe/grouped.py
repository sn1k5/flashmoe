"""L2/L3: permutation and grouped GEMM without host-sized dynamic launches."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .reference import expert_swiglu

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


@dataclass(frozen=True)
class GroupedGemmConfig:
    block_m: int = 32
    block_n: int = 64
    block_k: int = 32
    num_warps: int = 4
    num_stages: int = 2

    def validate(self) -> None:
        if min(self.block_m, self.block_n, self.block_k) < 16:
            raise ValueError("grouped GEMM teaching tiles must be >= 16")
        if self.num_warps not in (1, 2, 4, 8):
            raise ValueError("invalid num_warps")
        if not 1 <= self.num_stages <= 4:
            raise ValueError("num_stages must be in [1,4]")


@dataclass(frozen=True)
class TokenPermutation:
    sorted_x: torch.Tensor
    expert_ids: torch.Tensor
    source_tokens: torch.Tensor
    source_slots: torch.Tensor
    row_weights: torch.Tensor
    tokens: int
    top_k: int


@dataclass(frozen=True)
class GroupedTiles:
    tile_expert: torch.Tensor
    tile_rows: torch.Tensor
    expert_offsets: torch.Tensor
    max_tiles: int


def permute_tokens(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> TokenPermutation:
    """Sort routes by expert while retaining enough metadata to invert it."""
    tokens, top_k = topk_ids.shape
    order = torch.argsort(topk_ids.flatten(), stable=True)
    source_tokens = torch.div(order, top_k, rounding_mode="floor")
    source_slots = order.remainder(top_k)
    return TokenPermutation(
        sorted_x=x[source_tokens],
        expert_ids=topk_ids.flatten()[order],
        source_tokens=source_tokens,
        source_slots=source_slots,
        row_weights=topk_weights.flatten()[order],
        tokens=tokens,
        top_k=top_k,
    )


def build_grouped_tiles(expert_ids: torch.Tensor, num_experts: int, block_m: int) -> GroupedTiles:
    """Build fixed-upper-bound launch metadata entirely on the device.

    `expert_ids` must be nondecreasing, as produced by `permute_tokens`; counts
    alone cannot describe unsorted rows because each expert owns one segment.

    At most sum_e ceil(count_e/BM) <= routes + E tiles exist. Invalid tail tiles
    carry expert==E and return immediately in the kernel. This avoids `.item()`
    and a host-dependent grid, at the cost of some no-op CTAs.
    """
    routes = expert_ids.numel()
    counts = torch.bincount(expert_ids, minlength=num_experts)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    tiles_per_expert = torch.div(counts + block_m - 1, block_m, rounding_mode="floor")
    tile_ends = tiles_per_expert.cumsum(0)
    max_tiles = routes + num_experts
    tile_ids = torch.arange(max_tiles, device=expert_ids.device)
    tile_expert = torch.searchsorted(tile_ends, tile_ids, right=True)
    valid = tile_expert < num_experts
    safe_expert = tile_expert.clamp_max(num_experts - 1)
    tile_begins = torch.cat((tile_ends.new_zeros(1), tile_ends[:-1]))
    within = tile_ids - tile_begins[safe_expert]
    rows = offsets[safe_expert] + within * block_m
    rows = torch.where(valid, rows, torch.zeros_like(rows))
    return GroupedTiles(tile_expert.to(torch.int32), rows, offsets, max_tiles)


def grouped_linear_reference(
    sorted_x: torch.Tensor,
    weight: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty((sorted_x.shape[0], weight.shape[1]), device=sorted_x.device, dtype=sorted_x.dtype)
    for expert in range(weight.shape[0]):
        rows = torch.nonzero(expert_ids == expert, as_tuple=False).flatten()
        if rows.numel():
            out[rows] = F.linear(sorted_x[rows].float(), weight[expert].float()).to(sorted_x.dtype)
    return out


if triton is not None:
    @triton.jit
    def _grouped_gemm_kernel(
        x_ptr, w_ptr, y_ptr, tile_expert_ptr, tile_rows_ptr, expert_offsets_ptr,
        stride_xm, stride_wn, stride_we,
        stride_ym,
        K, N,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        tile_id = pid // num_n_tiles
        pid_n = pid % num_n_tiles
        expert = tl.load(tile_expert_ptr + tile_id)
        if expert >= NUM_EXPERTS:
            return
        row_start = tl.load(tile_rows_ptr + tile_id)
        expert_end = tl.load(expert_offsets_ptr + expert + 1)
        offs_m = row_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < expert_end
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_pos = k_start + offs_k
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_pos[None, :],
                mask=mask_m[:, None] & (k_pos < K)[None, :], other=0.0,
            )
            w = tl.load(
                w_ptr + expert * stride_we + offs_n[:, None] * stride_wn + k_pos[None, :],
                mask=mask_n[:, None] & (k_pos < K)[None, :], other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def grouped_linear_triton(
    sorted_x: torch.Tensor,
    weight: torch.Tensor,
    expert_ids: torch.Tensor,
    config: GroupedGemmConfig,
) -> torch.Tensor:
    if triton is None:
        raise ImportError("grouped Triton GEMM requires triton")
    if not sorted_x.is_cuda or sorted_x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("grouped Triton GEMM requires CUDA FP16/BF16 input")
    if sorted_x.ndim != 2 or weight.ndim != 3 or not sorted_x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("expected contiguous sorted_x[T,K] and weight[E,N,K]")
    if expert_ids.ndim != 1 or expert_ids.shape[0] != sorted_x.shape[0]:
        raise ValueError("expert_ids must label every sorted row")
    if sorted_x.shape[1] != weight.shape[2]:
        raise ValueError("K dimensions do not match")
    config.validate()
    num_experts, n, k = weight.shape
    out = torch.empty((sorted_x.shape[0], n), dtype=sorted_x.dtype, device=sorted_x.device)
    tiles = build_grouped_tiles(expert_ids, num_experts, config.block_m)
    grid = (tiles.max_tiles * triton.cdiv(n, config.block_n),)
    _grouped_gemm_kernel[grid](
        sorted_x, weight, out, tiles.tile_expert, tiles.tile_rows, tiles.expert_offsets,
        sorted_x.stride(0), weight.stride(1), weight.stride(0), out.stride(0),
        k, n,
        NUM_EXPERTS=num_experts,
        BLOCK_M=config.block_m, BLOCK_N=config.block_n, BLOCK_K=config.block_k,
        num_warps=config.num_warps, num_stages=config.num_stages,
    )
    return out


def unpermute_tokens(
    sorted_y: torch.Tensor,
    permutation: TokenPermutation,
    *,
    deterministic: bool = True,
) -> torch.Tensor:
    """Invert routing and combine top-k outputs.

    The deterministic path materializes [T,K,H]. The low-memory path uses
    index_add and may vary reduction order; the choice is explicit.
    """
    if deterministic:
        by_slot = sorted_y.new_zeros((permutation.tokens, permutation.top_k, sorted_y.shape[1]))
        by_slot[permutation.source_tokens, permutation.source_slots] = sorted_y
        weight_by_slot = by_slot.new_zeros((permutation.tokens, permutation.top_k))
        weight_by_slot[permutation.source_tokens, permutation.source_slots] = permutation.row_weights
        return (by_slot.float() * weight_by_slot.float().unsqueeze(-1)).sum(dim=1).to(sorted_y.dtype)
    out = sorted_y.new_zeros((permutation.tokens, sorted_y.shape[1]))
    weighted = sorted_y * permutation.row_weights.to(sorted_y.dtype).unsqueeze(-1)
    out.index_add_(0, permutation.source_tokens, weighted)
    return out


def flat_grouped_ffn(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    *,
    backend: str,
    config: GroupedGemmConfig,
) -> torch.Tensor:
    """Compute one already-materialized route per row; used by EP and local MoE."""
    if backend == "reference":
        out = torch.empty_like(x)
        for expert in range(w1.shape[0]):
            rows = torch.nonzero(expert_ids == expert, as_tuple=False).flatten()
            if rows.numel():
                out[rows] = expert_swiglu(
                    x[rows].float(), w1[expert].float(), w2[expert].float(), w3[expert].float()
                ).to(x.dtype)
        return out
    gate = grouped_linear_triton(x, w1, expert_ids, config)
    up = grouped_linear_triton(x, w3, expert_ids, config)
    hidden = F.silu(gate.float()) * up.float()
    hidden = hidden.to(x.dtype)
    return grouped_linear_triton(hidden, w2, expert_ids, config)
