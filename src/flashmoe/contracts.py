"""Shared validation for public APIs.

Validation belongs at the Python/framework boundary. Kernels receive a smaller,
already checked contract and therefore do not need defensive host-side logic.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AttentionConfig:
    """Static launch configuration; safe to reuse during CUDA graph capture."""

    block_m: int = 64
    block_n: int = 64
    num_warps: int = 4
    num_stages: int = 2

    def validate(self, head_dim: int) -> None:
        if self.block_m < 16 or self.block_n < 16:
            raise ValueError("Triton dot tiles must be at least 16x16")
        if self.block_m > 128 or self.block_n > 128:
            raise ValueError("Teaching configs limit block_m/block_n to 128")
        if self.num_warps not in (1, 2, 4, 8):
            raise ValueError("num_warps must be one of 1, 2, 4, 8")
        if self.num_stages < 1 or self.num_stages > 4:
            raise ValueError("num_stages must be in [1, 4]")
        if head_dim < 16 or head_dim > 256:
            raise ValueError("Triton attention supports head_dim in [16, 256]")


def _check_tensor(name: str, x: torch.Tensor, ndim: int) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {tuple(x.shape)}")


def check_qkv_dense(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, require_contiguous: bool
) -> None:
    _check_tensor("q", q, 4)
    _check_tensor("k", k, 4)
    _check_tensor("v", v, 4)
    if not (q.device == k.device == v.device):
        raise ValueError("q, k and v must be on the same device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("q/k/v must be float16, bfloat16 or float32")
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError("q, k and v must have the same dtype")
    b, hq, sq, d = q.shape
    bk, hk, sk, dk = k.shape
    bv, hv, sv, dv = v.shape
    if b != bk or b != bv or sk != sv or d != dk or d != dv:
        raise ValueError("incompatible BSHD q/k/v shapes")
    if hq != hv or hk != hv or hq % hk != 0:
        raise ValueError("q_heads must be divisible by a shared kv_heads")
    if min(b, hq, hk, sq, sk, d) <= 0:
        raise ValueError("empty dense attention dimensions are not supported")
    if require_contiguous and not all(x.is_contiguous() for x in (q, k, v)):
        raise ValueError("optimized attention requires contiguous q/k/v; no hidden copies")


def check_cu_seqlens(
    cu: torch.Tensor, total: int, name: str, device: torch.device, *, validate_host: bool
) -> None:
    _check_tensor(name, cu, 1)
    if cu.dtype != torch.int32:
        raise TypeError(f"{name} must be int32")
    if cu.device != device:
        raise ValueError(f"{name} must be on the same device as q/k/v")
    if cu.numel() < 2:
        raise ValueError(f"{name} must contain at least [0, total]")
    # These two host checks intentionally live only in the reference/eager entry.
    # Optimized code uses validate_metadata=False by default after metadata is
    # constructed by a trusted model runner, avoiding a device synchronization.
    if validate_host:
        values = cu.tolist()
        if values[0] != 0 or values[-1] != total:
            raise ValueError(f"{name} must start at 0 and end at {total}")
        if any(b < a for a, b in zip(values, values[1:], strict=False)):
            raise ValueError(f"{name} must be monotonically nondecreasing")


def check_qkv_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    *,
    require_contiguous: bool,
    validate_metadata: bool,
) -> None:
    _check_tensor("q", q, 3)
    _check_tensor("k", k, 3)
    _check_tensor("v", v, 3)
    if not (q.device == k.device == v.device):
        raise ValueError("q, k and v must be on the same device")
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError("q, k and v must have the same dtype")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("q/k/v must be float16, bfloat16 or float32")
    tq, hq, d = q.shape
    tk, hk, dk = k.shape
    tv, hv, dv = v.shape
    if tk != tv or hk != hv or d != dk or d != dv or hq % hk != 0:
        raise ValueError("incompatible THD q/k/v shapes or GQA head counts")
    if min(hq, hk, d) <= 0:
        raise ValueError("head counts and head_dim must be positive")
    if require_contiguous and not all(x.is_contiguous() for x in (q, k, v)):
        raise ValueError("optimized attention requires contiguous q/k/v; no hidden copies")
    check_cu_seqlens(cu_q, tq, "cu_seqlens_q", q.device, validate_host=validate_metadata)
    check_cu_seqlens(cu_k, tk, "cu_seqlens_k", q.device, validate_host=validate_metadata)
    if cu_q.numel() != cu_k.numel():
        raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same batch")


def validate_varlen_metadata_host(
    q: torch.Tensor,
    k: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
) -> None:
    """Optional, synchronizing validation for tests and untrusted inputs."""
    if max_q <= 0 or max_k <= 0:
        raise ValueError("max_seqlen_q/k must be positive")
    for cu, total, maximum, name in (
        (cu_q, q.shape[0], max_q, "cu_seqlens_q"),
        (cu_k, k.shape[0], max_k, "cu_seqlens_k"),
    ):
        values = cu.tolist()
        if values[0] != 0 or values[-1] != total:
            raise ValueError(f"{name} has invalid endpoints")
        if any(b < a for a, b in zip(values, values[1:], strict=False)):
            raise ValueError(f"{name} must be monotonically nondecreasing")
        if any(b - a > maximum for a, b in zip(values, values[1:], strict=False)):
            raise ValueError(f"{name} exceeds its declared maximum sequence length")
