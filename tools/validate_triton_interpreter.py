"""CPU-only Triton semantic checks; run with TRITON_INTERPRET=1.

This checks kernel math and tile metadata through Triton's interpreter. It is
not a substitute for CUDA compilation, execution, sanitizer or performance tests.
"""
import os

import torch
import triton

from flashmoe.attention import attention_reference
from flashmoe.attention.triton_kernels import _fa_online_kernel
from flashmoe.moe.grouped import (
    _grouped_gemm_kernel,
    build_grouped_tiles,
    grouped_linear_reference,
)


def check_attention() -> None:
    torch.manual_seed(123)
    q = torch.randn(1, 2, 4, 16, dtype=torch.float16)
    k = torch.randn(1, 2, 4, 16, dtype=torch.float16)
    v = torch.randn(1, 2, 4, 16, dtype=torch.float16)
    out = torch.empty_like(q)
    lse = torch.empty(1, 2, 4, dtype=torch.float32)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    _fa_online_kernel[(1, 2)](
        q, k, v, out, lse, cu, cu, 0.25,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        num_q_heads=2, head_group=1, max_q=4,
        CAUSAL=True, HEAD_DIM=16, BLOCK_D=16, BLOCK_M=32, BLOCK_N=32,
        RETURN_LSE=True, num_warps=4, num_stages=2,
    )
    ref, ref_lse = attention_reference(q, k, v, causal=True, return_lse=True)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=2e-2)


def check_grouped_gemm() -> None:
    torch.manual_seed(124)
    unsorted_ids = torch.arange(19) % 4
    order = torch.argsort(unsorted_ids, stable=True)
    ids = unsorted_ids[order]
    x = torch.randn(19, 32, dtype=torch.float16)[order]
    w = torch.randn(4, 24, 32, dtype=torch.float16) * 0.05
    out = torch.empty(19, 24, dtype=torch.float16)
    tiles = build_grouped_tiles(ids, 4, 16)
    grid = (tiles.max_tiles * triton.cdiv(24, 32),)
    _grouped_gemm_kernel[grid](
        x, w, out, tiles.tile_expert, tiles.tile_rows, tiles.expert_offsets,
        x.stride(0), w.stride(1), w.stride(0), out.stride(0), 32, 24,
        NUM_EXPERTS=4, BLOCK_M=16, BLOCK_N=32, BLOCK_K=32,
        num_warps=4, num_stages=2,
    )
    ref = grouped_linear_reference(x, w, ids)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("Run as: TRITON_INTERPRET=1 python tools/validate_triton_interpreter.py")
    check_attention()
    check_grouped_gemm()
    print("Triton interpreter: attention and sorted grouped GEMM match references")
