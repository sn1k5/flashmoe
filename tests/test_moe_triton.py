import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cuda
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
pytest.importorskip("triton")

from flashmoe.moe import GroupedGemmConfig, moe_reference, moe_swiglu
from flashmoe.moe.grouped import grouped_linear_reference, grouped_linear_triton


def test_grouped_linear_nondivisible_tiles():
    torch.manual_seed(20)
    x = torch.randn(19, 36, device="cuda", dtype=torch.float16)
    w = torch.randn(4, 28, 36, device="cuda", dtype=torch.float16)
    ids = torch.arange(19, device="cuda") % 4
    order = torch.argsort(ids, stable=True)
    ids = ids[order]
    x = x[order]  # grouped GEMM contract: equal expert ids form contiguous segments.
    cfg = GroupedGemmConfig(block_m=16, block_n=32, block_k=32)
    out = grouped_linear_triton(x, w, ids, cfg)
    ref = grouped_linear_reference(x, w, ids)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_grouped_moe_matches_reference():
    torch.manual_seed(21)
    t, e, h, i = 7, 4, 32, 48
    x = torch.randn(t, h, device="cuda", dtype=torch.float16)
    w1 = torch.randn(e, i, h, device="cuda", dtype=torch.float16) * 0.03
    w2 = torch.randn(e, h, i, device="cuda", dtype=torch.float16) * 0.03
    w3 = torch.randn(e, i, h, device="cuda", dtype=torch.float16) * 0.03
    ids = torch.randint(0, e, (t, 2), device="cuda")
    weights = torch.rand(t, 2, device="cuda", dtype=torch.float16)
    out = moe_swiglu(x, ids, weights, w1, w2, w3, backend="triton")
    ref = moe_reference(x, ids, weights, w1, w2, w3)
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
