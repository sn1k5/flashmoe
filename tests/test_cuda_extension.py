import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cuda
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
native = pytest.importorskip("flashmoe_cuda")


def test_cuda_online_and_naive_match():
    torch.manual_seed(30)
    q = torch.randn(1, 2, 4, 16, device="cuda")
    k = torch.randn(1, 1, 4, 16, device="cuda")
    v = torch.randn(1, 1, 4, 16, device="cuda")
    ref = __import__("flashmoe.attention", fromlist=["attention_reference"]).attention_reference(q, k, v)
    scale = 16 ** -0.5
    torch.testing.assert_close(native.fa_naive(q, k, v, scale, True), ref, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(native.fa_online(q, k, v, scale, True), ref, atol=2e-4, rtol=2e-4)


@pytest.mark.skipif(torch.cuda.get_device_capability()[0] < 8, reason="SM80+ required")
def test_ptx_mma_gemm():
    a = torch.randn(32, 32, device="cuda", dtype=torch.float16)
    b = torch.randn(16, 32, device="cuda", dtype=torch.float16)
    out = native.ptx_gemm(a, b)
    ref = a.float() @ b.float().T
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
