import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cuda
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
pytest.importorskip("triton")

from flashmoe import AttentionConfig, flash_attention, flash_attention_varlen
from flashmoe.attention import attention_reference


def test_triton_dense_gqa():
    torch.manual_seed(10)
    q = torch.randn(2, 4, 35, 32, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 2, 35, 32, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 2, 35, 32, device="cuda", dtype=torch.float16)
    out = flash_attention(q, k, v, backend="triton", config=AttentionConfig(block_m=32, block_n=32))
    ref = attention_reference(q, k, v)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_triton_varlen_and_lse():
    torch.manual_seed(11)
    q = torch.randn(8, 2, 32, device="cuda", dtype=torch.float16)
    k = torch.randn(13, 1, 32, device="cuda", dtype=torch.float16)
    v = torch.randn(13, 1, 32, device="cuda", dtype=torch.float16)
    cu_q = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, 5, 13], dtype=torch.int32, device="cuda")
    out, lse = flash_attention_varlen(
        q, k, v, cu_q, cu_k, 5, 8, backend="triton", return_lse=True,
        config=AttentionConfig(block_m=32, block_n=32),
    )
    ref, ref_lse = flash_attention_varlen(
        q, k, v, cu_q, cu_k, 5, 8, backend="reference", return_lse=True, validate_metadata=True,
    )
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    finite = torch.isfinite(ref_lse)
    torch.testing.assert_close(lse[finite], ref_lse[finite], atol=2e-2, rtol=2e-2)


def test_current_stream_contract():
    stream = torch.cuda.Stream()
    q = torch.randn(1, 2, 16, 32, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, 16, 32, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    with torch.cuda.stream(stream):
        out = flash_attention(q, k, v, backend="triton")
        event = torch.cuda.Event()
        event.record(stream)
    event.synchronize()
    assert torch.isfinite(out).all()
