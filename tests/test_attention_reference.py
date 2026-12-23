import pytest

torch = pytest.importorskip("torch")
from flashmoe.attention import attention_reference, flash_attention_varlen, online_attention_reference


def test_online_matches_materialized_with_gqa():
    torch.manual_seed(1)
    q = torch.randn(2, 4, 5, 16) / 4
    k = torch.randn(2, 2, 5, 16) / 4
    v = torch.randn(2, 2, 5, 16)
    expected = attention_reference(q, k, v, causal=True)
    actual = online_attention_reference(q, k, v, block_n=3, causal=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_incremental_causal_alignment():
    torch.manual_seed(2)
    q = torch.randn(1, 2, 2, 16)
    k = torch.randn(1, 1, 7, 16)
    v = torch.randn(1, 1, 7, 16)
    expected = attention_reference(q, k, v, causal=True)
    actual = online_attention_reference(q, k, v, block_n=2, causal=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_varlen_matches_per_sequence_dense():
    torch.manual_seed(3)
    lengths_q = [1, 4, 2]
    lengths_k = [3, 4, 6]
    h, d = 2, 16
    q = torch.randn(sum(lengths_q), h, d)
    k = torch.randn(sum(lengths_k), h, d)
    v = torch.randn(sum(lengths_k), h, d)
    cu_q = torch.tensor([0, 1, 5, 7], dtype=torch.int32)
    cu_k = torch.tensor([0, 3, 7, 13], dtype=torch.int32)
    packed = flash_attention_varlen(
        q, k, v, cu_q, cu_k, 4, 6, backend="reference", validate_metadata=True
    )
    expected = []
    for i in range(len(lengths_q)):
        q0, q1 = int(cu_q[i]), int(cu_q[i + 1])
        k0, k1 = int(cu_k[i]), int(cu_k[i + 1])
        out = attention_reference(
            q[q0:q1].transpose(0, 1).unsqueeze(0),
            k[k0:k1].transpose(0, 1).unsqueeze(0),
            v[k0:k1].transpose(0, 1).unsqueeze(0),
            causal=True,
        )
        expected.append(out[0].transpose(0, 1))
    torch.testing.assert_close(packed, torch.cat(expected), atol=1e-5, rtol=1e-5)


def test_fully_masked_rows_are_zero():
    # Right-aligned causal mask leaves the first query with no visible key.
    q = torch.randn(1, 1, 3, 16)
    k = torch.randn(1, 1, 2, 16)
    v = torch.randn(1, 1, 2, 16)
    out = online_attention_reference(q, k, v, block_n=1, causal=True)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[0, 0, 0]) == 0
