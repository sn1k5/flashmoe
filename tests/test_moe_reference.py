import pytest

torch = pytest.importorskip("torch")
from flashmoe.moe import moe_reference, moe_swiglu, moe_vectorized, permute_tokens, unpermute_tokens
from flashmoe.moe.grouped import flat_grouped_ffn, GroupedGemmConfig


def case(seed=0):
    torch.manual_seed(seed)
    t, e, h, i, k = 5, 4, 8, 12, 2
    x = torch.randn(t, h)
    w1 = torch.randn(e, i, h) * 0.05
    w2 = torch.randn(e, h, i) * 0.05
    w3 = torch.randn(e, i, h) * 0.05
    ids = torch.randint(0, e, (t, k))
    weights = torch.rand(t, k)
    return x, ids, weights, w1, w2, w3


def test_vectorized_matches_expert_loop():
    args = case()
    expected = moe_reference(*args)
    actual = moe_vectorized(*args)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_permutation_roundtrip_and_reference_flat_ffn():
    x, ids, weights, w1, w2, w3 = case(2)
    permutation = permute_tokens(x, ids, weights)
    # Random values make this an inverse-permutation test, independent of GEMM.
    sorted_y = torch.randn(ids.numel(), x.shape[1])
    restored = unpermute_tokens(sorted_y, permutation, deterministic=True)
    low_memory = unpermute_tokens(sorted_y, permutation, deterministic=False)
    torch.testing.assert_close(restored, low_memory, atol=2e-5, rtol=2e-5)
    flat = flat_grouped_ffn(
        permutation.sorted_x, permutation.expert_ids, w1, w2, w3,
        backend="reference", config=GroupedGemmConfig(),
    )
    combined = unpermute_tokens(flat, permutation)
    expected = moe_reference(x, ids, weights, w1, w2, w3)
    torch.testing.assert_close(combined, expected, atol=2e-5, rtol=2e-5)


def test_public_auto_cpu_matches_reference():
    args = case(4)
    torch.testing.assert_close(moe_swiglu(*args), moe_reference(*args), atol=1e-6, rtol=1e-6)
