import pytest

torch = pytest.importorskip("torch")
from flashmoe import AttentionConfig, flash_attention


def test_gqa_contract_error():
    q = torch.randn(1, 3, 2, 16)
    k = torch.randn(1, 2, 2, 16)
    v = torch.randn_like(k)
    with pytest.raises(ValueError, match="divisible"):
        flash_attention(q, k, v, backend="reference")


def test_triton_config_validation():
    with pytest.raises(ValueError):
        AttentionConfig(block_m=8).validate(64)
