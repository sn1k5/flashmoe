"""Run with CPU tensors; the same API selects Triton on supported CUDA inputs."""
import torch
from flashmoe.attention import attention_reference, online_attention_reference

torch.manual_seed(7)
q = torch.randn(1, 4, 8, 16) / 4
k = torch.randn(1, 2, 8, 16) / 4  # GQA: two query heads share one KV head.
v = torch.randn(1, 2, 8, 16)
baseline = attention_reference(q, k, v, causal=True)
online = online_attention_reference(q, k, v, block_n=3, causal=True)
torch.testing.assert_close(online, baseline, atol=2e-5, rtol=2e-5)
print("L0 materialized and L0.5 online match:", tuple(baseline.shape))
print("Next: pytest -q -m cuda tests/test_attention_triton.py")
