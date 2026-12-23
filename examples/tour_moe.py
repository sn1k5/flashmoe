import torch
from flashmoe.moe import moe_reference, moe_swiglu, moe_vectorized, topk_router

torch.manual_seed(8)
tokens, experts, hidden, intermediate = 4, 4, 8, 12
x = torch.randn(tokens, hidden)
logits = torch.randn(tokens, experts)
route = topk_router(logits, top_k=2)
w1 = torch.randn(experts, intermediate, hidden) * 0.05
w2 = torch.randn(experts, hidden, intermediate) * 0.05
w3 = torch.randn(experts, intermediate, hidden) * 0.05
reference = moe_reference(x, route.topk_ids, route.topk_weights, w1, w2, w3)
vectorized = moe_vectorized(x, route.topk_ids, route.topk_weights, w1, w2, w3)
public = moe_swiglu(x, route.topk_ids, route.topk_weights, w1, w2, w3, backend="reference")
torch.testing.assert_close(reference, vectorized, atol=2e-5, rtol=2e-5)
torch.testing.assert_close(reference, public, atol=2e-5, rtol=2e-5)
print("L0 expert loop, L1 vectorized and public API match:", tuple(reference.shape))
print("Expert ids:\n", route.topk_ids)
