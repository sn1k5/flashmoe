import pytest

torch = pytest.importorskip("torch")
from flashmoe.moe import apply_expert_capacity, routing_statistics, switch_auxiliary_loss, topk_router


def test_topk_router_renormalization_and_aux_loss():
    logits = torch.tensor([[1., 2., 3.], [0., 0., 0.]])
    route = topk_router(logits, 2, renormalize=True)
    torch.testing.assert_close(route.topk_weights.sum(-1), torch.ones(2))
    assert route.topk_ids.shape == (2, 2)
    assert torch.isfinite(switch_auxiliary_loss(route.probabilities, route.topk_ids))


def test_capacity_is_explicit_and_deterministic():
    ids = torch.tensor([[0, 1], [0, 1], [0, 2]])
    weights = torch.ones_like(ids, dtype=torch.float32)
    _, new_weights, dropped = apply_expert_capacity(ids, weights, capacity=2)
    assert dropped[:, 0].sum() == 1  # Expert zero receives three routes.
    assert dropped[:, 1].sum() == 0
    assert new_weights.sum() == weights.sum() - 1
    stats = routing_statistics(ids, 3)
    assert stats["expert_counts"].tolist() == [3, 2, 1]
