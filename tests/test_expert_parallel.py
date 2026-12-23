import os
import tempfile
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.distributed
import torch.distributed as dist
import torch.multiprocessing as mp

from flashmoe.moe import moe_reference
from flashmoe.moe.expert_parallel import ExpertParallelSwiGLU


def worker(rank, world_size, init_file):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(40)
        t, e, h, i = 3, 4, 8, 12
        x = torch.randn(t, h)
        ids = torch.tensor([[0, 3], [1, 1], [2, 3]])
        weights = torch.rand(t, 2)
        full1 = torch.randn(e, i, h) * 0.04
        full2 = torch.randn(e, h, i) * 0.04
        full3 = torch.randn(e, i, h) * 0.04
        module = ExpertParallelSwiGLU(
            e, h, i, process_group=dist.group.WORLD, backend="reference", dtype=torch.float32,
        )
        local = e // world_size
        with torch.no_grad():
            module.w1.copy_(full1[rank * local:(rank + 1) * local])
            module.w2.copy_(full2[rank * local:(rank + 1) * local])
            module.w3.copy_(full3[rank * local:(rank + 1) * local])
        actual = module(x, ids, weights)
        expected = moe_reference(x, ids, weights, full1, full2, full3)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    finally:
        dist.destroy_process_group()


def test_two_process_expert_parallel():
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "rendezvous")
        mp.spawn(worker, args=(2, path), nprocs=2, join=True)
