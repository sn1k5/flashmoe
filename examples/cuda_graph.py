"""CUDA Graph capture after all Triton JIT/warm-up has completed."""
import torch
from flashmoe import AttentionConfig, flash_attention

if not torch.cuda.is_available():
    raise SystemExit("CUDA required")

torch.manual_seed(9)
q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.float16)
v = torch.randn_like(k)
config = AttentionConfig(block_m=64, block_n=64)

warmup_stream = torch.cuda.Stream()
warmup_stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(warmup_stream):
    for _ in range(3):
        expected = flash_attention(q, k, v, backend="triton", config=config)
torch.cuda.current_stream().wait_stream(warmup_stream)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    static_out = flash_attention(q, k, v, backend="triton", config=config)
graph.replay()
torch.cuda.synchronize()
torch.testing.assert_close(static_out, expected, atol=0, rtol=0)
print("Replay is bitwise equal for unchanged static inputs and config")
