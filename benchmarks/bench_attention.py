import argparse

import torch

from common import cuda_latency_ms, environment_metadata, error_stats, save_json
from flashmoe import AttentionConfig, flash_attention
from flashmoe.attention import attention_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="all", choices=["all", "reference", "online_reference", "triton"])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--seq-q", type=int, default=512)
    parser.add_argument("--seq-k", type=int, default=512)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--non-causal", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", default="benchmark_results/attention.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    torch.manual_seed(1234)
    dtype = getattr(torch, args.dtype)
    shape_q = (args.batch, args.heads, args.seq_q, args.head_dim)
    shape_k = (args.batch, args.kv_heads, args.seq_k, args.head_dim)
    q = torch.randn(shape_q, device="cuda", dtype=dtype)
    k = torch.randn(shape_k, device="cuda", dtype=dtype)
    v = torch.randn(shape_k, device="cuda", dtype=dtype)
    config = AttentionConfig()
    causal = not args.non_causal
    ref = attention_reference(q, k, v, causal=causal)
    backends = ["reference", "online_reference", "triton"] if args.backend == "all" else [args.backend]
    result = {
        "environment": environment_metadata(),
        "shape": {"q": shape_q, "k": shape_k, "causal": causal, "dtype": args.dtype},
        "config": config.__dict__,
        "timing_includes_output_allocation": True,
        "results": {},
    }
    for backend in backends:
        if backend == "triton" and dtype == torch.float32:
            continue
        def fn(backend=backend):
            return flash_attention(q, k, v, causal=causal, backend=backend, config=config)
        out = fn()
        result["results"][backend] = {
            **cuda_latency_ms(fn, warmup=args.warmup, repeats=args.repeats),
            **error_stats(out, ref),
        }
        print(backend, result["results"][backend])
    save_json(args.output, result)


if __name__ == "__main__":
    main()
