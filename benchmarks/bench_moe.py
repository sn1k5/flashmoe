import argparse

import torch

from common import cuda_latency_ms, environment_metadata, error_stats, save_json
from flashmoe.moe import GroupedGemmConfig, moe_reference, moe_swiglu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="all", choices=["all", "reference", "vectorized", "triton"])
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--skewed", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", default="benchmark_results/moe.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    torch.manual_seed(1234)
    dtype = torch.float16
    x = torch.randn(args.tokens, args.hidden, device="cuda", dtype=dtype)
    w1 = torch.randn(args.experts, args.intermediate, args.hidden, device="cuda", dtype=dtype) * 0.02
    w2 = torch.randn(args.experts, args.hidden, args.intermediate, device="cuda", dtype=dtype) * 0.02
    w3 = torch.randn(args.experts, args.intermediate, args.hidden, device="cuda", dtype=dtype) * 0.02
    if args.skewed:
        ids = torch.zeros(args.tokens, args.top_k, device="cuda", dtype=torch.long)
        if args.top_k > 1:
            ids[:, 1:] = torch.randint(0, args.experts, (args.tokens, args.top_k - 1), device="cuda")
    else:
        ids = torch.randint(0, args.experts, (args.tokens, args.top_k), device="cuda")
    weights = torch.rand(args.tokens, args.top_k, device="cuda", dtype=dtype)
    weights = weights / weights.sum(-1, keepdim=True)
    cfg = GroupedGemmConfig()
    ref = moe_reference(x, ids, weights, w1, w2, w3)
    counts = torch.bincount(ids.flatten(), minlength=args.experts)
    backends = ["reference", "vectorized", "triton"] if args.backend == "all" else [args.backend]
    result = {
        "environment": environment_metadata(),
        "shape": vars(args),
        "expert_counts": counts.cpu().tolist(),
        "timing_includes_permutation_and_output_allocation": True,
        "results": {},
    }
    for backend in backends:
        def fn(backend=backend):
            return moe_swiglu(x, ids, weights, w1, w2, w3, backend=backend, config=cfg)
        out = fn()
        result["results"][backend] = {
            **cuda_latency_ms(fn, warmup=args.warmup, repeats=args.repeats),
            **error_stats(out, ref),
        }
        print(backend, result["results"][backend])
    save_json(args.output, result)


if __name__ == "__main__":
    main()
