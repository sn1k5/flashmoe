"""Static repository checks that do not require PyTorch or a GPU."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "docs/00_learning_map.md",
    "docs/01_inference_contract.md",
    "docs/04_flashattention_progression.md",
    "docs/05_cuda_ptx.md",
    "docs/06_cute.md",
    "docs/07_moe_progression.md",
    "docs/08_expert_parallel.md",
    "docs/09_integration.md",
    "docs/10_benchmarking.md",
    "docs/11_testing.md",
    "docs/12_attention_internals.md",
    "docs/13_cuda_ptx_cute_internals.md",
    "docs/14_moe_ep_internals.md",
    "docs/15_inference_performance_lab.md",
    "src/flashmoe/attention/reference.py",
    "src/flashmoe/attention/triton_kernels.py",
    "src/flashmoe/moe/reference.py",
    "src/flashmoe/moe/grouped.py",
    "src/flashmoe/moe/expert_parallel.py",
    "csrc/cuda/attention_baseline.cu",
    "csrc/ptx/mma_microkernel.cu",
    "csrc/cute/cute_gemm.cu",
    "tests/test_attention_reference.py",
    "tests/test_moe_reference.py",
    "tests/test_expert_parallel.py",
]


def main() -> int:
    missing = [path for path in REQUIRED if not (ROOT / path).is_file()]
    if missing:
        print("Missing required files:", *missing, sep="\n - ")
        return 1
    learning_map = (ROOT / "docs/00_learning_map.md").read_text()
    for path in REQUIRED[1:]:
        name = Path(path).name
        # The map references basenames for some tests and full paths for code.
        if path == "docs/00_learning_map.md":
            continue
        if name not in learning_map and path not in learning_map and "tests/" not in path:
            print(f"Warning: {path} is not explicitly present in the learning map")
    print(f"Repository structure OK: {len(REQUIRED)} required artifacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
