"""Small, dependency-light CUDA timing and JSON reporting helpers."""
from __future__ import annotations

import json
import platform
import statistics
from pathlib import Path
from typing import Callable

import torch


def cuda_latency_ms(fn: Callable[[], None], *, warmup: int = 10, repeats: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def error_stats(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | int]:
    a = actual.float()
    e = expected.float()
    difference = (a - e).abs()
    relative = difference / e.abs().clamp_min(1e-6)
    return {
        "max_abs_error": difference.max().item() if difference.numel() else 0.0,
        "max_rel_error": relative.max().item() if relative.numel() else 0.0,
        "nonfinite_actual": int((~torch.isfinite(a)).sum().item()),
    }


def environment_metadata() -> dict:
    metadata = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        metadata.update(
            gpu=torch.cuda.get_device_name(),
            capability=list(torch.cuda.get_device_capability()),
            cuda_runtime=torch.version.cuda,
        )
    try:
        import triton
        metadata["triton"] = triton.__version__
    except ImportError:
        metadata["triton"] = None
    return metadata


def save_json(path: str | Path, payload: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
