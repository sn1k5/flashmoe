"""Optional native extension builder.

FLASHMOE_BUILD_CUDA=1 pip install -e . --no-build-isolation
CuTe is built separately because its CUTLASS include root is user-provided.
"""
from __future__ import annotations

import os
from setuptools import setup

kwargs = {}
if os.environ.get("FLASHMOE_BUILD_CUDA") == "1":
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    kwargs.update(
        ext_modules=[
            CUDAExtension(
                name="flashmoe_cuda",
                sources=[
                    "csrc/cuda/attention_ext.cpp",
                    "csrc/cuda/attention_baseline.cu",
                    "csrc/ptx/mma_microkernel.cu",
                ],
                extra_compile_args={
                    "cxx": ["-O3", "-std=c++17"],
                    "nvcc": ["-O3", "-std=c++17", "--expt-relaxed-constexpr"],
                },
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )

setup(**kwargs)
