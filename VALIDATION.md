# 本次交付验证记录

验证日期：2026-12-22；2026-12-23 增加文档扩充复核。该文件只记录本次真实执行结果，不代表其他硬件或软件栈上的结论。

## 2026-12-23 文档扩充复核

扩充前基线：12 个 Markdown 文档、937 行、27,533 个字符。

扩充后：16 个 Markdown 文档、5,462 行、90,070 个字符；字符数为基线 3.27 倍，行数为基线 5.83 倍，非空白字符数为基线 3.15 倍。新增 12–15 章四本深度手册，覆盖手算、源码坐标、tile metadata、EP 通信、Graph 和性能实验。

```text
python tools/check_documentation.py
Documentation expansion OK
Long-paragraph duplication check: OK

python tools/check_repository.py
Repository structure OK: 26 required artifacts

ruff check src tests benchmarks examples tools
All checks passed!

pytest -q -m "not cuda"
12 passed, 3 skipped

TRITON_INTERPRET=1 python tools/validate_triton_interpreter.py
Attention and sorted grouped GEMM match references
```

## 已执行

环境：Linux，Python 3.12.11，PyTorch 2.16.0+cpu，Triton 3.9.0，无可用 NVIDIA CUDA 设备，无 `nvcc`。

```text
ruff check src tests benchmarks examples tools
All checks passed!

pytest -q -m "not cuda"
12 passed, 3 skipped

python -m compileall -q src tests benchmarks examples
通过

python tools/check_repository.py
Repository structure OK

TRITON_INTERPRET=1 python tools/validate_triton_interpreter.py
Attention（含 LSE）与排序后的 grouped GEMM 均通过解释器和参考实现对照；
两个 Triton 模块也已完成 3.9.0 JIT 前端导入解析。

python examples/tour_attention.py
L0 materialized 与 L0.5 online 输出一致

python examples/tour_moe.py
L0 expert loop、L1 vectorized 与公共 reference API 输出一致
```

`tests/test_expert_parallel.py` 已实际启动两个 Gloo 进程，并将固定形状 EP dispatch/local compute/combine 与单进程四专家参考结果对照，包含在非均匀路由测试中。

## 测试过程中发现并修复的问题

确定性 MoE unpermute 曾将排序后的 `row_weights` 直接 reshape 为原 `[T,K]` 顺序，导致输出权重错位。修复为使用 `(source_token, source_slot)` 将权重写回原始 slot，并与低内存 `index_add` 路径对照。该回归测试保留在 `tests/test_moe_reference.py`。

另修复了 CUDA 显式分数 baseline 在全 mask 行上的 `-inf - (-inf)` 风险；该修改仍需要 CUDA 环境执行验证。

## 未执行，不能宣称通过

- Triton 的 **GPU JIT 编译、GPU 数值执行**、非默认 stream 和 CUDA Graph 实测；
- 原生 CUDA/PTX 扩展的 nvcc 编译、SM80+ `mma.sync` 执行；
- CuTe 示例与具体 CUTLASS/nvcc 版本的编译执行；
- NCCL 多卡与跨节点 EP；
- 所有 GPU 性能、显存和加速比测量。

仓库保留了对应测试和命令，下一步应在目标 GPU 上运行并生成 `benchmark_results/*.json`。当前没有虚构性能数字。
