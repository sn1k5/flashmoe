# 00｜学习地图与文档—代码契约

## 推荐阅读顺序

1. `01_inference_contract.md`：先定义“正确且能接入”的含义。
2. `02_numerics.md`：稳定 softmax、累加精度、容差和异常输入。
3. `03_gpu_primitives.md`：HBM/SMEM/register、warp、occupancy、roofline。
4. `04_flashattention_progression.md`：Attention L0→L4。
5. `05_cuda_ptx.md`：从 CUDA C++ 到 SASS/PTX 微内核。
6. `06_cute.md`：用 CuTe 表达 layout、copy、MMA，而非重新发明语法。
7. `07_moe_progression.md`：MoE L0→L4。
8. `08_expert_parallel.md`：EP 通信、容量、拓扑与重叠。
9. `09_integration.md`：Python/C++ 边界、stream、graph、缓存和框架适配。
10. `10_benchmarking.md` 与 `11_testing.md`：建立可复现证据。
11. `12_attention_internals.md`：Attention 手算、地址推导、Triton 状态机与故障定位。
12. `13_cuda_ptx_cute_internals.md`：CUDA 同步、MMA fragment、异步流水和 CuTe 布局。
13. `14_moe_ep_internals.md`：路由、permute、tile metadata、EP buffer 与通信推导。
14. `15_inference_performance_lab.md`：生命周期、Graph、custom op、性能证据和综合项目。

其中 12–15 是深度手册。快速了解路线可先读 00–11；逐行理解源码、动手修改 kernel 或做性能实验时，应继续读对应的深度手册。

## 权威映射表

| 文档 | 代码 | 测试/实验 |
|---|---|---|
| 01 推理契约 | `src/flashmoe/contracts.py`, `attention/api.py`, `moe/api.py` | `tests/test_contracts.py` |
| 02 数值 | `attention/reference.py`, `moe/router.py` | `tests/test_attention_reference.py`, `tests/test_router.py` |
| 04 FA 渐进 | `attention/reference.py`, `attention/triton_kernels.py` | `tests/test_attention_triton.py`, `benchmarks/bench_attention.py` |
| 05 CUDA/PTX | `csrc/cuda/attention_baseline.cu`, `csrc/ptx/mma_microkernel.cu` | `tests/test_cuda_extension.py` |
| 06 CuTe | `csrc/cute/cute_gemm.cu` | `nvcc` 手动编译命令见 06/13 章 |
| 07 MoE 渐进 | `moe/reference.py`, `moe/grouped.py`, `moe/runtime.py` | `tests/test_moe_reference.py`, `tests/test_moe_triton.py` |
| 08 专家并行 | `moe/expert_parallel.py` | `tests/test_expert_parallel.py` |
| 09 接入 | `integration/`, `csrc/cuda/attention_ext.cpp` | `examples/cuda_graph.py` |
| 10 性能 | `benchmarks/common.py`, 两个 bench 脚本 | 输出 JSON，不含预填性能结论 |
| 11 测试 | `tests/`, `tools/check_repository.py` | `ci/github-actions-cpu.yml` CI 模板 |
| 12 Attention 深度 | `attention/reference.py`, `attention/triton_kernels.py`, `attention/api.py` | `tools/validate_triton_interpreter.py`, Attention 两组测试 |
| 13 CUDA/PTX/CuTe 深度 | `csrc/cuda/attention_baseline.cu`, `csrc/ptx/mma_microkernel.cu`, `csrc/cute/cute_gemm.cu` | `tests/test_cuda_extension.py`, CuTe 可执行示例 |
| 14 MoE/EP 深度 | `moe/router.py`, `moe/grouped.py`, `moe/expert_parallel.py` | `tests/test_moe_reference.py`, `tests/test_expert_parallel.py` |
| 15 推理与性能深度 | `integration/runtime.py`, `examples/`, `benchmarks/` | Graph 示例、两个 bench 脚本、综合项目 |

## 阶段不是线性替代关系

高阶段不一定在所有 shape 上优于低阶段。短序列 decode 可能更关心 launch 和 KV 读取，长序列 prefill 更关心 tensor core 利用率；小专家可能让 grouped GEMM 的 padding 抵消收益。仓库保留所有阶段，是为了能用测量选择，而不是默认“越复杂越好”。

## 每个优化阶段必须回答的六个问题

1. **不变量**：输入输出语义是否不变？
2. **改变量**：减少了什么流量、同步、launch 或无效计算？
3. **新增约束**：shape、dtype、硬件、对齐、内存、确定性？
4. **失败模式**：NaN、越界、拥塞、负载倾斜、graph capture 失败？
5. **证据**：哪个测试与 benchmark 支持结论？
6. **回退**：不满足契约时如何明确报错或回退参考实现？

## 代码风格约定

- 公共函数先检查契约，再进入 kernel；热路径不做隐式 `.item()`/`.cpu()`。
- Python 层负责语义与元数据，kernel 层只接受已验证的 stride、指针和标量。
- 不以 `try/except` 静默吞掉 kernel 错误；`auto` 只根据能力选择，不根据异常伪装成功。
- 参考实现优先一行对应一个公式；优化实现优先显式命名 `offs_m`、`running_max` 等物理含义。
- 文档中的每个阶段编号必须能在代码或测试中找到同名标识。
