# FlashMoE Lab

一套面向教学的 **FlashAttention + MoE 渐进式 GPU Kernel 仓库**。每一级都保留可运行参考、统一输入输出、正确性测试和对应文档；重点不是用宏把代码藏起来，而是把每次优化改变的 tiling、内存流量、并行方式与工程约束讲清楚。

> 当前定位：教学与实验代码，不冒充已经针对所有 GPU 完成生产调优。Triton 路径提供完整功能；CUDA/PTX 与 CuTe 路径揭示底层实现细节。性能数字必须由读者用仓库脚本在自己的硬件上生成。

## 学习路线

| 阶段 | FlashAttention | MoE | 核心问题 |
|---|---|---|---|
| L0 | 显式注意力矩阵、在线 softmax 参考 | 单专家循环、稳定 top-k 路由 | 数学与数值是否正确？ |
| L1 | Triton online softmax，不物化 S×S | 向量化专家计算 | 如何减少 HBM 往返？ |
| L2 | GQA/MQA、varlen、静态 launch 配置 | permute → grouped GEMM → unpermute | 如何变成推理框架可调用的算子？ |
| L3 | CUDA occupancy、异步拷贝、mma/ldmatrix PTX | 容量、对齐、负载均衡、确定性 | 性能为何变化，代价是什么？ |
| L4 | CUTLASS/CuTe layout、TiledMMA、流水线 | EP All-to-All、重叠与拓扑 | 如何走向高性能与分布式？ |

## 目录与文档一一对应

- `src/flashmoe/attention/reference.py` ↔ `docs/04_flashattention_progression.md`
- `src/flashmoe/attention/triton_kernels.py` ↔ `docs/04_flashattention_progression.md`
- `csrc/cuda/`、`csrc/ptx/` ↔ `docs/05_cuda_ptx.md`
- `csrc/cute/` ↔ `docs/06_cute.md`
- `src/flashmoe/moe/` ↔ `docs/07_moe_progression.md`
- `src/flashmoe/moe/expert_parallel.py` ↔ `docs/08_expert_parallel.md`
- `src/flashmoe/contracts.py`、`src/flashmoe/integration/` ↔ `docs/01_inference_contract.md`、`docs/09_integration.md`
- `benchmarks/`、`tests/` ↔ `docs/10_benchmarking.md`、`docs/11_testing.md`
- Attention 逐行与手算手册：`docs/12_attention_internals.md`
- CUDA/PTX/CuTe 底层手册：`docs/13_cuda_ptx_cute_internals.md`
- MoE/EP 路由、分组和通信手册：`docs/14_moe_ep_internals.md`
- 推理集成、Graph 与性能实验手册：`docs/15_inference_performance_lab.md`
- 所有文件与章节的权威映射见 `docs/00_learning_map.md`。

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
# CUDA 环境再安装匹配 PyTorch 版本的 triton；扩展编译是可选步骤。
pytest -q
python tools/check_documentation.py
python examples/tour_attention.py
python examples/tour_moe.py
```

GPU 正确性与基准（本次实际验证范围见 `VALIDATION.md`）：

```bash
pytest -q -m cuda
python benchmarks/bench_attention.py --backend all --dtype float16
python benchmarks/bench_moe.py --backend all
# 可选原生扩展，需要 nvcc 与 CUDA 版 PyTorch。
FLASHMOE_BUILD_CUDA=1 pip install -e '.[cuda]' --no-build-isolation
```

## 支持的清晰边界

- Attention 公共 API：dense BSHD 与 varlen THD，causal/non-causal，GQA/MQA，FP16/BF16/FP32 参考路径，FP16/BF16 Triton 主路径，可选返回 LSE。
- Triton 内核不分配全局 S×S 分数矩阵；以 FP32 保存 running max、normalizer 和 accumulator。
- MoE：top-k、SwiGLU、分组线性层、无丢弃模式、固定容量/丢弃参考模式、确定性合并选项、EP dispatch/combine。
- CUDA/PTX 与 CuTe 示例采用明确的小形状契约来暴露底层概念，不把微内核实验伪装成全功能后端。
- 当前无 NVIDIA GPU 的环境只能执行 CPU 测试与源码静态检查；GPU 测试结果应记录在生成的 benchmark JSON，而不是写死在文档中。

## 阅读原则

1. 先跑参考实现，再看优化实现；任何优化都必须通过相同测试。
2. 每次只改变一个主要因素，并同时记录正确性、延迟、显存、算术强度与额外约束。
3. 区分“算法必需计算”“padding/路由造成的额外计算”“通信与同步”。
4. 区分 kernel 延迟和端到端延迟；分布式 MoE 尤其不能把通信藏在计时之外。
5. 先建立 correctness contract，再调 tile；不要从某个 shape 的偶然高吞吐反推通用结论。
