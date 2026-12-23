# 10｜基准方法：让每次优化都有可复现证据

## 1. 计时单位与同步

CUDA kernel 异步执行，直接用 host `time.perf_counter()` 但不同步只会测到排队时间。`benchmarks/common.py` 使用 CUDA Events，先 warm-up，再测多次取统计。每次迭代可运行多个 launch，但必须说明是否包含输出分配、metadata 构造和通信。

## 2. 必备元数据

输出 JSON 包含：

- PyTorch/CUDA/Triton 版本、GPU 名称与 capability；
- dtype、全部 shape、causal、GQA；
- tile/warps/stages；
- warm-up、repeat、seed；
- 与 reference 的最大绝对/相对误差；
- median/mean/min/max latency。

仓库不预填加速比。`speedup` 只能由同一次运行、同一输入、同一计时边界的两个结果计算。

## 3. Attention 实验矩阵

至少区分：

- prefill：Sq=Sk 较长，causal/non-causal；
- 增量 prefill：Sk>Sq；
- varlen：短长混合，max 很大但多数很短；
- MHA/GQA/MQA；
- head_dim 64/128 与不同 dtype。

理论上可估算 attention 两个 GEMM 的 FLOPs，但 causal mask、padding、GQA 与 kernel 实现会让有效吞吐不同。不要把按稠密全矩阵计算的 FLOPs 当成真实执行 FLOPs。

## 4. MoE 实验矩阵

- tokens、hidden、intermediate、E、K；
- 均匀路由与高度倾斜路由；
- reference/vectorized/grouped；
- deterministic 开关；
- EP 时要包含 dispatch/combine，并报告 capacity 和 drop rate。

Grouped GEMM 的有效 FLOPs 可按实际 route 数计算，padding FLOPs 另列。若分母使用实际数学 FLOPs，而实现算了大量 padding，吞吐可能仍看似不错，因此还要报告延迟。

## 5. 常见陷阱

1. 第一次 Triton JIT 被算进延迟；
2. reference 与 optimized 使用不同 scale 或 renormalize；
3. 只测最快 shape，不覆盖短序列与空专家；
4. 用 `cuda.synchronize` 包住每个小操作，放大 host 开销；
5. MoE 不计 permute/unpermute 或 EP 不计通信；
6. benchmark 输出未验证正确性；
7. 从单次最小延迟宣称稳定提升，不看方差和热状态。

## 6. Profile 的顺序

先正确性，再端到端时间线，再单 kernel Nsight Compute。若 host gap 占主导，优化 MMA 没意义；若 EP 在 collective 等待，优化 grouped tile 也不一定改善尾延迟。
