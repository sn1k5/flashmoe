# 15｜推理集成与性能工程深度手册：从单 Kernel 到可上线证据

本手册对应：

- `src/flashmoe/contracts.py`
- `src/flashmoe/integration/runtime.py`
- `src/flashmoe/moe/runtime.py`
- `examples/framework_adapter.py`
- `examples/cuda_graph.py`
- `benchmarks/common.py`
- `benchmarks/bench_attention.py`
- `benchmarks/bench_moe.py`
- `docs/10_benchmarking.md`
- `docs/11_testing.md`

一个 kernel 能否上线，不由单个 benchmark 决定。完整证据链应覆盖：

```text
语义契约
  -> 数值正确性
  -> stream 与生命周期
  -> graph/编译集成
  -> shape 与路由覆盖
  -> 性能统计
  -> 分布式尾延迟
  -> 可回退部署
```

---

## 1. 推理系统中的四层职责

### 1.1 Model runner

负责：

- 请求调度；
- prefill/decode 状态；
- KV cache 分配；
- `cu_seqlens`、`block_table` 等元数据；
- process group；
- graph capture 和 replay；
- 静态配置选择。

### 1.2 Framework adapter

负责：

- 把框架张量和元数据映射到公共 API；
- 把模型权重转换为目标布局；
- 在加载时检查能力；
- 不包含另一份注意力或 MoE 数学。

### 1.3 Public operator API

负责：

- 输入契约检查；
- backend 选择；
- 默认 scale 和 causal 语义；
- 输出与 LSE 结构；
- 明确哪些检查会同步。

### 1.4 Kernel

负责：

- 已验证契约下的高效执行；
- mask、tile 和累加；
- 不负责请求调度；
- 不负责隐式权重布局转换；
- 不通过全局同步掩盖调用错误。

把职责分开，可以让同一 kernel 被多个框架复用，也能让错误在最接近原因的层级暴露。

---

## 2. 接入前的能力审查

### 2.1 Attention 审查表

| 项目 | 必须明确的问题 |
|---|---|
| 布局 | BSHD、BHS D 变体还是 THD？是否连续？ |
| 序列 | dense、varlen、增量 prefill 还是纯 decode？ |
| KV | 连续张量还是分页 cache？ |
| Head | MHA、GQA 还是 MQA？ |
| Mask | causal、滑窗、自定义 bias？ |
| 数值 | dtype、scale、累加精度、LSE？ |
| 执行 | stream、graph、编译和动态 shape？ |
| 资源 | 输出和 workspace 由谁分配？ |

### 2.2 MoE 审查表

| 项目 | 必须明确的问题 |
|---|---|
| Router | top-k 前概率、renormalize、容量？ |
| 专家 | SwiGLU 还是其他 FFN？是否有 bias？ |
| 权重 | `[E,I,H]` 等布局、dtype、shard？ |
| 合并 | top-k 顺序、权重顺序、确定性？ |
| 并行 | EP/TP/DP group 如何组合？ |
| 通信 | 定长还是 variable split？能否丢弃？ |
| 资源 | permute、hidden、通信 buffer 生命周期？ |

如果这些问题没有答案，直接替换 kernel 往往会把语义不确定性留到线上。

---

## 3. Public API 的同步边界

### 3.1 Host 元信息检查

以下检查通常不需要读取 GPU 数据：

- `ndim`；
- shape；
- dtype；
- device；
- stride/contiguous；
- tensor 元素数量；
- Python int/float 配置。

它们适合放在公共入口。

### 3.2 Device 值检查

以下操作需要读取张量内容：

- `cu_seqlens` 是否单调；
- top-k id 是否越界；
- 实际最大序列长度；
- 实际 tile 数；
- 每 expert/route counts 决定是否溢出。

在 CUDA 上调用 `.item()`、`.tolist()` 或某些动态形状操作，可能引入同步。

### 3.3 仓库的策略

- varlen 默认信任 runner 已验证的元数据；
- `validate_metadata=True` 用于测试或不可信输入；
- grouped tile grid 使用静态上界，不读取实际 tile 数；
- EP 默认 capacity=R，无溢出检查需要；
- 自定义小 capacity 且开启检查时，明确允许同步并抛错。

这比“为了安全在所有路径读取所有值”更适合推理，也比“完全不提同步”更诚实。

---

## 4. 张量生命周期与 Workspace

### 4.1 输出所有权

当前 Python API 使用 `torch.empty_like` 分配输出，由调用者持有。

生产 custom op 需要明确：

- 每次调用是否分配新输出；
- 输出是否由 graph 静态地址管理；
- 是否允许与输入 alias；
- 是否支持 out= 形式；
- allocator 是否在 capture 中可用。

### 4.2 Attention 临时量

Triton online kernel 不创建完整 score 矩阵，但仍有：

- 输出；
- 可选 LSE；
- JIT/launch 内部资源；
- 寄存器/shared 中的 tile。

 dense API 还会构造 `cu_q/cu_k`。高集成度 runner 可以预构造并复用这些元数据，减少每层重复。

### 4.3 MoE 临时量

典型临时量包括：

```text
sorted_x       [R,H]
gate/up        [R,I] 各一份
hidden         [R,I]
sorted_y       [R,H]
by_slot        [T,K,H]（确定性路径）
tile metadata
EP send/receive buffers
```

峰值显存不是这些张量简单相加，因为 allocator 会复用部分生命周期不重叠的块；但也不能只看最终输出。

### 4.4 生命周期表

| 张量 | 产生 | 最后使用 | 可复用时机 |
|---|---|---|---|
| sorted_x | permute | 最后一次 W3 读取 | gate/up 完成后 |
| gate | grouped W1 | SiLU | hidden 产生后 |
| up | grouped W3 | 逐元素乘 | hidden 产生后 |
| hidden | activation | grouped W2 | sorted_y 完成后 |
| sorted_y | grouped W2 | unpermute | out 产生后 |
| send buffer | pack | collective 完成 | 通信 event 完成后 |

“作用域结束”与“异步 GPU 已完成”不是同一件事，尤其在多 stream 下。

---

## 5. Stream 契约的验证方法

### 5.1 一个错误用法

```python
with torch.cuda.stream(side_stream):
    out = kernel(q, k, v)
# host 立即使用 side_stream 的结果，或 default stream 直接读取
```

如果 default stream 没有等待 side_stream，可能读到未完成数据。

### 5.2 正确事件依赖

```python
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    out = kernel(q, k, v)
    event = torch.cuda.Event()
    event.record(side)
torch.cuda.current_stream().wait_event(event)
```

这里表达两类依赖：

- side stream 等输入就绪；
- 消费方等输出完成。

### 5.3 Kernel 内部应该做什么

扩展应使用：

```cpp
at::cuda::getCurrentCUDAStream()
```

并使用 device guard。

不应该：

- 固定使用默认 stream；
- 在 kernel 内调用全局 device synchronize；
- 擅自同步所有 stream；
- 假设调用者已经完成 host 同步。

### 5.4 如何测试

至少执行：

1. 在非默认 stream 生成输入；
2. 记录输入 event；
3. 在另一 stream 启动算子并正确等待；
4. 消费 stream 等待输出；
5. 多次重复并比较参考。

只调用一次很可能因为时序巧合而通过。

---

## 6. CUDA Graph 为什么要求静态配置

Graph capture 记录一系列 GPU 操作及其依赖。以下变化通常不受欢迎：

- host 根据 GPU 值重新选择分支；
- 每次调用新的 autotune 结果；
- 动态 grid 依赖 host 不可知值；
- 未完成的 JIT；
- 新 stream 未纳入 capture；
- 输入输出地址变化但未更新 graph。

### 6.1 仓库示例的顺序

`examples/cuda_graph.py` 采用：

1. side stream warm-up；
2. 当前 stream 等待 warm-up；
3. 创建 CUDAGraph；
4. capture 固定 API 调用；
5. replay；
6. 与 eager 输出比较。

### 6.2 Warm-up 的目的

- 触发 Triton JIT；
- 初始化 backend；
- 创建必要缓存；
- 让懒加载模块提前完成；
- 发现不支持 capture 的操作。

Warm-up 不是性能预热这么简单，它是 capture 正确性的前置条件。

### 6.3 Replay 的输入变化

静态输入指针可以保持不变，同时把新数据复制进去。

对 varlen 来说，即使指针不变，以下变化仍可能破坏静态假设：

- batch 数；
- total tokens；
- max_seqlen 对应的 grid；
- 输出 shape；
- tile config。

内容变化与结构变化必须区分。

---

## 7. MoE 与 Graph 的特殊问题

### 7.1 Top-k ids 是设备数据

路由结果每步变化，但理想情况下 host 不读取它。

当前 grouped 实现通过固定 R=T*K 和 tile 上界，避免根据实际专家计数决定 host grid。

### 7.2 动态排序仍然存在

`argsort` 和相关 gather 是设备操作，可以结构固定，但性能可能受数据分布影响。

Graph 固定的是执行结构，不保证每次路由的计算成本完全一致。

### 7.3 EP collective

需要确认：

- 所用通信后端是否支持 graph capture；
- process group 和通信 stream 是否固定；
- capacity 是否固定；
- 是否有 `.item()` 溢出检查；
- buffer 地址是否稳定。

不能因为本地 grouped GEMM 可 capture，就推断整个 EP 前向可 capture。

---

## 8. vLLM/SGLang 风格适配器如何落地

`examples/framework_adapter.py` 是框架无关模板。实际接入通常要补充：

### 8.1 构造层

- 从模型 config 读取 head_dim、heads、专家数；
- 选择后端；
- 固定 tile config；
- 验证 dtype；
- 保存 process group；
- 在加载时拒绝不支持功能。

### 8.2 Forward 层

- 接收 runner 已构造元数据；
- 不做隐式 `.cpu()`；
- 不做未经说明的 contiguous copy；
- 返回框架要求的 shape；
- 保留 KV cache 写入和读取顺序。

### 8.3 权重加载层

Attention 主要检查 QKV 和 output projection 的布局。

MoE 还需要：

- global expert id 到本地 shard 的映射；
- w1/w2/w3 transpose；
- TP 切分；
- EP 放置；
- dtype 转换；
- 量化 scale 的对应关系。

### 8.4 不应在 adapter 中做什么

- 再实现一份 online softmax；
- 捕获所有异常并回退；
- 在每个 token 上同步检查 expert id；
- 根据单次请求临时编译几十种 config；
- 把 graph runner 的静态约束隐藏成不可测的全局状态。

---

## 9. Paged Decode 的完整接口草案

一个较清晰的接口可能需要：

```text
q                 [num_tokens, q_heads, head_dim]
k_cache           [num_blocks, block_size, kv_heads, head_dim]
v_cache           同 k_cache
block_table       [num_seqs, max_blocks_per_seq]
seq_lens          [num_seqs]
slot_mapping      [num_tokens]
cu_seqlens_q      可选，取决于 runner
softmax_scale
causal/decode mode
split/workspace config
```

### 9.1 Cache 写入

当前 token 的 K/V 先根据 slot_mapping 写入物理槽位。

如果同一层后面立即读取这些值，必须保证：

- 写 kernel 与读 kernel 在同一 stream，或有 event；
- cache 张量生命周期覆盖整个操作；
- slot 计算使用正确的 batch/token 映射。

### 9.2 Cache 读取

对逻辑位置 n：

\[
logical\_block=n/block\_size,
\]

\[
physical\_block=block\_table[seq,logical\_block],
\]

\[
offset=n\bmod block\_size.
\]

最终地址由 cache 的物理布局决定。

### 9.3 Split-KV workspace

若每个 query/head 有 S 个分片，可能需要：

```text
partial_m   [..., S]
partial_l   [..., S]
partial_acc [..., S, head_dim]
```

归并 kernel 再产生最终 O/LSE。

这些 buffer 的 shape 和地址必须在 graph 下固定，或按预定义 bucket 管理。

---

## 10. Custom Op 与 PyTorch Dispatcher

最小 pybind 扩展适合直接调用，但更深的框架集成通常需要注册 custom op。

一个概念性 schema 可能是：

```text
flashmoe::attention_dense(
  Tensor q,
  Tensor k,
  Tensor v,
  bool causal,
  float scale
) -> Tensor
```

varlen 版本还要包含 int32 metadata 和 max_seqlen。

### 10.1 需要考虑的注册信息

- CPU/ CUDA dispatch key；
- 是否有 autograd；
- 是否原地修改；
- aliasing；
- fake/meta 实现；
- torch.compile 可见性；
- CUDA graph 行为。

### 10.2 Fake/Meta 实现的价值

它允许编译系统在不真正执行 GPU kernel 时推导：

- 输出 shape；
- dtype；
- device；
- stride 约定。

没有它，某些编译路径会把算子当作不透明 graph break。

### 10.3 ABI

原生扩展需要匹配：

- PyTorch ABI；
- Python 版本；
- CUDA toolkit/runtime；
- C++ compiler；
- 目标 GPU 架构。

部署镜像应固定这些版本，而不是在请求到来时临时编译。

---

## 11. 失败与回退策略

### 11.1 加载时失败

以下情况适合直接失败：

- dtype 不支持；
- GPU 架构不支持；
- 权重布局无法转换；
- process group 不符合均匀 EP 要求；
- 请求必需功能未实现，例如 paged decode。

尽早失败能避免在服务中途暴露。

### 11.2 请求时回退

如果允许回退，需要明确：

- 回退到哪个后端；
- 是否产生额外 copy；
- 是否改变数值；
- 是否仍满足 latency；
- 如何记录指标。

### 11.3 不建议的写法

```python
try:
    return fast_kernel(...)
except Exception:
    return reference(...)
```

它会把真正的 kernel bug、非法输入、OOM 和能力缺失混为一谈，并可能让线上性能突然下降而无人察觉。

更好的方式是按已验证能力选择，异常保留明确类型和上下文。

---

## 12. 计时边界必须画出来

同一个“MoE forward 时间”可能表示：

```text
A: 只测 grouped GEMM
B: GEMM + activation
C: permute + 完整 FFN + unpermute
D: router + C
E: D + EP dispatch/combine
F: 端到端 layer，包含调度与其他算子
```

这些结果不能混用。

### 12.1 Attention 也有同样问题

需要注明是否包含：

- Q/K/V contiguous copy；
- cu_seqlens 构造；
- 输出分配；
- LSE；
- KV cache 写入；
- split-KV 归并。

### 12.2 仓库 benchmark 的约定

`bench_attention.py` 的公共 API 计时包含输出分配。

`bench_moe.py` 的 grouped 计时包含 permutation 和输出分配，不包含 EP 分布式通信。

这些字段写入 JSON，避免后续比较时忘记边界。

---

## 13. CUDA Event 的正确使用

基本模式：

```python
start.record()
fn()
end.record()
end.synchronize()
elapsed = start.elapsed_time(end)
```

### 13.1 为什么 end.synchronize

只记录 event 不会自动等待它完成。若不等待，就读取统计或启动下一组实验，可能让测量互相重叠。

### 13.2 为什么 warm-up 后再测

首次运行可能包含：

- JIT；
- kernel/module 加载；
- allocator 扩展；
- cache 冷启动；
- autotune。

这些可以单独报告，但不应悄悄混入稳态 kernel median。

### 13.3 Mean 与 Median

- mean 受长尾影响；
- median 更稳健；
- min 常反映最理想条件；
- max 能暴露偶发 stall；
- stdev 描述离散程度。

报告多个统计量比只报“最快一次”更可信。

---

## 14. 实验设计：从单变量到矩阵

### 14.1 固定随机种子

固定种子保证不同 backend 使用相同输入。

但每次运行程序时仍要保存 seed 和 shape，避免把不同数据集的结果拼接。

### 14.2 先验证再计时

每个 backend 在计时前与 reference 对照。

如果结果错误，延迟数字没有优化意义。

### 14.3 一次改变一个主变量

例如研究 BLOCK_N：

- 固定 shape；
- 固定 BLOCK_M；
- 固定 warps/stages；
- 固定 dtype；
- 固定 causal；
- 只改 BLOCK_N。

如果需要探索多参数，应使用明确的实验矩阵，而不是从多次临时运行中挑最快结果。

### 14.4 分离配置搜索与最终测量

Autotune 阶段允许大量编译和运行；最终测量应固定选出的 config，重新 warm-up 并独立执行。

否则配置搜索成本可能被隐藏。

---

## 15. Roofline 的一个假设性算例

以下数字仅演示计算，不代表任何具体硬件测量。

假设某 kernel：

```text
执行 200 GFLOP
访问 2 GB HBM
硬件峰值 400 TFLOP/s
有效带宽 2 TB/s
```

计算时间下界：

\[
t_{compute}=\frac{200\times10^9}{400\times10^{12}}=0.5\text{ ms}.
\]

带宽时间下界：

\[
t_{memory}=\frac{2\times10^9}{2\times10^{12}}=1.0\text{ ms}.
\]

理想 roofline 下界约为 1 ms，说明它在这个假设中偏带宽限制。

算术强度为：

\[
I=\frac{200\text{ GFLOP}}{2\text{ GB}}=100\text{ FLOP/byte}.
\]

### 15.1 为什么不能只看理论峰值

实际受限还可能来自：

- 小 batch 无法填满 SM；
- mask/padding；
- launch；
- shared/register；
- collective；
- cache 命中率；
- 算子串行依赖。

Roofline 用来判断优化方向，不是预测精确延迟的完整模型。

---

## 16. Attention 的性能归因流程

### 第一步：看 shape

- prefill 还是 decode；
- Sq/Sk；
- heads；
- head_dim；
- varlen max 与平均长度。

### 第二步：看是否内存受限

若 decode 主要读取长 KV，重点可能是：

- KV 带宽；
- GQA 共享；
- split-KV；
- cache 布局。

### 第三步：看是否计算受限

长 prefill 且 tensor core 利用不足时，重点可能是：

- tile；
- pipeline；
- fragment；
- register/shared；
- causal 无效计算。

### 第四步：看 host 与 launch

小 shape 下可能存在：

- Python；
- metadata；
- 多次 launch；
- allocator；
- graph 缺失。

此时继续优化 MMA 未必有明显端到端收益。

---

## 17. MoE 的性能归因流程

### 第一步：检查路由直方图

至少记录：

```text
counts per expert
max/mean
active experts
routes per rank
drop rate
```

### 第二步：计算有效与 padding 工作

Grouped GEMM 的实际 M 不是只有 R，还受每专家 tile 向上取整影响。

可定义一个简单估计：

\[
R_{padded}=\sum_e\left\lceil\frac{c_e}{B_M}\right\rceil B_M.
\]

padding 比例为：

\[
\frac{R_{padded}-R}{R_{padded}}.
\]

该估计只描述 M tile padding，不包括空 CTA 和其他浪费。

### 第三步：拆分本地和通信

- permute；
- gate/up；
- activation；
- down；
- unpermute；
- dispatch；
- combine；
- wait。

### 第四步：看尾 rank

平均 kernel 时间无法描述 All-to-All 等最慢 rank 的成本。

应记录每 rank 时间线，并比较全局 step 时间。

---

## 18. 性能结果 JSON 应包含什么

建议字段：

```text
schema_version
timestamp
git_commit
environment:
  gpu
  capability
  torch
  cuda
  triton
  compiler
shape:
  all tensor dimensions
  dtype
  causal
  route histogram
config:
  block sizes
  warps
  stages
  capacity
measurement:
  warmup
  repeats
  timing boundary
correctness:
  max abs error
  max rel error
  nonfinite count
results:
  median/mean/min/max/stdev
```

### 18.1 保存 git commit

同一代码名称在不同 commit 可能含义不同。

性能结果必须能追溯到精确源码。

### 18.2 不把示例数字写成结论

文档中的公式和假设性算例用于说明方法。

真实性能结论只能来自目标环境生成的 JSON，并附正确性结果。

---

## 19. Profile 工具如何配合

### 19.1 Nsight Systems

适合先看端到端时间线：

- CPU gap；
- kernel 顺序；
- stream；
- memcpy；
- collective；
- 同步；
- 通信计算是否重叠。

### 19.2 Nsight Compute

适合深入单 kernel：

- 吞吐；
- stall；
- occupancy；
- shared/register；
- instruction mix；
- memory access。

### 19.3 PyTorch Profiler

适合关联：

- Python op；
- allocator；
- autograd/dispatcher；
- CUDA kernel；
- 模块层级。

### 19.4 Compute Sanitizer

在性能分析前先排查：

- memcheck；
- racecheck；
- synccheck；
- initcheck。

有内存竞争的 kernel 即使 benchmark 很快，也没有上线价值。

---

## 20. 分布式 Serving 的额外指标

单步 EP 延迟之外，还应关注：

- 请求级 prefill/decode latency；
- token throughput；
- tail latency；
- 每 rank SM 利用率；
- 网络带宽；
- collective wait；
- hot expert 随时间变化；
- batch 组成与路由相关性的关系。

### 20.1 平均吞吐可能掩盖热点

长期平均看每专家 route 均匀，但某个短窗口可能全部集中到少数专家。

All-to-All 的同步会把短窗口热点放大成 step 尾延迟。

### 20.2 请求调度会改变 kernel 最优区

同一个 grouped kernel 在不同 batch scheduler 下看到的：

- tokens；
- expert 分布；
- rank 负载；
- graph bucket；

可能完全不同。

所以 kernel benchmark 与 serving 实验需要相互校验，而不是相互替代。

---

## 21. 性能退化排查清单

### 21.1 新 kernel 比 baseline 慢

检查：

- shape 是否落在优化目标之外；
- tile 是否过大；
- register 是否 spill；
- grid 是否有大量空 CTA；
- output allocation 是否不同；
- reference 是否其实使用了不同数学路径；
- 是否把 JIT 算入新 kernel；
- 是否测到了同步而不是执行。

### 21.2 Graph 没有加速

检查：

- capture 是否真的成功；
- replay 外是否仍有大量 Python；
- 输入拷贝是否成为瓶颈；
- graph 内是否仍有同步；
- kernel 本身是否已占绝对多数。

### 21.3 EP 增加 rank 后反而变慢

检查：

- 本地专家变小，GEMM 效率下降；
- 通信域跨节点；
- 热点 destination；
- 定长 padding；
- TP/EP group 配置；
- 拓扑和网卡绑定。

扩展性不是只由总专家数决定。

---

## 22. 一个完整的优化评审模板

每次提交优化，按以下顺序写：

### A. 基线

- commit；
- backend；
- shape；
- config；
- 数值；
- 延迟；
- 资源。

### B. 改动

只描述主要机制，例如：

- 不物化 score；
- 复用 GQA KV；
- 增加 grouped tile；
- 复用 metadata；
- 改变 EP capacity。

### C. 不变量

列出没有改变的内容：

- scale；
- causal；
- renormalize；
- drop policy；
- dtype；
- stream；
- timing boundary。

### D. 新约束

例如：

- 只支持某 dtype；
- expert_ids 必须排序；
- capacity 固定；
- 需要特定架构。

### E. 证据

- 单元测试；
- 边界测试；
- sanitizer；
- benchmark JSON；
- profile。

### F. 回退

说明不支持时如何失败或选择旧后端。

这个模板能防止“只贴一张加速截图”的优化评审。

---

## 23. 四周实训计划

### 第一周：参考与数值

任务：

- 跑通所有 CPU 测试；
- 手算 online softmax；
- 手算 permutation；
- 跑双进程 EP；
- 为全 mask 和空专家添加新测试。

交付：

- 测试报告；
- 一份错误定位记录；
- 不写性能结论。

### 第二周：Triton 与 Tile

任务：

- 在 GPU 上跑 dense/varlen；
- 比较两个 tile；
- 跑 grouped GEMM；
- 测量不同路由倾斜。

交付：

- 带正确性的 JSON；
- tile 对性能与资源的分析。

### 第三周：CUDA/PTX/CuTe

任务：

- 编译原生扩展；
- 验证 MMA fragment；
- 查看 ptxas 与 SASS；
- 编译 CuTe 示例；
- 运行 sanitizer。

交付：

- 环境版本；
- fragment 对照；
- 资源报告；
- 至少一个失败实验的解释。

### 第四周：框架与 EP

任务：

- 非默认 stream；
- CUDA Graph；
- NCCL 多卡 EP；
- 记录 dispatch/local/combine；
- 对比 capacity 与 drop。

交付：

- 端到端时间线；
- 每 rank 统计；
- 是否适合接入的明确结论；
- 未解决问题清单。

---

## 24. 综合项目一：新增滑动窗口 Attention

要求：

1. 修改 reference；
2. 写数学可见条件；
3. 推导 K 循环上下界；
4. 修改 Triton；
5. 添加窗口跨 tile 测试；
6. 检查全 mask；
7. 跑 graph；
8. 与 dense baseline 比较流量。

不能只做：

```python
scores = scores.masked_fill(outside_window, -inf)
```

然后声称已经优化。完整实现需要说明循环范围是否也减少。

---

## 25. 综合项目二：复用 MoE Tile Metadata

目标：避免 W1/W3/W2 重复构建 M tile 信息。

步骤：

1. 把 `build_grouped_tiles` 从 grouped_linear 中拆到外层；
2. 检查三次 GEMM 共享哪些字段；
3. 为 N/K 变化保留独立 grid；
4. 比较 metadata kernel/op 次数；
5. 检查 graph capture；
6. 测量小 R 和大 R。

验收：

- 输出与当前版本一致；
- metadata 复用没有引入跨 stream 生命周期错误；
- 报告复用收益与代码复杂度。

---

## 26. 综合项目三：Variable-Split EP

目标：减少默认定长 buffer 的 padding。

需要设计：

1. 每 destination counts；
2. ranks 间 counts 交换；
3. input_splits/output_splits；
4. receive buffer 分配；
5. source metadata；
6. host 同步位置；
7. graph 不可用时的回退；
8. 与定长版本相同的路由对照。

验收：

- 无丢弃语义一致；
- 报告有效 payload 和同步成本；
- 不仅报告 collective 名称，还展示完整 step 时间线。

---

## 27. 文档维护规则

代码变化时，文档至少同步检查：

| 代码变化 | 必须更新 |
|---|---|
| 输入 shape | 01、12/14、公共 API 示例 |
| 数值行为 | 02、对应深度手册、测试容差 |
| Triton tile | 04、12、benchmark 字段 |
| PTX fragment | 05、13、CUDA 测试 |
| CuTe API | 06、13、构建命令 |
| grouped 契约 | 07、14、GPU 测试 |
| EP buffer | 08、14、分布式测试 |
| stream/graph | 09、15、examples |
| 计时边界 | 10、15、JSON metadata |
| 已验证环境 | 11、VALIDATION |

### 27.1 不把未实现功能写成已支持

可以使用：

- “设计草案”；
- “下一步”；
- “受限形状实验”；
- “当前未验证”。

避免使用：

- “生产级”；
- “全面支持”；
- “必然更快”；
- “所有架构兼容”。

### 27.2 文档长度不是质量本身

本次扩充采用推导、坐标表、故障定位和实验设计增加信息量。

后续修改不应复制段落凑篇幅；每一节仍应能对应源码、测试或可执行实验。

---

## 28. 上线前最终清单

### 数学

- reference 与优化路径一致；
- scale/mask/renormalize 语义一致；
- 全 mask、空专家、容量边界明确。

### Kernel

- GPU 编译与执行通过；
- 非整除 shape 通过；
- sanitizer 通过；
- 目标架构和资源已测量。

### 集成

- 当前 stream 正确；
- 无意外同步；
- graph warm-up/replay 通过；
- 权重布局和 shard 正确；
- 不支持功能在加载时失败。

### 分布式

- 与单进程全局参考一致；
- capacity/drop 可观察；
- 每 rank 时间线完整；
- NCCL 拓扑已验证。

### 性能

- 计时边界明确；
- warm-up/repeats/seed 记录；
- 结果带正确性；
- 有 git commit 和软件版本；
- 没有用单次最快值代替结论。

### 交付

- 文档与代码映射更新；
- VALIDATION 只写真实执行结果；
- 未实现和未验证项明确；
- 可以回退到已验证后端。

满足这些条件后，kernel 才从“课堂上演示正确”接近“可以在推理系统中接受真实流量检验”。
