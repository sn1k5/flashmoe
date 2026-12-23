# 04｜FlashAttention：从显式矩阵到在线内核

对应代码：

- L0：`src/flashmoe/attention/reference.py::attention_reference`
- L0.5：同文件 `online_attention_reference`
- L1/L2：`src/flashmoe/attention/triton_kernels.py::_fa_online_kernel`
- 公共入口：`src/flashmoe/attention/api.py`

## L0｜先建立可以反驳任何优化的参考

`attention_reference` 直接计算

\[
S=QK^T\cdot \text{scale},\quad P=\operatorname{softmax}(S),\quad O=PV.
\]

它显式创建 `[B,H,Sq,Sk]`。除数学输出外，还要保存或重新计算反向传播需要的中间量；本仓库聚焦推理，因此主要代价是分数和概率的内存流量。

对 causal 且 `Sk != Sq` 的增量 prefill，使用右对齐位置：

\[
\text{key\_pos} \le \text{query\_pos}+S_k-S_q.
\]

例如 KV 已有 8 个 token、当前 Q 有 2 个 token，当前第一个 query 对应全局位置 6，而不是位置 0。

### L0 的实验

```python
from flashmoe.attention import attention_reference, online_attention_reference
out0 = attention_reference(q, k, v, causal=True)
out1 = online_attention_reference(q, k, v, block_n=32, causal=True)
torch.testing.assert_close(out0, out1)
```

## L0.5｜不依赖 Triton 的 online softmax

`online_attention_reference` 使用与 GPU 内核相同的三个状态：`running_max`、`normalizer`、`acc`。每处理一个 K/V tile：

1. 计算局部 QK；
2. 求新旧最大值的较大者；
3. 用 `alpha` 把旧归一化项和旧 accumulator 重新缩放到新基准；
4. 加入当前 tile 的贡献；
5. 最后才除归一化项。

这一步通常更慢，因为 Python tile 循环多，但它把“为什么无需保存全量 P”变成了可以直接调试的张量代码。测试该阶段时，应覆盖第一个 tile 全 mask、后续 tile 才出现有效 key 的情况。

## L1｜Triton：一个 CTA 持有一组 Query 行

`_fa_online_kernel` 的 grid 是：

```text
(ceil(max_seqlen_q / BLOCK_M), batch * q_heads)
```

第二个维度拆出 batch 和 head。`pid_m` 定位 query tile。Q tile 在寄存器中保留，K/V 沿序列移动；每个 CTA 输出 `BLOCK_M × head_dim`。

### 一次迭代的代码对应

| 数学步骤 | 代码变量 |
|---|---|
| QK tile | `scores = tl.dot(q, tl.trans(k_tile))` |
| 变长与 causal mask | `valid`, `scores = tl.where(...)` |
| 新 running max | `new_max` |
| 旧状态缩放 | `alpha` |
| 当前 tile 未归一化概率 | `p` |
| 更新归一化项 | `normalizer = normalizer * alpha + ...` |
| PV 与旧输出合并 | `acc = acc * alpha + tl.dot(...)` |

### 为什么不物化 S×S

baseline 至少把 scores 写一次、读一次，并可能再写概率。online 版本只把最终 O 和可选 LSE 写出，中间 tile 留在寄存器/shared 的数据路径中。FLOPs 基本不变，HBM 流量和临时显存显著改变。

### FP32 accumulator 的位置

`running_max`、`normalizer`、`acc` 都是 FP32。`p` 在 PV dot 前转换为 V 的 dtype，以使用相应 tensor core；这意味着“FP32 accumulator”不等于所有输入运算都是 FP32。

## L2｜GQA/MQA 与 varlen 是同一个内核，不是补丁

### GQA/MQA

```text
kv_head = q_head // (q_heads / kv_heads)
```

参考实现用 `repeat_interleave` 展开 K/V，语义最直观；Triton 不复制 K/V，只改变 head 指针。两者测试必须一致。

### Varlen THD

dense 和 varlen 共用 kernel，公共启动器只改变 base/stride：

- dense：由 `batch * stride_qb` 找 batch；
- varlen：由 `q_start * stride_qm` 找 pack 中的起点；
- 两者都由 `cu_seqlens` 给出长度。

因此不是维护两套容易漂移的 mask 逻辑。LSE 使用 `[B,H,max_q]`，padding 为 `-inf`。

### 为什么 `max_seqlen` 仍然存在

grid 必须在 launch 前确定。实际每个 CTA 先检查自己的 batch 长度，越界直接退出。这样不需要 host 读取 `cu_seqlens`，但 grid 上界过大时会有空 CTA，benchmark 中应把它视为调度成本。

## L3｜静态 tile 配置与性能归因

`AttentionConfig` 没有使用运行时 autotune：推理服务可以在加载模型时离线选择配置，graph capture 时保持不变。

建议实验矩阵：

1. `BLOCK_M=32/64/128`，固定其他参数；
2. `BLOCK_N=32/64`，观察短序列 padding 与长序列复用；
3. `num_warps=4/8`，观察寄存器压力和调度；
4. causal 与 non-causal 分开报告；
5. GQA 与 MHA 分开报告，因为 KV 流量不同。

不能从单个 shape 推出“最佳配置”。生产框架通常维护按架构、head_dim、seq bucket、causal、dtype 索引的 config DB。

## L4｜继续走向生产 decode

长 KV decode 的单个 query tile 可能不足，需要 split-KV。每个分片计算局部 \((m_i,l_i,a_i)\)，归并：

\[
m=\max_i m_i,\qquad l=\sum_i e^{m_i-m}l_i,
\]

\[
a=\sum_i e^{m_i-m}a_i,\qquad o=a/l.
\]

这和 online softmax 是同一个代数结构。paged KV 还需要 `block_table`、物理 block 大小、cache 写入 `slot_mapping` 和并发内存序。它们不是 dense prefill kernel 加一个 if 就能可靠支持，所以本仓库没有虚报该能力。

## 本阶段的正确退出标准

- dense/reference/online/Triton 对齐；
- varlen 非均匀长度和 GQA 对齐；
- LSE 对齐，空 mask 行无 NaN；
- 非默认 stream 测试通过；
- benchmark JSON 记录 shape、config、硬件、误差和时间；
- 若性能变差，能根据 tile、流量或 launch 解释，而不是删掉该结果。
