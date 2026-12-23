# 12｜Attention 深度手册：从公式、地址到 Triton 状态机

本手册是 `04_flashattention_progression.md` 的展开版。阅读时应同时打开以下文件：

- `src/flashmoe/attention/reference.py`
- `src/flashmoe/attention/triton_kernels.py`
- `src/flashmoe/attention/api.py`
- `src/flashmoe/contracts.py`
- `tests/test_attention_reference.py`
- `tests/test_attention_triton.py`

目标不是记住某个 kernel 的写法，而是能够独立完成四件事：

1. 从数学定义检查任意一个优化实现；
2. 从张量坐标推导全局内存地址；
3. 解释 online softmax 每一步为什么等价；
4. 判断一个新需求应该改参考、元数据、kernel 还是框架适配层。

---

## 1. 用一个贯穿全章的小例子

为了便于手算，先固定一个足够小的例子：

```text
batch       = 1
q_heads     = 4
kv_heads    = 2
q_seq       = 3
k_seq       = 5
head_dim    = 16
causal      = true
softmax_scale = 1 / sqrt(16) = 1/4
```

输入形状为：

```text
Q [1, 4, 3, 16]
K [1, 2, 5, 16]
V [1, 2, 5, 16]
O [1, 4, 3, 16]
```

这里同时包含三个容易出错的性质：

- `q_heads != kv_heads`，所以是 GQA；
- `k_seq > q_seq`，所以是增量 prefill，而不是从零开始的标准自注意力；
- `q_seq=3`，不能被常见的 `BLOCK_M=64` 整除，所以存在边界 mask。

如果在这个例子上能够理解每一行，那么扩大 batch、head 和序列长度主要只是改变索引范围。

### 1.1 Query 的全局位置

增量 prefill 的偏移量为：

\[
\Delta=S_k-S_q=5-3=2.
\]

三个 query 对应的全局位置为：

| 局部 query 位置 | 全局位置 | 可见 key 的局部位置 |
|---:|---:|---|
| 0 | 2 | 0, 1, 2 |
| 1 | 3 | 0, 1, 2, 3 |
| 2 | 4 | 0, 1, 2, 3, 4 |

因此 causal 条件不是简单的 `key <= query`，而是：

\[
k_{pos}\le q_{pos}+\Delta.
\]

如果把偏移漏掉，第一个 query 只能看到 key 0，相当于把当前三个 token 错放到序列开头。

### 1.2 GQA 的共享关系

本例的分组因子为：

\[
g=\frac{H_q}{H_{kv}}=\frac{4}{2}=2.
\]

映射关系为：

| query head | `head // g` | 使用的 KV head |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0 | 0 |
| 2 | 1 | 1 |
| 3 | 1 | 1 |

参考实现通过 `repeat_interleave` 把 K/V 的 head 维展开。Triton 实现不做展开，只计算 `kv_head`。

这两种实现的显存语义不同：

- 参考路径会生成逻辑上重复的张量视图或数据；
- 优化路径始终读取原来的两份 KV；
- 两者必须产生相同输出；
- 性能比较时不能把参考展开的复制成本误算成 Triton kernel 成本。

---

## 2. BSHD 地址推导：先会数地址，再谈优化

连续 BSHD Q 的 stride 为：

```text
stride_qb = Hq * Sq * D
stride_qh = Sq * D
stride_qm = D
stride_qd = 1
```

元素 `(b,h,m,d)` 的线性地址为：

\[
\text{offset}_Q=b\cdot H_qS_qD+h\cdot S_qD+mD+d.
\]

对本例的 `(b=0,h=2,m=1,d=3)`：

\[
\text{offset}=2\cdot3\cdot16+1\cdot16+3=115.
\]

Triton kernel 不显式传入最后一维 stride，因为公共优化契约要求输入连续，最后一维 stride 必须为 1。

### 2.1 为什么不能只看 shape

两个张量可以有完全相同的 shape，却有不同 stride：

```python
q1 = base.contiguous()
q2 = base.transpose(1, 2)  # shape 可能再次调整，但内存顺序不同
```

如果 kernel 假定连续，却接受了一个仅 shape 相同的转置视图，结果通常不是抛出异常，而是读取错误数据。

这就是 `check_qkv_dense(..., require_contiguous=True)` 存在的原因。它把约束放在公共入口，避免在每个 `tl.load` 旁边增加防御性逻辑。

### 2.2 K/V 地址

K 的地址为：

\[
\text{offset}_K=b\cdot H_{kv}S_kD+h_{kv}\cdot S_kD+nD+d.
\]

注意这里使用的是 `h_kv`，不是 `h_q`。V 与 K 使用相同的 head 和 key 位置，但数据指针不同。

一个常见错误是：

```text
Q 使用 q_head 正确定位；
K 也误用 q_head；
V 又正确使用 kv_head。
```

此时 QK 和 PV 使用了不同的共享关系，小 batch 测试仍可能有输出，因此必须检查数值而不是只检查“没有崩溃”。

---

## 3. L0 显式参考实现逐段导读

对应：`attention_reference`。

### 3.1 scale 的默认值

代码：

```python
scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
```

这里必须区分 `None` 和用户显式传入的数值。不能使用：

```python
scale = softmax_scale or q.shape[-1] ** -0.5
```

因为显式传入 `0.0` 时，后者会错误地使用默认值。虽然 scale=0 不常见，但公共 API 应保持语义一致。

### 3.2 QK 矩阵乘

代码：

```python
scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
```

维度含义：

- `b`：batch；
- `h`：query head；
- `q`：query 位置；
- `k`：key 位置；
- `d`：归约维度。

输出 `scores` 的 shape 是 `[B,Hq,Sq,Sk]`。这就是后续所有内存优化的起点。

### 3.3 mask 要在 softmax 之前

代码先把无效位置替换为 `-inf`，再执行 `logsumexp` 和 `softmax`。

若先 softmax 再把概率置零，数学上并不总是等价：

- 无效位置的指数已经参与分母；
- 极大负数虽然概率接近零，但不保证严格为零；
- 全 mask 行更容易产生 NaN。

因此 mask 是注意力定义的一部分，不是输出后的清理动作。

### 3.4 全 mask 行为

参考实现先计算：

```python
lse = torch.logsumexp(scores, dim=-1)
probs = torch.softmax(scores, dim=-1)
```

全 `-inf` 行的 softmax 可能出现 NaN，因此随后用：

```python
probs = torch.where(isfinite(lse), probs, 0)
```

把无有效 key 的行定义为零输出。

这个行为是仓库选择的全 mask 契约。其他框架也可以选择报错或特殊标记，但所有后端必须一致。

---

## 4. Online softmax 的两次手算

先忽略向量维度，假设某一个 query 只有四个 key，其 score 为：

```text
key:    0    1    2    3
score:  1    3    2    0
value: v0   v1   v2   v3
```

每次处理两个 key。

### 4.1 第一个 tile：scores = [1, 3]

局部最大值：

\[
b_0=3.
\]

由于此前没有任何元素：

\[
m_{-1}=-\infty,\quad l_{-1}=0,\quad a_{-1}=0.
\]

新最大值：

\[
m_0=3.
\]

未归一化概率为：

\[
\tilde p_0=e^{1-3}=e^{-2},\qquad \tilde p_1=e^{3-3}=1.
\]

状态更新为：

\[
l_0=e^{-2}+1,
\]

\[
a_0=e^{-2}v_0+v_1.
\]

此时不能直接把 `a0/l0` 当成最终结果，因为后两个 key 还没有参与。

### 4.2 第二个 tile：scores = [2, 0]

局部最大值是 2，但全局最大值仍为 3：

\[
m_1=\max(3,2)=3.
\]

旧状态缩放因子：

\[
\alpha=e^{m_0-m_1}=1.
\]

当前 tile 的贡献为：

\[
e^{2-3}=e^{-1},\qquad e^{0-3}=e^{-3}.
\]

所以：

\[
l_1=e^{-2}+1+e^{-1}+e^{-3},
\]

\[
a_1=e^{-2}v_0+v_1+e^{-1}v_2+e^{-3}v_3.
\]

最终：

\[
o=\frac{a_1}{l_1}.
\]

这与对四个 score 一次性执行稳定 softmax 完全相同。

### 4.3 如果新 tile 出现更大的 score

假设第二个 tile 的最大值不是 2，而是 4，则：

\[
m_1=4,\qquad \alpha=e^{3-4}=e^{-1}.
\]

旧归一化项必须变为 `alpha*l0`，旧 accumulator 也必须变为 `alpha*a0`。

只缩放 `l` 而忘记缩放 `acc`，会导致输出严重偏向新 tile；只缩放 `acc` 而忘记缩放 `l`，则概率和不再等于 1。

### 4.4 LSE 不需要重新扫描

最终 log-sum-exp 可以直接由状态得到：

\[
\operatorname{LSE}=m_1+\log l_1.
\]

在本例中：

\[
\operatorname{LSE}=3+\log(e^{-2}+1+e^{-1}+e^{-3}).
\]

这就是 Triton 返回 LSE 时不需要重新读取 K 的原因。

---

## 5. Online 等价性的代数证明

设已处理集合为 \(A\)，其状态为：

\[
m_A=\max_{j\in A}s_j,
\]

\[
l_A=\sum_{j\in A}e^{s_j-m_A},
\]

\[
a_A=\sum_{j\in A}e^{s_j-m_A}v_j.
\]

新集合为 \(B\)，定义：

\[
m=\max(m_A,m_B).
\]

旧集合中的每一项可以改写为：

\[
e^{s_j-m_A}=e^{m-m_A}e^{s_j-m}.
\]

因此：

\[
l_A=e^{m-m_A}\sum_{j\in A}e^{s_j-m}.
\]

把两边乘以 \(e^{m_A-m}\)：

\[
e^{m_A-m}l_A=\sum_{j\in A}e^{s_j-m}.
\]

同理：

\[
e^{m_A-m}a_A=\sum_{j\in A}e^{s_j-m}v_j.
\]

加入集合 \(B\) 的贡献后，就得到以新最大值 \(m\) 为基准的状态。最终分子和分母含有共同的 \(e^{-m}\) 因子，相除后消去，所以结果不依赖 tile 顺序。

这说明 online softmax 不是近似算法。它的误差来自有限精度执行顺序，而不是数学公式被截断。

---

## 6. 为什么需要 safe max

初始状态包含 `running_max=-inf`。如果某一行在当前 tile 中仍然全 mask，则：

```text
new_max = -inf
```

直接计算：

```text
exp(new_max - new_max) = exp(-inf - (-inf))
```

会产生 NaN。

Triton 使用：

```python
safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
```

把本次指数计算的基准临时改为 0。

对于有效 score 有限的行，`safe_max` 等于真实最大值；对于全无效行，所有 score 仍为 `-inf`，所以：

\[
e^{-\infty-0}=0.
\]

normalizer 保持为 0，acc 保持为 0。

最后：

```python
denominator = tl.where(normalizer == 0.0, 1.0, normalizer)
```

避免除零，并令全 mask 行输出 0。

### 6.1 为什么不能只检查最后一个 tile

一行可能经历以下过程：

1. 前两个 tile 全 mask；
2. 第三个 tile 开始出现有效 key；
3. 第四个 tile 又全 mask。

只在最后处理 NaN 已经太迟，因为 NaN 会在第三个 tile 之前污染状态。

每个迭代都必须安全。

---

## 7. Triton grid 与程序实例

对应：

```python
grid = (ceil(max_seqlen_q / BLOCK_M), batch * q_heads)
```

二维 grid 不是二维矩阵 tile，而是：

- 第一维：query 序列方向的 tile；
- 第二维：batch 和 head 的线性组合。

还原方式：

```python
batch = pid_bh // num_q_heads
head = pid_bh % num_q_heads
```

### 7.1 一个具体 grid 例子

若有：

```text
batch=2
q_heads=4
max_q=130
BLOCK_M=64
```

grid 为：

```text
(3, 8)
```

总共 24 个程序实例。

第二个 batch 的第三个 head 对应 `pid_bh=1*4+2=6`。

三个 query tile 分别覆盖：

| pid_m | 局部 query 范围 |
|---:|---|
| 0 | 0–63 |
| 1 | 64–127 |
| 2 | 128–191，但最多只有 2 个有效位置 |

如果某个 batch 的实际 q_len=70，则 `pid_m=2` 直接返回，`pid_m=1` 只有前 6 行有效。

### 7.2 早退检查

代码：

```python
if pid_m * BLOCK_M >= q_len:
    return
```

它只跳过完全无效的 query tile。部分有效的 tile 仍进入主循环，并依赖 `offs_m < q_len` mask。

这两个层级不能合并：早退减少无用工作，逐元素 mask 保证边界正确。

---

## 8. Dense 与 Varlen 为什么可以共用 kernel

公共启动器向 kernel 传入三种地址信息：

1. batch stride；
2. pack 中序列起点；
3. head 和 sequence stride。

### 8.1 Dense 模式

```text
q_start  = 0
stride_qb = Hq * Sq * D
```

地址基点：

```text
Q + batch*stride_qb + head*stride_qh
```

每个 batch 的 Q 区间长度相同，`cu_q` 由 `torch.arange` 构造。

### 8.2 Varlen 模式

```text
stride_qb = 0
q_start   = cu_q[batch]
```

地址基点：

```text
Q + q_start*stride_qm + head*stride_qh
```

此时所有 batch 的 token 紧凑排列在 THD 张量中。

### 8.3 统一的意义

causal、online softmax、GQA 和边界 mask 只维护一份，避免：

- dense 修复了 NaN，varlen 没修复；
- dense 支持 GQA，varlen 仍默认 MHA；
- 两个后端的 LSE 定义不同。

共用 kernel 并不消除公共 API 的职责。布局转换和元数据检查仍由 `api.py` 完成。

---

## 9. Varlen 元数据逐项检查

一个合法的三序列例子：

```text
cu_seqlens_q = [0, 3, 5, 12]
cu_seqlens_k = [0, 8, 9, 20]
```

对应：

| batch | q 区间 | q_len | k 区间 | k_len |
|---:|---|---:|---|---:|
| 0 | [0,3) | 3 | [0,8) | 8 |
| 1 | [3,5) | 2 | [8,9) | 1 |
| 2 | [5,12) | 7 | [9,20) | 11 |

检查分为两类。

### 9.1 无 host 同步的结构检查

可以在公共入口直接完成：

- `cu.ndim == 1`；
- dtype 是 int32；
- device 与 Q 相同；
- 长度至少为 2；
- Q/K 的 batch 数相同；
- `max_seqlen` 是正数。

这些检查只读取 tensor 的 host 元信息。

### 9.2 需要读取设备值的检查

以下内容需要 `tolist()`，在 CUDA 上会产生同步：

- 首项是否为 0；
- 末项是否等于 total tokens；
- 是否单调不减；
- 每个区间是否不超过 max_seqlen。

因此仅在 `validate_metadata=True` 时执行。

生产 runner 应在自己构造元数据时验证一次，而不是每个 layer、每一步都重复同步。

---

## 10. 主循环的内存视图

对一个 query tile，可以把执行过程画成：

```text
Q tile: 固定保留
K tile: n=0 -> n=BN -> n=2BN -> ...
V tile: 与 K tile 同步移动
O tile: 在寄存器 accumulator 中持续更新
```

每个迭代包含两次主要矩阵乘：

\[
S_{tile}=Q_{tile}K_{tile}^{T},
\]

\[
A_{tile}\leftarrow \alpha A_{tile}+P_{tile}V_{tile}.
\]

### 10.1 Q tile 的 mask

```python
q_mask = (offs_m < q_len)[:, None] & (offs_d < HEAD_DIM)[None, :]
```

两个维度都可能越界：

- M 方向来自序列长度不整除；
- D 方向来自 `BLOCK_D=next_power_of_2(head_dim)` 大于实际维度。

例如 head_dim=24 时，`BLOCK_D=32`，后 8 列必须补零。

### 10.2 K/V tile 的 mask

K 和 V 使用相同 `kv_mask`，因为二者在 key 和 head_dim 上具有相同边界。

K 的无效列补零后，如果不再应用 score mask，零向量会产生 `q·0=0`，这可能比所有有效 score 都大。因此 `kv_mask` 和 `valid` 的职责不同：

- `kv_mask` 保证内存访问不越界；
- `valid` 保证无效 score 不参与 softmax。

不能只依赖其中一个。

---

## 11. Causal 循环上界如何减少工作

非 causal 时，每个 query tile 都要扫描 `k_len`。

causal 时，当前 query tile 中最晚的局部位置约为：

\[
(pid_m+1)B_M-1.
\]

因此最多需要看到：

\[
\Delta+(pid_m+1)B_M-1
\]

对应的 key。

代码使用：

```python
end_n = causal_offset + pid_m * BLOCK_M + BLOCK_M
```

再与 `k_len` 取最小值，并与 0 取最大值。

与 0 取最小下界很重要：当 `k_len < q_len` 且右对齐 causal 时，前面的 query 可能没有任何可见 key。

循环上界只是减少扫描；它不能代替逐元素 causal mask，因为 tile 内不同 query 的可见范围不同。

---

## 12. 精度路径逐变量分析

| 变量 | 典型 dtype | 原因 |
|---|---|---|
| Q/K/V | FP16 或 BF16 | 模型激活与 tensor core 输入 |
| scores | FP32 | dot accumulator |
| running_max | FP32 | 跨 tile 稳定状态 |
| p | 计算时 FP32，PV 前转换 | exp 精度与 MMA 输入要求 |
| normalizer | FP32 | 概率求和 |
| acc | FP32 | PV 与跨 tile 累加 |
| output | 与 Q 相同 | 模型接口 |
| LSE | FP32 | 诊断和后续归并 |

### 12.1 FP16 与 BF16 的差别不应被容差掩盖

一般来说：

- FP16  mantissa 更多，表示精度较高；
- BF16 指数范围更大，动态范围更接近 FP32；
- 实际误差还取决于输入 scale、硬件和归约顺序。

测试需要分别设定容差，并记录最大绝对误差、最大相对误差和非有限值数量。

### 12.2 大相对误差不一定是大绝对误差

当 reference 接近 0 时：

\[
\text{relative error}=\frac{|a-b|}{\max(|b|,\epsilon)}
\]

可能非常大，即使绝对误差很小。

所以诊断时应同时查看：

- 最大绝对误差；
- 误差分布；
- 出错位置；
- 对应 Q/K/V 的数值范围；
- LSE 是否已经偏离。

---

## 13. 内存复杂度：复杂在哪里

显式实现的 scores 大小为：

\[
B H_q S_q S_k \times \text{bytes per element}.
\]

只考虑 causal 下三角，虽然有效计算约减半，但如果物化完整矩阵，分配通常仍是完整矩形。

Online 实现不再分配该矩阵，主要持久输出为：

\[
O: BH_qS_qD,
\]

可选：

\[
LSE: BH_qS_q.
\]

它仍需要 Q/K/V tile 的寄存器或 shared memory，但这些大小与 tile 有关，不随完整 \(S_qS_k\) 增长。

### 13.1 不物化不代表没有中间数据

中间数据仍存在：

- score fragment；
- p fragment；
- PV accumulator；
- 地址和 mask；
- K/V pipeline buffer。

区别在于它们位于更近计算单元的存储层级，并且生命周期更短。

### 13.2 FLOPs 不一定减少

非 causal 时，online 与显式实现的数学 QK/PV FLOPs 基本相同。

优化主要来自：

- 减少全局内存写读；
- 提高数据复用；
- 使用更适合 tensor core 的布局；
- 避免分配和销毁巨大临时张量。

因此把 FlashAttention 简单描述成“减少计算量”并不准确。

---

## 14. Tile 参数如何改变性能与正确性风险

### 14.1 BLOCK_M

增大它可能：

- 增加 Q tile 的复用；
- 减少 query tile 数量；
- 增加 acc 和 score 的寄存器压力；
- 增加短序列的 padding。

如果出现 register spill，继续增大往往适得其反。

### 14.2 BLOCK_N

增大它可能：

- 减少 online 状态更新次数；
- 增大每次 K/V tile 的加载量；
- 增加 score tile 大小；
- 对短 KV 产生更多无效列。

它不改变最终数学结果，但会改变归约顺序和误差。

### 14.3 num_warps

更多 warp 不一定总是更好：

- 有利于更大 tile 的并行；
- 可能增加调度和同步开销；
- 与 Triton 的具体 lowering 有关。

必须在固定 tile 下比较，而不是同时改变三个参数。

### 14.4 num_stages

更多 stage 可能提高全局加载与计算重叠，但会增加内存缓冲。

在短 K 循环中，多阶段流水线的收益可能不足以抵消初始化和资源成本。

---

## 15. Split-KV：online 状态的第二次复用

假设长 KV 被分成两个分片，分别得到：

\[
(m_0,l_0,a_0),\qquad(m_1,l_1,a_1).
\]

归并步骤与处理两个 online tile 完全相同：

\[
m=\max(m_0,m_1),
\]

\[
w_0=e^{m_0-m},\qquad w_1=e^{m_1-m},
\]

\[
l=w_0l_0+w_1l_1,
\]

\[
a=w_0a_0+w_1a_1.
\]

最终输出 `a/l`。

### 15.1 为什么 decode 需要它

decode 时 `Sq` 往往只有 1 或很小：

- query tile 数量少；
- 单个 query 的 KV 很长；
- 仅按 query 并行可能无法填满 GPU。

按 KV 切分可以增加并行度，但需要额外 workspace 和归并 kernel。

### 15.2 Split 数不是越多越好

增加 split 会：

- 提高并行度；
- 增加 partial LSE/acc 的写读；
- 增加归并开销；
- 改变浮点归约顺序。

合理实现通常按 KV 长度、batch、head 和 SM 数量选择 split。

---

## 16. Paged KV 的坐标转换

假设：

```text
block_size = 4
逻辑 token 位置 n = 6
```

则：

```text
logical_block = 6 // 4 = 1
offset_in_block = 6 % 4 = 2
```

若：

```text
block_table[sequence] = [9, 3, 17]
```

物理位置为：

```text
physical_block = 3
offset = 2
```

KV cache 的最终索引由物理 block 和 block 内偏移共同决定。

### 16.1 slot_mapping 与 block_table 不能混用

- `slot_mapping` 通常描述当前输入 token 应写入 cache 的物理槽位；
- `block_table` 描述一条序列的逻辑块到物理块映射；
- `seq_lens` 描述有效历史长度。

把三者混为一个参数，会导致写入正确但读取错位，或短序列正确而跨 block 后失败。

### 16.2 必测边界

- block_size-1 到 block_size 的跨界；
- 最后一块只部分有效；
- 不同序列共享相同最大块数但长度不同；
- cache 写入后立即在另一 stream 读取；
- graph replay 时 block_table 内容变化但指针不变。

---

## 17. 正确性测试矩阵

下面给出一组比“随机一个 shape”更有覆盖力的测试设计。

| 编号 | Sq | Sk | Hq | Hkv | D | 目的 |
|---:|---:|---:|---:|---:|---:|---|
| A01 | 1 | 1 | 1 | 1 | 16 | 最小形状 |
| A02 | 1 | 8 | 2 | 1 | 16 | 单 query 长 KV |
| A03 | 8 | 1 | 2 | 1 | 16 | 全 mask 行 |
| A04 | 3 | 5 | 4 | 2 | 16 | 增量 causal |
| A05 | 5 | 3 | 4 | 2 | 16 | 负 causal offset |
| A06 | 17 | 17 | 2 | 2 | 24 | 非 2 次幂 D |
| A07 | 65 | 65 | 2 | 1 | 32 | 跨 BLOCK_M |
| A08 | 32 | 70 | 8 | 2 | 64 | GQA 与长 KV |
| A09 | 64 | 64 | 8 | 8 | 64 | MHA 对照 |
| A10 | 64 | 64 | 8 | 1 | 64 | MQA 对照 |

每个 shape 至少测试：

- causal true/false；
- scale 默认/自定义；
- return_lse true/false；
- 两个 tile 配置；
- FP16/BF16。

Varlen 还应加入：

- q_len 为 0 的序列；
- 长度严格单调、长短交替和全部相等；
- max_q 远大于实际长度；
- 多 batch 的 GQA 映射。

---

## 18. 常见故障的定位顺序

### 症状一：输出出现 NaN

依次检查：

1. 是否存在全 mask 行；
2. `safe_max` 是否覆盖每次迭代；
3. 输入本身是否含 NaN/Inf；
4. mask 是否只用于 load 而未用于 scores；
5. normalizer 为 0 时是否仍做除法；
6. LSE 是否也异常。

### 症状二：只有 GQA 失败

检查：

- q_heads 是否能整除 kv_heads；
- `head_group` 是否写反；
- K 和 V 是否使用同一 kv_head；
- 参考展开维度是否为 head 维而非 sequence 维。

### 症状三：dense 正确，varlen 错误

检查：

- `q_start/k_start` 是否加入地址；
- `stride_qb/stride_kb` 是否在 varlen 下设为 0；
- cu 数组是否 int32；
- 两条序列的 total tokens 是否与末项一致；
- LSE padding 是否初始化为 `-inf`。

### 症状四：只在 tile 边界失败

检查：

- M/N/D 三类 mask；
- `expert_end` 类似的右边界是否误用于其他 kernel；
- causal end_n 是否可能为负；
- head_dim 非 2 次幂时补零是否正确；
- 最后一个 K tile 是否仍被纳入 normalizer。

### 症状五：结果偶尔不同

检查：

- 是否在非默认 stream 上缺少依赖；
- 是否重复使用了仍在写的 workspace；
- 是否开启了不同 reduction 顺序的后端；
- 是否把 autotune 引入 graph replay；
- 是否错误地将异步执行当成 host 已完成。

---

## 19. 逐层调试法

不要一上来就比较长序列大模型输出。

### 第一步：固定一个 head

令 B=1、Hq=Hkv=1、D=16，只比较一个 query。

### 第二步：禁用 causal

若非 causal 正确而 causal 错误，问题集中在 mask 和循环上界。

### 第三步：令 block_n 等于序列长度

此时 online 只有一次迭代。若结果仍错误，先检查 QK/PV 和地址，而不是跨 tile 状态。

### 第四步：令 block_n 很小

强制出现多次 rescale，检查 alpha 是否同时更新 l 和 acc。

### 第五步：加入 GQA

在单 head 逻辑正确后再检查 head 映射。

### 第六步：加入 varlen

最后引入 pack 和不同长度，隔离元数据错误。

这个顺序能把指数级组合问题变成一系列可定位的小实验。

---

## 20. 推荐练习与验收标准

### 练习 1：写出非稳定 online softmax 的反例

构造大正数 score，使直接 exp 溢出，并解释稳定版本为什么不会。

验收：能指出具体溢出发生的位置，而不是只说“数值更稳定”。

### 练习 2：增加 sliding window

可见条件变为：

\[
q_{pos}+\Delta-w<k_{pos}\le q_{pos}+\Delta.
\]

验收：除了 mask，还能推导 K 循环的下界，而不是只增加一个下界判断。

### 练习 3：增加 ALiBi

score 变为：

\[
s_{qk}=qk^T\cdot scale+b_h(q_{pos}+\Delta-k_{pos}).
\]

验收：说明 bias 是否改变 running max、LSE 和 PV，以及哪些项与 head 有关。

### 练习 4：实现 split-KV 参考归并

输入两个手工构造的 partial 状态，输出与全量 reference 对比。

验收：覆盖两个分片最大值相等、某分片全 mask、normalizer 为 0。

### 练习 5：分析 tile 变化

固定输入，分别修改 BLOCK_M 和 BLOCK_N，记录误差与资源。

验收：结论只覆盖测过的 shape，不使用“全局最佳”措辞。

### 练习 6：构造一个隐蔽地址错误

人为将 varlen 的 `stride_qb` 保持 dense 值，观察何时仍可能正确、何时失败。

验收：能解释为什么部分 shape 会掩盖 bug。

---

## 21. 本章最终检查表

读完并完成实验后，应能回答：

- 为什么 online softmax 在数学上不是近似？
- 为什么 acc 保存未归一化输出？
- 为什么每次 tile 都要处理 `-inf`？
- 为什么 load mask 不能替代 score mask？
- 为什么 GQA 不应该通过复制 KV 来优化？
- 为什么 varlen 需要 `q_start` 和 `k_start` 两套起点？
- 为什么 `max_q` 会影响空 CTA 数量？
- 为什么 decode 的 split-KV 与 online softmax 是同一种归并？
- 为什么 FP32 accumulator 不等于全 FP32 计算？
- 为什么一个后端正确不能证明另一个后端正确？

如果这些问题还需要靠背诵回答，建议回到第 4 节重新手算一次。只有能够推导，后续的 CUDA/PTX 优化才不会变成盲目调整参数。
