# 14｜MoE 与专家并行深度手册：路由、分组 GEMM 和通信的一致性

本手册对应：

- `src/flashmoe/moe/router.py`
- `src/flashmoe/moe/reference.py`
- `src/flashmoe/moe/grouped.py`
- `src/flashmoe/moe/api.py`
- `src/flashmoe/moe/runtime.py`
- `src/flashmoe/moe/expert_parallel.py`
- `tests/test_moe_reference.py`
- `tests/test_moe_triton.py`
- `tests/test_expert_parallel.py`

MoE 的难点不只是“每个专家是一个矩阵乘”。完整系统必须同时维护：

```text
路由概率语义
route -> expert 的映射
排序前后的可逆性
每个专家的 GEMM 边界
top-k 加权合并
容量和丢弃语义
跨 rank 的 source/destination 对应
```

任何一项错位，都可能得到形状正确但语义错误的输出。

---

## 1. 用一个四路由例子贯穿全章

设：

```text
tokens T = 2
experts E = 3
top_k K = 2
hidden H = 4
intermediate I = 6
```

路由为：

| token | slot | expert | weight |
|---:|---:|---:|---:|
| 0 | 0 | 2 | 0.25 |
| 0 | 1 | 0 | 0.75 |
| 1 | 0 | 2 | 0.60 |
| 1 | 1 | 1 | 0.40 |

所以：

\[
o_0=0.25y_{0,2}+0.75y_{0,0},
\]

\[
o_1=0.60y_{1,2}+0.40y_{1,1}.
\]

注意：

- token 0 被计算两次；
- expert 2 接收两个不同 token；
- expert 1 只接收 token 1；
- expert 0 只接收 token 0；
- 原始 slot 顺序与 expert 排序后的顺序不同。

这就是 permute/unpermute 必须保存 source token 和 source slot 的原因。

---

## 2. Router：top-k 之前和之后到底做了什么

### 2.1 全专家 softmax

输入 logits：

\[
r_{t,e}.
\]

概率为：

\[
p_{t,e}=\frac{e^{r_{t,e}-m_t}}{\sum_f e^{r_{t,f}-m_t}},
\qquad m_t=\max_e r_{t,e}.
\]

代码在 FP32 中计算概率，减少 router 数值不稳定。

### 2.2 Top-k

`torch.topk(..., sorted=True)` 返回每个 token 最大的 K 个概率及其 expert id。

排序只表示概率从大到小，不表示 expert id 从小到大。

后续 `permute_tokens` 的 argsort 是另一次排序，目的完全不同：

- top-k sort：选择路由；
- expert argsort：组织计算分段。

### 2.3 Renormalize

设 top-k 权重为 \(w_1,\ldots,w_K\)，若启用 renormalize：

\[
\hat w_i=\frac{w_i}{\sum_j w_j+\epsilon}.
\]

它使每个 token 的 top-k 权重和重新等于 1。

若禁用，则权重和等于 top-k 在全部专家概率中的质量，可能小于 1。

两种选择都合理，但不能在优化时擅自切换。

### 2.4 一个数值例子

假设三个专家概率为：

```text
[0.5, 0.3, 0.2]
```

top-2 权重为 `[0.5,0.3]`。

- 不 renormalize：权重和 0.8；
- renormalize：变为 `[0.625,0.375]`，权重和 1。

如果两种模式输出相近，往往只是测试输入碰巧接近，不能据此认为语义相同。

---

## 3. 负载均衡辅助损失

代码实现：

\[
L=N\sum_e f_eP_e.
\]

其中：

- \(f_e\)：实际分配到专家 e 的 route 比例；
- \(P_e\)：router 对专家 e 的平均概率；
- N：专家总数。

### 3.1 为什么乘 N

若没有 N，损失尺度会随专家数变化。乘 N 后，均匀分配时：

\[
f_e=P_e=1/N,
\]

于是：

\[
L=N\cdot N\cdot \frac{1}{N^2}=1.
\]

这为不同专家数提供较直观的参考尺度。

### 3.2 推理不需要构造训练损失

推理层只需要 top-k ids 和 weights。

如果为了得到路由而强制构造 one-hot 和辅助损失，会增加不必要的内存和计算。

因此 `switch_auxiliary_loss` 是独立函数，而不是 `topk_router` 的必做步骤。

---

## 4. SwiGLU 权重布局

仓库使用：

```text
w1 [E,I,H]  gate projection
w3 [E,I,H]  up projection
w2 [E,H,I]  down projection
x  [T,H]
```

单专家计算：

```python
gate = F.linear(x, w1)
up = F.linear(x, w3)
hidden = silu(gate) * up
y = F.linear(hidden, w2)
```

`F.linear(x,weight)` 执行：

\[
xW^T.
\]

所以 w1/w3 的第二维是 I、第三维是 H，而 w2 是 H×I。

### 4.1 为什么不能只检查参数总数

把 w1 错误 reshape 成 `[E,H,I]`，总元素数仍然相同，但矩阵语义完全改变。

权重转换脚本必须同时记录：

- 源框架布局；
- 目标布局；
- 是否需要 transpose；
- 是否需要按 TP 切分；
- EP shard 的 expert 顺序。

### 4.2 中间精度

参考路径显式使用 FP32 计算 SwiGLU。

Triton 路径的 grouped GEMM 输出回到输入 dtype，然后：

```python
hidden = silu(gate.float()) * up.float()
hidden = hidden.to(x.dtype)
```

这让 SiLU 和乘法在 FP32 中执行，同时满足下一次 grouped GEMM 的输入要求。

---

## 5. L0 专家循环的完整执行轨迹

对第 1 节例子，循环顺序为：

### expert 0

找到：

```text
(token=0,slot=1)
```

计算：

\[
0.75y_{0,0}
\]

并加入 `out[0]`。

### expert 1

找到：

```text
(token=1,slot=1)
```

计算：

\[
0.40y_{1,1}
\]

并加入 `out[1]`。

### expert 2

找到：

```text
(token=0,slot=0)
(token=1,slot=0)
```

两个 token 可以批量进入专家 2，计算结果分别乘 0.25 和 0.60，再 `index_add` 回对应输出。

### 5.1 空专家

若没有任何 route，`token_ids.numel()==0`，直接跳过。

Grouped 路径也必须支持空专家，但它不是 Python continue，而是 tile 数为 0。

### 5.2 为什么使用 index_add

一个 token 有 K 个专家输出，需要累加。

直接赋值会只保留最后一个 slot；`index_add` 表达“按 token 聚合”的数学语义。

---

## 6. L1 全专家向量化到底多算了多少

`moe_vectorized` 对全部 T 个 token、E 个专家计算 gate/up/down，再用 route mask 选择。

近似专家输入数量：

- 稀疏理想：\(T K\)；
- 全专家向量化：\(T E\)。

比例约为：

\[
\frac{E}{K}.
\]

例如 E=64、K=2，理论专家激活计算量约为稀疏路由的 32 倍，尚未考虑 mask 和广播开销。

### 6.1 为什么它有时仍不算慢

在以下情况下，批量矩阵乘的高效率可能抵消部分浪费：

- E 很小；
- T 很小，loop/launch 占主导；
- 路由接近稠密；
- grouped 实现尚未优化。

所以“向量化一定更差”与“向量化一定更好”都不严谨。

### 6.2 正确的性能报告

应同时列出：

- 数学必要 FLOPs；
- 实际执行 FLOPs 的估计；
- kernel 延迟；
- 输出分配；
- route mask 构造；
- 显存峰值。

---

## 7. Permute 的逐步展开

原始路由按 row-major 展开：

```text
flat slot:   0  1  2  3
token:       0  0  1  1
slot:        0  1  0  1
expert:      2  0  2  1
weight:     .25 .75 .60 .40
```

按 expert 稳定排序后：

```text
order = [1, 3, 0, 2]
```

得到：

| sorted row | original flat slot | token | slot | expert | weight |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0 | 1 | 0 | 0.75 |
| 1 | 3 | 1 | 1 | 1 | 0.40 |
| 2 | 0 | 0 | 0 | 2 | 0.25 |
| 3 | 2 | 1 | 0 | 2 | 0.60 |

`source_tokens` 和 `source_slots` 就是从原始 flat slot 解码出来的：

\[
token=\left\lfloor\frac{flat\_slot}{K}\right\rfloor,
\]

\[
slot=flat\_slot\bmod K.
\]

### 7.1 `sorted_x` 如何构造

```python
sorted_x = x[source_tokens]
```

本例：

```text
sorted_x[0] = x[0]
sorted_x[1] = x[1]
sorted_x[2] = x[0]
sorted_x[3] = x[1]
```

expert 2 的两行因此连续。

### 7.2 稳定排序是否必需

从纯数学看，同专家内部顺序可以变化，只要 source 元数据同步移动。

稳定排序的价值主要是：

- 可复现；
- 调试容易；
- 容量策略若按原顺序保留，语义更明确。

改变排序算法时仍需保证所有相关数组使用同一 order。

---

## 8. Grouped GEMM 的分段不变量

排序后必须满足：

```text
expert_ids 非递减
同一 expert 的所有行形成唯一连续区间
```

`build_grouped_tiles` 的计数和 offsets 都依赖这一不变量。

如果直接把未排序的 ids 传入，kernel 不会自动为每个专家 gather 任意行；它会把连续位置误认为同一专家。

因此公共路径是：

```text
permute_tokens -> grouped_linear_triton
```

而不是：

```text
任意 expert_ids -> grouped_linear_triton
```

GPU 测试也显式排序，避免测试本身违反 kernel 契约。

---

## 9. Tile metadata 的完整手算

设某次有 4 个专家，route 数为：

```text
counts = [0, 3, 5, 2]
BLOCK_M = 2
```

总 route 数 R=10。

### 9.1 Expert offsets

```text
offsets = [0, 0, 3, 8, 10]
```

对应：

| expert | 排序行区间 |
|---:|---|
| 0 | [0,0) |
| 1 | [0,3) |
| 2 | [3,8) |
| 3 | [8,10) |

### 9.2 每专家 tile 数

\[
tiles_e=\left\lceil\frac{counts_e}{B_M}\right\rceil.
\]

所以：

```text
tiles_per_expert = [0, 2, 3, 1]
tile_ends        = [0, 2, 5, 6]
tile_begins      = [0, 0, 2, 5]
```

### 9.3 Tile 表

| tile id | expert | within tile | row_start | 有效行 |
|---:|---:|---:|---:|---|
| 0 | 1 | 0 | 0 | 0,1 |
| 1 | 1 | 1 | 2 | 2 |
| 2 | 2 | 0 | 3 | 3,4 |
| 3 | 2 | 1 | 5 | 5,6 |
| 4 | 2 | 2 | 7 | 7 |
| 5 | 3 | 0 | 8 | 8,9 |

`tile_id >= 6` 的静态上界 tile 使用 expert=E，kernel 早退。

### 9.4 `searchsorted(..., right=True)` 的作用

`tile_ends` 中存在重复值，例如空专家导致 0 重复。

右侧查找会跳过空专家，使 tile 0 映射到第一个真正有 tile 的专家。

如果错误使用左侧查找，空专家可能被错误分配一个 tile。

---

## 10. 为什么使用 `R+E` 的 tile 上界

每个非空专家最多产生：

\[
\left\lceil\frac{c_e}{B_M}\right\rceil\le c_e
\]

个 tile，当 \(B_M\ge1\) 时成立。

因此：

\[
\sum_e tiles_e\le R+\text{非空专家数}-1<R+E.
\]

代码使用 `R+E` 作为简单固定上界。

优点：

- launch grid 在 host 上可计算；
- 不需要读取实际 tile 数；
- 避免一次 GPU→CPU 同步。

代价：

- 分配略大的 metadata；
- 启动无效 CTA；
- R 很大、E 很大时上界可能保守。

生产系统可以比较：

- host 预计算；
- device-side persistent scheduler；
- 固定最大 experts-per-token 的静态规划；
- CUDA Graph 下的固定 grid 与动态 early exit。

---

## 11. Grouped GEMM kernel 的边界

每个程序计算一个 `(tile_id,pid_n)`。

### 11.1 M mask

```python
mask_m = offs_m < expert_end
```

它不能写成：

```python
offs_m < total_routes
```

因为当前专家的 tile 不能越过自己的右边界读取下一个专家的数据。

例如第 9 节 tile 1：

```text
expert_end=3
offs_m=[2,3]
```

只有 row 2 有效，row 3 已属于 expert 2。

### 11.2 N mask

用于 `N % BLOCK_N != 0`。

例如 N=24、BLOCK_N=32，后 8 列不能读写。

### 11.3 K mask

K 循环每次读取 BLOCK_K，最后一块可能不足。

无效 K 在 A 和 B/W 中都补零，因此对 acc 的贡献为零。

### 11.4 Store mask

必须同时满足 M 和 N：

```python
mask_m[:,None] & mask_n[None,:]
```

仅对 load 做 mask 而忽略 store，仍可能写坏相邻专家或其他输出。

---

## 12. 三次 Grouped Linear 的数据流

完整路径为：

```text
sorted_x [R,H]
   ├─ grouped W1 -> gate [R,I]
   └─ grouped W3 -> up   [R,I]

hidden = silu(gate) * up

hidden [R,I]
   └─ grouped W2 -> sorted_y [R,H]
```

### 12.1 为什么 gate 和 up 可以共享调度思路

二者具有相同：

- sorted_x；
- expert_ids；
- M tile metadata；
- K=H；
- N=I。

如果分别启动，当前实现会重复构造 tile metadata。

进阶优化可以复用 M metadata，甚至在一个 kernel 中读取两份权重并计算两个 accumulator。

但融合会增加：

- 寄存器压力；
- 权重读取并发；
- 代码复杂度。

需要先测量 metadata 开销是否值得优化。

### 12.2 W2 的不同点

W2 的 K=I、N=H，因此 N grid 和 K 循环改变。

可以复用 expert offsets 和 M tile 行映射，但不能原样复用所有 launch 参数。

---

## 13. Unpermute 的可逆性

确定性路径创建：

```text
by_slot [T,K,H]
weight_by_slot [T,K]
```

然后使用：

```python
by_slot[source_tokens, source_slots] = sorted_y
weight_by_slot[source_tokens, source_slots] = row_weights
```

对本章例子：

```text
by_slot[0,0] = sorted_y[2]  # expert 2
by_slot[0,1] = sorted_y[0]  # expert 0
by_slot[1,0] = sorted_y[3]  # expert 2
by_slot[1,1] = sorted_y[1]  # expert 1
```

权重也按完全相同坐标写回。

最终：

\[
out_t=\sum_k by\_slot_{t,k}\cdot weight\_by\_slot_{t,k}.
\]

### 13.1 一个真实 bug 的教训

开发过程中曾错误地执行：

```python
weights = row_weights.reshape(T,K)
```

`row_weights` 已按 expert 排序，不能直接 reshape 回原 slot 顺序。

这会导致第 1 节例子中的权重错配：

- expert 0 的输出可能乘 expert 2 的权重；
- 每条输出仍 shape 正确；
- 某些均匀权重测试甚至可能通过。

修复方式是让权重与输出走完全相同的 inverse permutation，并保留回归测试。

---

## 14. 确定性与低内存路径

### 14.1 确定性路径

显存额外构造：

\[
T K H
\]

个激活元素，再沿 K 求和。

优点：

- 原 slot 位置明确；
- reduction 维度固定；
- 调试容易；
- 适合 CUDA Graph 的固定 shape。

缺点：

- top-k 大时 workspace 明显增加；
- 需要额外写读。

### 14.2 低内存路径

直接：

```python
out.index_add_(0, source_tokens, sorted_y * row_weights)
```

额外输出主要是 `[T,H]`。

但同一 token 的多个 route 累加顺序可能受实现影响。

### 14.3 “确定性”的准确含义

本仓库只表达同软硬件和配置下的 reduction 策略，不承诺：

- 跨 GPU 架构 bitwise 一致；
- 跨 PyTorch/Triton 版本一致；
- 不同 tile 配置一致；
- reference 与 Triton bitwise 一致。

---

## 15. 容量与丢弃不是一个纯粹的性能参数

设某专家收到 5 个 route，capacity=3。

参考 `apply_expert_capacity` 保留原顺序前 3 个，其余：

- dropped mask 置 true；
- weight 置 0。

输出因此改变。

### 15.1 必须报告的指标

\[
drop\_rate=\frac{\text{dropped routes}}{T K}.
\]

还应报告：

- 每专家 drop；
- 受影响 token 数；
- 是否对某些 token 的全部 route 都被丢弃；
- 丢弃后是否重新归一化剩余权重。

### 15.2 容量不足与性能提升的关系

减少 capacity 可能降低：

- 峰值 workspace；
- 本地 GEMM 计算；
- 通信压力。

但这种“加速”伴随模型语义变化，不能与无丢弃优化直接比较。

---

## 16. EP 的双 rank 手算

设：

```text
world_size P = 2
global experts E = 4
local_experts = 2
```

专家归属：

| rank | 全局专家 |
|---:|---|
| 0 | 0,1 |
| 1 | 2,3 |

一条 route 的转换：

```text
destination = global_expert // 2
local_expert = global_expert % 2
```

示例：

| global expert | destination | local expert |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 2 | 1 | 0 |
| 3 | 1 | 1 |

### 16.1 一个路由集合

假设原 rank 的 flat expert ids 为：

```text
[0,3,1,1,2,3]
```

destination 为：

```text
[0,1,0,0,1,1]
```

目标 0 的 ordinal：

```text
routes at positions 0,2,3 -> ordinal 0,1,2
```

目标 1 的 ordinal：

```text
routes at positions 1,4,5 -> ordinal 0,1,2
```

这些 ordinal 决定每个 route 在对应 All-to-All chunk 中的位置。

---

## 17. 静态 ordinal 为什么可以替代 nonzero

一种直观打包方式是：

```python
positions = torch.nonzero(destination == rank)
```

但它产生 host 需要处理的动态大小，并可能带来同步。

当前实现用 one-hot 前缀和：

1. 将 destination 编成 `[P,R]`；
2. 沿 route 维 cumsum；
3. 减 1 得到 exclusive prefix；
4. 用 `[route,destination]` 取回每个 route 的 ordinal。

所有输出 shape 由 P 和 R 决定。

### 17.1 Trash slot 的作用

每个目标 chunk 有 `capacity+1` 行：

```text
0 .. capacity-1  有效位置
capacity         trash
```

若 ordinal 超出容量，映射到 trash。

trash 的 source 和 weight 最终被显式重置为空，防止多个越界 route 的重复写入留下任意一个有效结果。

### 17.2 默认 capacity=R 为什么无丢弃

任一 destination 最坏收到本 rank 的全部 R 个 route，所以 capacity=R 保证 ordinal 不会越界。

这不是说全网每 rank 最多只有 R 个输入，而是每个发送 chunk 的最坏大小。

---

## 18. Dispatch 与 Combine 的方向

### 18.1 Dispatch

原 rank 构造：

```text
send_x[destination, ordinal]
send_expert[destination, ordinal]
send_weight[destination, ordinal]
```

All-to-All 后，专家 rank 的 receive chunk 按 source rank 排列。

### 18.2 Local compute

本地 expert id 已经转为 `[0,local_E)`，所以只需本地 w1/w2/w3。

padding 行的 weight=0，即使默认映射到 expert 0，也不会影响输出。

### 18.3 Combine

专家 rank 将 local_y 按相同 chunk 布局发送回去。

原 rank 收到的 `(source_expert_rank,ordinal)` 与原发送位置一一对应，因此原 rank 自己保存的 `send_source` 就能恢复 flat slot。

source id 不需要额外经过网络往返。

---

## 19. 通信量的估算方法

设：

- R=T*K；
- chunk 宽度 C+1；
- hidden=H；
- 激活元素 b 字节。

单个发送 rank 的 X buffer 元素量级为：

\[
P(C+1)H.
\]

字节量约为：

\[
P(C+1)Hb.
\]

还需考虑：

- expert id；
- route weight；
- combine 的 Y；
- 多缓冲 workspace；
- collective 实现对定长 chunk 的实际传输方式。

### 19.1 一个纯示例计算

仅用于展示公式，不代表实测：

```text
P=8
R=1024
C=1024
H=4096
b=2 bytes
```

单方向 X buffer 约为：

\[
8\cdot1025\cdot4096\cdot2\ \text{bytes}\approx64.1\ \text{MiB}.
\]

这解释了为什么默认无丢弃实现清晰但通信开销很大。

实际性能还取决于网络、消息协议和有效负载，不应把该 buffer 公式直接当成实测网络字节。

---

## 20. 负载倾斜的三个观察层级

### 20.1 Router 层

```text
expert_counts
max/mean
active_experts
```

它们描述全局分布。

### 20.2 Rank 层

需要每个 rank 记录：

- 发出的 routes/destination；
- 收到的 routes/source；
- 本地每专家 counts；
- padding 比例；
- capacity overflow。

全局均匀不代表每个 rank 均匀，反之亦然。

### 20.3 时间线层

需要区分：

- pack kernel；
- dispatch collective；
- 等待最慢 rank；
- 本地 grouped GEMM；
- combine collective；
- unpermute。

一个 rank 的 local GEMM 很快，可能只是因为它在等另一个 rank 的热点专家。

---

## 21. 通信计算重叠的正确事件关系

设有两个 microbatch，可以使用：

```text
compute stream: pack0 -> local0 -> combine0 -> pack1 ...
comm stream:          dispatch1 ------------>
```

正确依赖需要事件：

1. pack1 完成后记录 event_pack1；
2. comm stream 等待 event_pack1 再 dispatch1；
3. dispatch1 完成记录 event_dispatch1；
4. compute stream 在 local1 前等待 event_dispatch1；
5. buffer 复用前记录通信完成事件。

### 21.1 为什么不能只加另一个 stream

如果 comm stream 不等待 pack1，它可能读取尚未写完的 buffer。

如果 compute stream 不等待 dispatch1，它可能计算旧数据。

如果下一轮 pack 覆盖正在通信的 buffer，即使计算输出正确一次，也属于竞争。

### 21.2 为什么当前版本不声称 overlap

当前 EP 代码是单 stream 可读实现，没有完整多缓冲和 event 协议。

文档提供设计，但不把未实现的重叠写成已有优化。

---

## 22. EP 与 TP 组合时的额外问题

如果每个专家内部还做 Tensor Parallel：

- w1/w3 可能按 intermediate 维列切；
- w2 可能按 intermediate 维行切；
- 每个 EP rank 内还存在 TP group；
- local grouped GEMM 后可能需要 TP AllReduce。

此时通信层级变成：

```text
EP dispatch
  -> local TP expert compute / TP collective
  -> EP combine
```

process group 不能混用：

- EP group 决定 token 发往哪里；
- TP group 决定单个专家矩阵如何切；
- DP group 决定哪些副本需要梯度同步。

推理虽不做梯度同步，仍需明确权重 shard 属于哪个坐标。

---

## 23. 分布式测试为什么必须与单进程参考对照

仅检查“两个 rank 都跑完”无法发现：

- global/local expert id 混淆；
- source slot 错位；
- combine 方向反转；
- padding 权重非零；
- 某 route 被发送两次；
- 某 route 被静默丢弃。

`tests/test_expert_parallel.py` 的方法：

1. 两个 rank 使用相同种子构造完整全局权重；
2. 每 rank 只复制自己的专家 shard；
3. 使用同一全局 top-k ids 和 weights；
4. EP 前向；
5. 单进程 `moe_reference` 使用完整专家权重；
6. 比较两条输出。

这种对照可以直接验证全局数学语义，而不仅是集合通信是否返回。

---

## 24. 常见故障与定位

### 症状一：只有 top_k=1 正确

重点检查：

- source_slots 是否保存；
- unpermute 是否只按 token 赋值而未按 slot；
- combine 是否意外覆盖而不是求和。

### 症状二：均匀权重正确，随机权重错误

重点检查排序后的 weight 是否被错误 reshape，以及 EP 中 weight 是否在 dispatch/local/combine 被重复乘。

### 症状三：world_size=1 正确，多 rank 错误

检查：

- global 到 local expert id；
- destination 计算；
- chunk 的 source/destination 顺序；
- 权重 shard 是否对应相同全局专家。

### 症状四：小 capacity 时结果随机

检查 trash 行是否被清空，以及 overflow 是否被显式报告。

### 症状五：CUDA Graph capture 失败

检查：

- 是否有 `.item()`；
- 是否使用动态 nonzero；
- collective 是否支持当前 capture 环境；
- 地址、capacity 和 world size 是否固定；
- 是否在 warm-up 中完成所有初始化。

---

## 25. 性能优化决策顺序

### 第一步：先消除语义浪费

- 是否对所有专家做了不必要计算？
- 是否重复构建 metadata？
- 是否使用默认 R capacity 导致大量 padding？
- 是否重复发送不必要 metadata？

### 第二步：判断本地 GEMM 是否瓶颈

看：

- 每专家 M 是否过小；
- tile padding 是否过大；
- grouped kernel 是否比多个小 GEMM 更好；
- W1/W3 是否值得融合。

### 第三步：判断通信是否瓶颈

看：

- 有效 payload；
- 固定 chunk padding；
- 最慢 destination；
- 节点内/节点间比例；
- collective wait。

### 第四步：最后才调 tile

如果 80% 时间在 All-to-All 等待，把 grouped GEMM 提升 10% 只能改善局部，不会解决尾延迟。

---

## 26. 推荐练习

### 练习 1：手工构造 permutation

使用第 1 节路由，写出 order、source_tokens、source_slots 和 sorted expert ids，再运行代码核对。

### 练习 2：构造 tile metadata

改变 counts 和 BLOCK_M，预测 tile_expert/tile_rows。

至少包含一个空专家和一个只有一行的尾 tile。

### 练习 3：证明 grouped mask 的必要性

把 `mask_m` 错改为 `offs_m<R`，观察哪个专家被污染。

### 练习 4：比较两种 unpermute

使用随机权重和 top_k=4，比较输出、显存和重复执行差异。

### 练习 5：构造 EP 热点

让 90% route 去同一 destination，记录每 rank 本地计算与集合等待。

### 练习 6：设计 variable-split 版本

说明需要交换哪些 counts，哪里会产生 host 同步，以及为什么可能仍然比定长 buffer 更快。

---

## 27. 本章最终检查表

完成后应能回答：

- top-k sort 和 expert argsort 的目的有何不同？
- 为什么 renormalize 是模型语义而不是实现细节？
- 为什么向量化全专家可能增加 E/K 倍计算？
- 为什么 grouped GEMM 要求 expert ids 连续分段？
- 为什么 M mask 必须使用 expert_end？
- 为什么 row_weights 不能直接 reshape 回原 top-k 形状？
- 为什么确定性 unpermute 需要额外 T*K*H workspace？
- 为什么容量优化必须与 drop rate 一起报告？
- 为什么静态 ordinal 可以避免 nonzero？
- 为什么 source id 不必在 combine 时再传回？
- 为什么全局负载均匀仍可能出现 rank 等待？
- 为什么通信重叠首先是事件和生命周期问题，其次才是 stream 数量？

只有这些不变量都清楚，继续优化 grouped GEMM 或替换 collective 才不会把 MoE 变成无法解释的黑盒。
