# 07｜MoE：从专家循环到 Grouped GEMM

对应代码：

- 路由：`src/flashmoe/moe/router.py`
- L0/L1：`src/flashmoe/moe/reference.py`
- L2/L3：`src/flashmoe/moe/grouped.py`
- 组合：`src/flashmoe/moe/api.py`

## L0｜先明确 SwiGLU 与路由语义

专家 \(e\) 的计算为：

\[
g_e=xW_{1,e}^T,\qquad u_e=xW_{3,e}^T,
\]

\[
y_e=(\operatorname{SiLU}(g_e)\odot u_e)W_{2,e}^T.
\]

token \(t\) 的最终输出：

\[
o_t=\sum_{(e,w)\in\operatorname{TopK}(r_t)}w_{t,e}y_{t,e}.
\]

`moe_reference` 对每个专家找出其 `(token, slot)`，计算后 `index_add` 回输出。代码慢但完整覆盖空专家、top-k>1、重复 token 和路由权重。

### Router 的两个容易混淆的 softmax

1. 对全部专家 logits 做 softmax，得到概率；
2. 取 top-k 后，可选地对 k 个权重重新归一化。

`renormalize` 是显式参数。它影响输出尺度，不应因性能优化被偷偷改变。

## L1｜向量化不等于减少计算

`moe_vectorized` 一次计算所有 token 对所有专家的 gate/up/down，再用 mask 选择。它消除了 Python 专家循环，却把计算量从近似 \(T\times K\) 个专家输入增加到 \(T\times E\)。

专家少且路由极密集时可能尚可；典型稀疏 MoE 中 E 大、K 小，浪费非常明显。这个阶段说明“用了批量矩阵乘”并不自动代表更优。

## L2｜Permute 把不规则路由变成规则分段

`permute_tokens` 将 `[T,K]` 路由展开为 `R=T*K` 行，再按 expert id 稳定排序：

```text
original route: (token_id, slot_id, expert_id, weight)
                  │ argsort(expert_id)
                  ▼
sorted_x[R,H], expert_ids[R], source_tokens[R], source_slots[R]
```

排序后，同一专家的行连续。三次 grouped linear 分别是：

1. sorted_x × W1[e] → gate；
2. sorted_x × W3[e] → up；
3. `silu(gate)*up` × W2[e] → sorted_y。

`unpermute_tokens` 根据 source 元数据恢复原 token 并乘权重。任何 grouped GEMM 优化都不能丢失 source slot，否则 top-k 路由可能写回错误位置。

## L3｜Grouped GEMM 的 tile 映射

普通 GEMM 的 grid 只由 M/N 决定；grouped GEMM 还必须知道每个 M tile 属于哪个专家、从哪个排序行开始。`build_grouped_tiles` 生成：

- `expert_offsets[E+1]`：每个专家在排序行中的区间；
- `tile_expert[max_tiles]`：每个 M tile 的专家；
- `tile_rows[max_tiles]`：该 tile 的起始全局行。

最大 tile 数使用静态上界：

\[
\sum_e \left\lceil \frac{\text{count}_e}{B_M}\right\rceil < R+E.
\]

所以分配 `R+E` 个 tile 描述并启动固定上界 grid。无效 tile 的 `expert==E`，kernel 立即退出。这避免了读取实际 tile 数的 host 同步，但极端不均匀路由下可能有许多空 CTA；生产可用 device-side persistent scheduler 或框架预计算元数据改进。

### Kernel 内部的 K 循环

`_grouped_gemm_kernel` 每个程序计算 `BLOCK_M×BLOCK_N`：

- M mask 必须同时限制在当前专家的 `expert_end`，不能只限制 R；
- N/K mask 支持不能整除的维度；
- W 按专家 base 加 `[N,K]` tile 读取；
- acc 为 FP32，最后转换输出 dtype。

三次 grouped GEMM 各自创建 tile metadata，这是清晰版本的额外开销。一个合理进阶是路由排序后复用 metadata，但 W2 的 N/K 改变，M tile/offsets 可以复用，N grid 需要重算。

## 合并的确定性与显存交换

- `deterministic=True`：构造 `[T,K,H]`，按 `(source_token,source_slot)` 写入，再对 K 求和。额外显存清晰、顺序固定。
- `deterministic=False`：直接按 token `index_add`，节省 K 倍中间输出，但累加顺序可能变化。

这里不宣称原子路径在所有硬件上“不确定”，也不宣称确定性路径跨设备 bitwise 一致；开关表达的是 reduction 策略。

## 容量、丢弃与负载倾斜

`apply_expert_capacity` 是参考容量过滤器，按原始路由顺序保留每专家前 C 个 route。容量越小，峰值 workspace 越可控，但丢弃会改变模型输出。必须同时报告：

\[
\text{drop rate}=\frac{\text{被丢弃 route 数}}{T\times K}.
\]

只报“没有 OOM”而不报 drop rate，是错误的性能结论。`routing_statistics` 输出每专家 route 数和 `max/mean`，用于解释 grouped tile 的尾部和 EP 的通信倾斜。

## 逐级验收

| 阶段 | 对照 | 额外观察 |
|---|---|---|
| L0 | 手工小矩阵 SwiGLU | 权重 scale、top-k 合并 |
| L1 | L0 输出 | FLOPs 随 E 增长 |
| L2 | L0 输出 | permutation 可逆、空专家 |
| L3 | L0/L2 输出 | tile padding、寄存器、metadata 开销 |
| EP | 单进程等价全局专家 | 通信量、drop、rank 偏斜 |
