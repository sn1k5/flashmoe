# 02｜数值、稳定 Softmax 与验证容差

## 1. Baseline 公式

对单个 query：

\[
s_j = \frac{q k_j^\top}{\sqrt d},\qquad
p_j = \frac{e^{s_j}}{\sum_l e^{s_l}},\qquad
o = \sum_j p_j v_j.
\]

直接 `exp(s)` 在大正数时溢出。稳定形式先减最大值：

\[
m=\max_j s_j,\qquad p_j=\frac{e^{s_j-m}}{\sum_l e^{s_l-m}}.
\]

## 2. Online softmax 的增量更新

处理第 \(t\) 个 KV tile，维护已见元素的最大值 \(m\)、归一化项 \(l\) 和未归一化输出 \(a\)。新 tile 的最大值为 \(b\)：

\[
m'=\max(m,b),\qquad
\alpha=e^{m-m'},
\]

\[
l'=\alpha l+\sum_j e^{s_j-m'},\qquad
a'=\alpha a+\sum_j e^{s_j-m'}v_j.
\]

最终 \(o=a/l\)，log-sum-exp 为 \(m+\log l\)。关键是 `acc` 始终保存**未归一化**结果；每个 tile 内不要提前除以局部和。

## 3. 全 mask 行

causal 或变长边界可能让某行没有任何有效 key。代码将 `l==0` 的分母替换为 1，因此输出 0；LSE 保持 `-inf`。若直接执行 `exp(-inf - -inf)` 会产生 NaN，Triton 代码使用安全最大值和显式 masked score 处理这一情形。

## 4. 精度约定

- Q/K/V 可为 FP16/BF16；QK 和 PV 的输入按 tensor core 要求转换，running max、`l`、`acc` 为 FP32。
- PyTorch reference 默认在 FP32 中计算 softmax 与输出，以避免把参考自身误差误判为 kernel 错误。
- FP16/BF16 的输出舍入仍会发生；容差随 head_dim、序列长度和输入分布变化。
- `allow_tf32` 只影响 FP32 dot 路径，不应与真正的 FP32 IEEE 结果混为一谈。

建议起点（不是跨硬件保证）：FP16 `atol=2e-2, rtol=2e-2`，BF16 `atol=4e-2, rtol=4e-2`。长序列和极端 scale 要同时看最大绝对误差、相对误差和 NaN 数量。

## 5. Router 数值

router softmax 同样减最大值。top-k 后是否 `renormalize` 会改变输出尺度，不是无关注释。辅助负载均衡损失使用

\[
L=N\sum_e f_e P_e,
\]

其中 \(f_e\) 是分配到专家 e 的 token 比例，\(P_e\) 是 router 给专家 e 的平均概率。推理只计算路由，不应被迫构造训练辅助损失。

## 6. 非确定性来源

- MoE unpermute 的 atomic/index_add 累加顺序；
- split-KV 的归并顺序；
- TF32、autotune 选择不同 reduction 顺序；
- 分布式通信本身通常不改变逐元素数学顺序，但本地 grouped tile 和配置可能改变。

“确定性”在本仓库指同硬件、同软件栈、同配置下尽量可重复，不承诺跨 GPU、跨 dtype 或跨后端 bitwise 一致。
