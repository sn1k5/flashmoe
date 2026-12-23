# 03｜读 Kernel 前必须建立的 GPU 直觉

## 1. 一次计算的时间不只由 FLOPs 决定

简化 Roofline：

\[
t \ge \max\left(\frac{\text{FLOPs}}{\text{峰值 FLOP/s}},\frac{\text{DRAM 字节数}}{\text{有效带宽}}\right).
\]

算术强度为 FLOPs/byte。强度低时增加 tensor core 利用率未必有效，因为数据来不及喂入；强度高时才值得深入流水线、MMA 和寄存器分配。FlashAttention 的关键不是减少 QK/PV 的数学 FLOPs，而是避免把巨大分数矩阵写入再读回 HBM。

## 2. 内存层级的优化问题

| 层级 | 教学关注点 | 常见失误 |
|---|---|---|
| HBM/显存 | Q/K/V/O 与通信缓冲区的大流量 | 把 S×S 分数、全专家输出物化 |
| L2 | 跨 CTA 重用、局部性 | 只看理论 HBM 字节，不看实际重用 |
| Shared memory | CTA 内 tile 重用、双缓冲 | bank conflict、过大导致 occupancy 降低 |
| Register | accumulator、fragment、地址计算 | 每线程寄存器过多导致 spill |
| Tensor core | 一个 warp 协作执行 MMA fragment | 把 fragment 当作普通 per-thread 矩阵 |

`nvcc --ptxas-options=-v` 可观察寄存器、shared memory 和 spill。寄存器不是“越多越快”：它可能提升单线程复用，也可能减少同时驻留的 warp。

## 3. CTA、warp 与 tile

- CTA/block 是 shared memory 与 `__syncthreads()` 的协作范围。
- warp 的 32 个 lane 同步执行；MMA 的每个 lane 只持有一个 fragment 的一部分。
- tile 增大可增加数据复用，但增加 shared/register 压力，并对短序列产生更多 padding。
- `BLOCK_M` 改变一个 CTA 负责的 query 行数；`BLOCK_N` 改变每轮看到的 key 列数；`BLOCK_K` 改变 GEMM 归约分段。

## 4. Pipeline 的本质

传统同步过程是“全局载入 → 等待 → 计算”。双缓冲在计算 tile t 时异步载入 tile t+1：

```text
load tile 0 -> commit
for t:
    issue load t+1
    wait tile t
    compute tile t
```

`cp.async` 让全局到 shared 的拷贝不先占满寄存器，但 `commit_group/wait_group` 和 barrier 必须由开发者正确安排。PTX 头文件给出原语，完整 CUDA baseline 则保留简单同步，避免把两个新概念混在一起。

## 5. Occupancy 不是目标本身

高 occupancy 有助于隐藏延迟，但一个精心流水线的低 occupancy kernel 也可能更快。必须同时看：

- achieved occupancy；
- issue slot 利用率；
- DRAM 吞吐；
- tensor pipe 利用率；
- warp stall 原因；
- register spill 和 shared bank conflict。

## 6. 一个有效实验只改变一个主变量

推荐顺序：固定 shape/seed → 验证输出 → 改 tile → 重新编译并记录 config → 测延迟和流量。若同时改 tile、dtype、stream 和输入分布，就无法归因。

进一步阅读不是替代测量：不同架构的 async copy、MMA、cache 和 launch 行为不同，文档只解释源码中可以验证的机制。
