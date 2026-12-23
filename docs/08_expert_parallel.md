# 08｜MoE 分布式专家并行：通信也是算子的一部分

对应代码：`src/flashmoe/moe/expert_parallel.py`。

## 1. EP 与其他并行维度

- **DP**：复制模型，切分 batch；不减少单副本专家权重。
- **TP**：把一个矩阵乘按行/列切到多卡，通常需要 AllReduce/AllGather。
- **EP**：不同 rank 持有不同专家，token 按路由移动到专家所在 rank。
- **PP**：不同层放不同 rank，传输层间激活。

实际系统可组合 DP×TP×EP×PP。本仓库专注 EP 的 dispatch、local expert 和 combine，不把 attention TP 的通信混进同一个例子。

## 2. 一次 EP 前向的五个阶段

设全局 E 个专家，world size 为 P，每 rank 持有 `E/P` 个：

1. **Router**：每个 rank 得到本 rank tokens 的全局 expert ids。
2. **Pack**：将全局 id 转为 `destination = expert_id / local_E` 和 `local_expert = expert_id % local_E`。
3. **Dispatch All-to-All**：发送 X、local expert id、路由权重。
4. **Local grouped MoE**：只调用本 rank 的专家。
5. **Combine All-to-All + top-k sum**：按原 route slot 返回并合并。

代码不需要把 source id 发到专家 rank：返回 chunk 的顺序与原发送 chunk 相同，原 rank 保留的 `send_source` 即可定位。

## 3. 静态 ordinal pack：为什么没有 nonzero

对每个 destination 做 one-hot 前缀和，得到 route 在该目标中的序号：

```text
ordinal = destination_exclusive_prefix[route]
linear_index = destination * (capacity + 1) + min(ordinal, capacity)
```

所有 shape 由 `T,K,P,capacity` 决定，没有 host 动态大小。每块最后一行是 trash slot：越界 route 和空位不会影响有效输出，溢出由 `last_overflow` 显式暴露。默认在可能溢出时同步检查并抛错；关闭检查意味着调用者已接受丢弃并在 graph 外读取统计。

## 4. 默认无丢弃的代价

默认 `capacity=T*K`，因为任一 rank 最坏可能收到全部 route，所以严格无丢弃。但每对 rank 的 buffer 都是该容量，通信消息和 padding 很大。这个实现用于**验证语义和静态 shape**，不是通信最优实现。

设 hidden 为 H、激活 b 字节，忽略元数据，单次 dispatch 的原始发送 buffer 量级为：

\[
P(TK+1)Hb.
\]

实际网络有效负载与固定 buffer 不同，但许多 collective 会按定长 chunk 通信，所以不能把 padding 当成免费。生产方案常用：

- 根据历史路由设置每专家/每 rank capacity；
- variable-split All-to-All，以 host 元数据同步换更少字节；
- 非对称/层次化 collective；
- 显式 dropless 动态分配或显式 drop 策略。

比较时必须统一是否允许 drop。

## 5. 负载均衡至少有三层

1. **计算**：某专家 route 多，本地 grouped GEMM 更慢；
2. **通信**：某 destination 的消息更大或定长 padding 更多；
3. **同步**：All-to-All 等待最慢 rank，局部空转不会显示为 kernel 时间。

只看单专家 GEMM TFLOP/s 会漏掉第 3 项。`routing_statistics` 的 max/mean 是最简单指标，还应记录每 rank 的 received route、有效通信字节和 wait 时间。

## 6. 通信与计算重叠的正确切分

可流水处理多个 microbatch：当 microbatch 1 在本地专家计算时，microbatch 2 dispatch。需要：

- 独立通信 stream 与计算 stream；
- event 表达输入就绪和 buffer 可复用，而非全局 `device.synchronize()`；
- collective 与 NIC/NVLink 拓扑匹配；
- workspace 多缓冲，防止下一轮覆盖仍在通信的数据。

不能简单在另一个 stream 调 All-to-All 就声称 overlap；缺 event 会产生数据竞争，共享同一 buffer 也会破坏正确性。本仓库当前为单 stream 可读版本，不伪造 overlap 加速。

## 7. 非均匀专家与高级路由

当前要求 E 能被 P 整除、每 rank 专家数相同。真实系统还需考虑：

- 专家副本（hot expert replication）；
- 分层 EP：节点内 NVLink、节点间 RDMA 使用不同路径；
- 共享专家与稀疏专家融合；
- EPLB/专家放置迁移；
- router aux loss、z-loss 与训练态路由抖动；
- 故障时 collective 的超时和恢复。

这些改变的是 placement/schedule，不改变本地 SwiGLU 数学，因此应与 grouped kernel 解耦。

## 8. 分布式测试

`tests/test_expert_parallel.py` 使用 gloo 双进程：每 rank 使用相同全局 top-k ids，将全局专家权重切分，EP 输出与单进程参考比较。覆盖非均匀路由和容量溢出。NCCL GPU 测试需要多卡环境，不能用单卡模拟后声称通过。

CUDA Graph 只建议默认无丢弃且所有 shape/地址固定的路径。`check_capacity` 的 `.item()` 在可能溢出时会同步，capture 前应完成容量验证。
