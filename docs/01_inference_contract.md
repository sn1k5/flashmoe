# 01｜推理框架真正需要什么样的 Kernel

## 1. 数学正确只是第一行

一个能接入 vLLM、SGLang、TensorRT-LLM 或自研 serving 的算子，通常需要同时满足以下约束。不同框架命名不同，但工程问题一致。

| 类别 | 要求 | 本仓库落点 |
|---|---|---|
| 数据布局 | 明确 BSHD/THD、stride、contiguous 要求，不猜输入 | `contracts.py` 全部公共入口 |
| 序列元数据 | prefill varlen 使用 `cu_seqlens` 与 `max_seqlen`；decode 常需 KV cache 元数据 | `flash_attention_varlen`；paged KV 在集成文档说明 |
| 注意力变体 | causal、GQA/MQA、softmax scale、LSE | dense/varlen API 与 Triton kernel |
| 数值 | FP16/BF16 输入，FP32 累加；稳定 softmax；容差按 dtype | reference、tests |
| Stream | 在调用者当前 stream 上排队，不创建默认 stream 竞争 | Triton launch 与 C++ 扩展约定 |
| 同步 | 热路径避免 `.item()`、`.cpu()`、隐式设备同步 | grouped metadata 使用定上界 grid |
| 内存 | 输出/workspace 生命周期明确，避免隐藏的巨大临时矩阵 | online softmax、可选确定性 MoE workspace |
| Graph | 静态 shape/指针/配置；capture 中禁止 host 同步与 autotune | `InferenceAttention` 固定配置；定容量 EP 路径 |
| 可配置性 | graph 外选择 tile，graph 内不 autotune | `AttentionConfig`、`GroupedGemmConfig` |
| 可诊断性 | 参数错误要早、信息要可读；NaN/OOM 不靠静默回退 | contracts 与 tests |
| 确定性 | 提供确定性与原子累加模式，说明 bitwise 限制 | MoE `deterministic=True/False` |
| 分布式 | process group、rank、容量、通信/stream 语义明确 | `expert_parallel.py` |
| 可构建 | Python fallback 与原生扩展解耦，依赖可选 | `pyproject.toml`, `setup.py` |

## 2. Prefill 和 decode 不是同一个优化问题

- **Prefill**：Q  token 多，Q/K/V 矩阵规则，容易填满 tensor core；重点是 tiling 和流水线。
- **Decode**：每层通常只有少量 Q token，KV 很长；重点是 KV HBM 流量、分页 cache、split-KV 和 launch 开销。
- 本仓库的完整 dense/varlen 内核用于讲清 online softmax 与 prefill。decode 的 paged KV 不能简单把 `block_table` 塞进 prefill kernel 就算完成，因此不声称已覆盖生产级 paged decode；`09_integration.md` 给出必须补齐的接口和 split-KV 归并公式。

## 3. 输入输出契约

### Dense BSHD

- Q: `[batch, q_heads, q_seq, head_dim]`
- K/V: `[batch, kv_heads, kv_seq, head_dim]`
- 输出: 与 Q 同 shape/dtype；`q_heads % kv_heads == 0`。
- Q/K/V 可以非连续，但优化入口默认拒绝非连续，而不是在 kernel 内偷偷复制。参考入口支持 PyTorch 广播语义之外的显式 GQA 展开。

### Varlen THD

- Q: `[total_q, q_heads, head_dim]`
- K/V: `[total_k, kv_heads, head_dim]`
- `cu_seqlens_q/k`: int32，长度为 `batch+1`，首项为 0，单调不减，末项等于 total。
- 同一 batch 的 Q/K 由各自区间定位，不把 padding 引入计算。

### MoE

- X: `[tokens, hidden]`；top-k ids/weights: `[tokens, top_k]`。
- 专家使用 SwiGLU：`down(silu(gate(x)) * up(x))`。
- 输出合并按路由权重求和；顶层 router 是否对 top-k 权重重新归一化必须显式配置。

## 4. 推理集成的最低验收清单

1. 同一随机输入，与 FP32/FP64 参考比较，覆盖空行、极短序列、非均匀 varlen、GQA。
2. 在非默认 stream 执行并用事件验证依赖，不调用全局同步修复竞态。
3. warm-up 后再 capture graph；地址、shape、tile 配置固定。
4. Nsight 时间线中不应出现来自元数据的意外 `cudaMemcpy DtoH` 和同步。
5. MoE 记录每专家 token 数、padding 率、丢弃率、每 rank 通信量和负载偏斜。
6. 对不支持的 shape/dtype 明确报错；回退策略由调用者选择并记录，不在底层偷偷换语义。

## 5. 生产化仍然需要的工作

分页 KV、FP8、滑动窗口、ALiBi、cross-attention cache、split-KV persistent decode、Hopper TMA/WGMMA、Blackwell 特性、通信计算 overlap、按硬件调优的 config DB 都是独立工作。本仓库会说明其算法与接入点，但没有实现或实测的部分不列入“已支持”。
