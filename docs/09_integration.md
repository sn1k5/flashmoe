# 09｜推理框架接入：API、Stream、Graph 与 KV Cache

## 1. 推荐的接入层次

```text
model runner
  ├─ 构造/复用 cu_seqlens、block_table、slot_mapping
  ├─ 选择离线调优的静态 config
  ├─ 拥有 KV cache 和 workspace 生命周期
  ▼
framework adapter（薄层，无数学）
  ▼
flashmoe public API / custom op
  ▼
Triton 或原生 kernel（当前 stream）
```

`src/flashmoe/integration/runtime.py::InferenceAttention` 只保存 causal/backend/config，不拥有 KV cache。`SwiGLUMoE` 拥有专家和 router 权重，方便做端到端正确性示例；真正框架通常已有自己的 parameter/shard 管理，应直接调用函数式 API。

## 2. 不要在热路径隐式做什么

- 不用 `.contiguous()` 悄悄复制所有输入；优化 API 要求调用者满足布局。
- 不读取 GPU metadata 决定 host grid；grouped GEMM 用固定上界。
- 不在 capture 内 autotune；第一次编译和 config 选择在 warm-up 完成。
- 不捕获异常后静默切换成不同语义；能力不支持时明确报错。
- 不使用 `torch.cuda.synchronize()` 作为计时或正确性的内部补丁。

## 3. Custom op 与 ABI

`csrc/cuda/attention_ext.cpp` 展示最小 pybind 扩展。生产框架更推荐注册带 schema 的 `TORCH_LIBRARY` custom op，以便 `torch.compile`、fake tensor、CUDA graph 和 dispatcher 正确处理；还要明确：

- 输出是否新分配；
- 是否原地修改 KV cache；
- view/aliasing 与 autograd 标记；
- CUDA stream、device guard；
- C++ ABI 与 PyTorch/CUDA 版本匹配。

本仓库原生扩展聚焦教学，不宣称已经提供所有 dispatcher/fake 实现。

## 4. CUDA Graph 示例

`examples/cuda_graph.py` 展示标准顺序：

1. 在 side stream warm-up，触发 Triton JIT；
2. 静态输入地址与输出分配；
3. capture 一次 launch；
4. replay 前只复制静态输入，不改变 shape/config；
5. 比较 replay 输出与 eager。

动态 `max_seqlen`、新设备指针和 autotune 都可能使 graph 失效。MoE 的 deterministic unpermute 形状固定，但需要确保 top-k ids 不改变 host 逻辑；本仓库 grouped grid 只依赖静态 R/E/N，因此符合这个方向。

## 5. Paged decode 需要新增什么

生产 decode 接口通常至少包含：

```text
q[num_tokens, q_heads, head_dim]
k_cache/v_cache[num_blocks, block_size, kv_heads, head_dim]
block_table[num_seqs, max_blocks_per_seq]
seq_lens[num_seqs]
slot_mapping[num_tokens]        # 当前 token 写 cache 的物理位置
```

写入 cache 和读取历史 KV 的内存序必须一致。长 KV 用 split-KV 产生 partial `(m,l,acc)`，再按 `04` 章公式归并。workspace 要按最大 split 数预分配，归并 reduction 顺序决定是否可重复。本仓库明确把这些列为下一步，而不是让 dense API 假装接收 block_table。

## 6. vLLM/SGLang 风格薄适配器

`examples/framework_adapter.py` 不导入具体框架，展示适配器应完成的转换：

- 将框架元数据原样传给 varlen API；
- 将模型权重布局映射为 `[E,I,H]`、`[E,H,I]`；
- 固定 backend/config；
- 对不支持功能在模型加载时失败，而非请求处理中回退。

实际接入需继承该框架的 Attention/MoE layer 基类，并使用它的 process group、graph runner 和 cache allocator。

## 7. 验收与性能报告

每次集成都保留四组结果：reference 数值、单 kernel、端到端 layer、分布式 serving。报告硬件、软件版本、batch/seq/head、路由直方图、是否 capture、是否包含通信。一个 kernel 在 microbenchmark 中更快，不代表 serving 吞吐更高；排队、调度与通信可能主导端到端指标。
