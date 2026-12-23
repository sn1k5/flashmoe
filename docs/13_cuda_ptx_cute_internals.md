# 13｜CUDA、PTX 与 CuTe 深度手册：从线程映射到生成代码

本手册对应：

- `csrc/cuda/attention_baseline.cu`
- `csrc/cuda/attention_ext.cpp`
- `csrc/ptx/mma_sync.cuh`
- `csrc/ptx/mma_microkernel.cu`
- `csrc/cute/cute_gemm.cu`
- `tests/test_cuda_extension.py`

阅读目标是理解“高级语言中的一个矩阵乘”如何逐步变成：

```text
张量坐标
  -> CTA/warp/lane 分工
  -> global/shared/register 数据移动
  -> MMA fragment
  -> PTX 指令
  -> SASS 与硬件执行
```

本仓库刻意保留受限形状的小内核。它们用于验证映射和资源概念，不应被误读为已经覆盖所有架构和输入的生产实现。

---

## 1. CUDA baseline 为什么值得保留

高性能内核经常把多个阶段融合到同一段代码：

- 地址计算；
- 异步拷贝；
- tensor core；
- online softmax；
- 边界 mask；
- 输出布局。

一旦结果错误，很难判断是哪一层出错。

`attention_baseline.cu` 提供两个相反的参考点：

1. `fa_naive_cuda`：阶段分开，但分配巨大 score；
2. `fa_online_cuda`：不分配 score，但每个 query 的同步很多。

二者都不以性能为目标，因此可以用来分别检查数学与同步。

---

## 2. `fa_naive_cuda` 的两阶段执行

### 2.1 第一阶段：一个线程计算一个 score

`score_kernel` 的线性 index 被拆成：

```text
key   = index % k_len
query = (index / k_len) % q_len
head  = (index / (k_len*q_len)) % q_heads
batch = index / (k_len*q_len*q_heads)
```

这相当于把 `[B,Hq,Sq,Sk]` 展开成一维。

线程之间没有依赖，因此不需要 shared memory 或同步。

每个线程沿 head_dim 做标量 FMA：

\[
s_{bhqk}=\text{scale}\sum_d Q_{bhqd}K_{bh_{kv}kd}.
\]

### 2.2 第二阶段：一个线程负责一个 query 行

`softmax_pv_kernel` 对每个 query：

1. 扫描 scores 求最大值；
2. 再扫描一次求归一化项；
3. 对每个输出维度扫描 key 并计算 PV。

这种写法便于检查稳定 softmax，但存在明显问题：

- 一个 query 只有一个线程，并行度不足；
- scores 被多次从全局内存读取；
- V 被不同输出维度反复访问；
- 没有 tensor core。

这些是 baseline 的预期缺点，不应通过删掉 correctness check 来“优化”。

### 2.3 全 mask 行的特殊处理

当所有 score 都是 `-inf` 时：

```text
m = -inf
score - m = -inf - (-inf) = NaN
```

代码在检测到 `isinf(m)` 后直接把该行输出置零并返回。

这个分支不是可有可无的防御代码，而是全 mask 契约的一部分。

---

## 3. `fa_online_cuda` 的 CTA 分工

一个 CTA 负责一个 `(batch, head, query)`。

若 head_dim=64，则启动 64 个线程；若 head_dim=100，则向上取整为 128 个线程。

线程 `threadIdx.x=d` 负责：

- QK 的部分乘积；
- 输出 accumulator 的第 d 维。

shared memory 中保存：

```text
partial[warps]  每个 warp 的 QK 部分和
state[0]        running max
state[1]        alpha
state[2]        当前 key 的概率
state[3]        normalizer
```

accumulator 不放在 shared，而是留在各线程寄存器中。

---

## 4. 一个 key 的同步时间线

对某个 key，执行顺序如下：

| 阶段 | 所有线程 | 仅 lane 0 / thread 0 |
|---|---|---|
| 1 | 计算本地 `q[d]*k[d]` | |
| 2 | warp shuffle 归约 | 每个 warp 的 lane 0 写 partial |
| 3 | `__syncthreads()` | |
| 4 | | thread 0 汇总 partial，更新 m/l/alpha/p |
| 5 | `__syncthreads()` | |
| 6 | 更新自己的 acc | |
| 7 | `__syncthreads()` | |

### 4.1 第一个 barrier 为什么必要

thread 0 必须看到所有 warp 写入的 `partial`。没有 barrier 时，它可能读到上一个 key 的值。

### 4.2 第二个 barrier 为什么必要

其他线程必须等 thread 0 写完 `state[1]` 和 `state[2]` 后才能更新 acc。

### 4.3 第三个 barrier 为什么必要

下一轮会覆盖 `partial` 和 `state`。如果没有尾部 barrier，快的 warp 可能在线程尚未完成当前 acc 更新时进入下一轮并覆盖共享状态。

### 4.4 为什么这个 kernel 不会很快

每个 key 都有多次 CTA 同步，而且 QK 只用一个 CTA 处理一个 query。它无法形成规则的矩阵 tile 流水。

这个例子说明：online softmax 只是减少全局 score 的必要条件之一，并不自动带来高性能。

---

## 5. Warp shuffle 归约的手算

代码：

```cpp
for (int delta = 16; delta > 0; delta >>= 1)
  dot += __shfl_down_sync(0xffffffff, dot, delta);
```

以一个只有 8 个有效值的简化 warp 为例，初始值：

```text
lane: 0  1  2  3  4  5  6  7
x:    a  b  c  d  e  f  g  h
```

delta=4 后，前四项为：

```text
lane0 = a+e
lane1 = b+f
lane2 = c+g
lane3 = d+h
```

delta=2 后：

```text
lane0 = a+e+c+g
lane1 = b+f+d+h
```

delta=1 后：

```text
lane0 = a+e+c+g+b+f+d+h
```

lane 0 因此得到总和。

实际代码使用 32 lane 和 delta=16 开始，原理相同。

### 5.1 mask 参数的意义

`0xffffffff` 表示 warp 中全部 lane 参与。

如果有些 lane 可能退出，不能机械沿用全 mask，否则 shuffle 的参与集合与实际控制流不一致。

本 kernel 中所有线程都进入同一 key 循环，因此该 mask 与代码结构一致。

### 5.2 浮点归约顺序

shuffle 归约不是简单的从左到右累加。它形成树形顺序：

\[
((a+e)+(c+g))+\cdots
\]

这可能与 CPU 顺序累加产生不同舍入误差。数值对照应使用合理容差，而不是默认 bitwise 相等。

---

## 6. 从标量 FMA 到 MMA 的思维变化

标量代码中，一个线程通常理解成：

```text
我负责一个输出元素，并循环 K。
```

MMA 中，一个 warp 共同负责一个输出 tile：

```text
32 个 lane 各持有 A/B/C fragment 的一部分；
一条指令在 warp 级别完成 M×N×K 的小矩阵乘。
```

因此不能再用“这个线程完整拥有第几行第几列”理解所有数据。

正确的问题是：

- 当前 lane 持有哪些元素？
- 哪些 lane 共同覆盖同一行？
- accumulator fragment 与输出全局坐标如何对应？
- 下一条 MMA 需要怎样的输入布局？

---

## 7. `mma.m16n8k16` 指令拆解

`mma_sync.cuh` 中的核心指令为：

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
```

可以按字段阅读：

| 字段 | 含义 |
|---|---|
| `mma` | 矩阵乘加 |
| `sync` | warp 同步执行 |
| `aligned` | 操作数按指令要求对齐和组织 |
| `m16n8k16` | M=16、N=8、K=16 |
| `row.col` | A 行主序逻辑、B 列主序逻辑 |
| `f32.f16.f16.f32` | D、A、B、C 的类型 |

指令计算：

\[
D=A B+C.
\]

本微内核让 C 和 D 使用同一组 accumulator 寄存器，实现跨 K tile 累加。

### 7.1 为什么 B 的内存张量写成 `[N,K]`

PTX 的 `col` 表示逻辑 B 为 K×N 列主序。

在 C/C++ 中，一个 `[N,K]` 行主序数组与 `[K,N]` 列主序数组具有相同的线性索引解释：

\[
B_{\text{logical}}[k,n]=B_{\text{storage}}[n,k].
\]

这正是 kernel 注释要求 `B[N,K]` 的原因。

---

## 8. A fragment 的 lane 映射

定义：

```text
group     = lane / 4   # 0..7
in_group  = lane % 4   # 0..3
```

一个 A tile 为 16×16，但每个 lane 只持有 8 个 half，打包为 4 个 32-bit 寄存器。

| 寄存器 | 行 | 列 |
|---|---|---|
| a0 | group | `2*in_group` 与 `2*in_group+1` |
| a1 | group+8 | 同 a0 |
| a2 | group | a0 的列 +8 |
| a3 | group+8 | a2 的列 |

### 8.1 lane 0

```text
group=0, in_group=0
```

持有：

```text
a0: A[0, 0:2]
a1: A[8, 0:2]
a2: A[0, 8:10]
a3: A[8, 8:10]
```

### 8.2 lane 1

```text
group=0, in_group=1
```

持有：

```text
a0: A[0, 2:4]
a1: A[8, 2:4]
a2: A[0, 10:12]
a3: A[8, 10:12]
```

### 8.3 lane 4

```text
group=1, in_group=0
```

持有：

```text
a0: A[1, 0:2]
a1: A[9, 0:2]
a2: A[1, 8:10]
a3: A[9, 8:10]
```

这张表是检查 PTX kernel 的基础。如果 lane 4 被错误地当成 lane/4 的浮点截断之外的其他分组，整个 fragment 会错位。

---

## 9. B fragment 与 C fragment

### 9.1 B fragment

每个 lane 有两个 32-bit B 寄存器：

- `b0` 对应低 8 个 K 行；
- `b1` 对应高 8 个 K 行。

代码通过 `pack2` 把相邻两个 half 装入一个 32-bit 值。

### 9.2 C fragment

每个 lane 有四个 FP32 accumulator：

| 寄存器 | 输出行 | 输出列 |
|---|---|---|
| d0 | group | `2*in_group` |
| d1 | group | `2*in_group+1` |
| d2 | group+8 | `2*in_group` |
| d3 | group+8 | `2*in_group+1` |

所以输出写回不是简单的 `C[lane]`，而是四个不同坐标。

### 9.3 一个有效的单元测试

测试不应只检查一个输出值。至少应检查：

- 所有 M 行；
- 所有 N 列；
- 两个不同 K tile；
- 一个非对称随机矩阵。

否则 A/B 同时错位时可能碰巧有部分值一致。

---

## 10. K 循环如何形成完整 GEMM

一个 `m16n8k16` 只处理 K=16。

若 K=64，需要四次迭代：

```text
k0=0:  D = A0*B0 + 0
k0=16: D = A1*B1 + D
k0=32: D = A2*B2 + D
k0=48: D = A3*B3 + D
```

 accumulator 始终保留在寄存器中。

这与 FlashAttention 的 online accumulator 是两种不同状态：

- GEMM acc：矩阵乘部分和；
- Attention acc：已按当前 softmax 最大值缩放的未归一化输出。

完整 FA 中两者会同时存在，命名时必须区分。

---

## 11. 为什么需要 `ldmatrix`

手写 `pack2` 的问题：

- 每个 lane 独立生成多个全局地址；
- 全局访问难以形成理想合并；
- 没有利用 CTA 内共享 tile；
- 地址逻辑与 MMA 布局强耦合。

更常见的路径是：

```text
global -> shared tile -> ldmatrix -> register fragment -> mma
```

`ldmatrix_x4` 一次加载四个 8×8、16-bit 元素矩阵，适配相应 fragment。

### 11.1 shared 地址转换

内联 PTX 需要 shared state space 地址，因此使用：

```cpp
__cvta_generic_to_shared(shared_ptr)
```

直接把 generic pointer 强转为整数并不等于完成地址空间转换。

### 11.2 每个 lane 的地址仍需正确

`ldmatrix` 不是“随便给一个 tile 起点，硬件自动理解完整布局”。

开发者仍需保证：

- 每个 lane 提供正确行地址；
- shared 中的元素排列符合预期；
- 对齐满足指令要求；
- x1/x2/x4 与所需 fragment 匹配。

---

## 12. Bank conflict 与 swizzle 的直观理解

把 shared memory 想成多个可并行访问的 bank。

如果一个 warp 中多个 lane 在同一周期访问同一 bank 的不同地址，访问可能串行化。

当矩阵按朴素行主序存储时，为了读取 MMA fragment，某些访问模式可能重复打到相同 bank。

Swizzle 的目标是：

- 保持逻辑张量坐标不变；
- 改变 shared 物理位置；
- 让 copy 写入和 ldmatrix 读取都更容易分散到不同 bank。

### 12.1 Swizzle 不是全局张量重排

它通常只影响 shared tile 的物理布局。

如果把同一个 swizzle 后的地址解释直接用于 global tensor，逻辑坐标会完全改变。

### 12.2 正确优化顺序

1. 先用简单 shared layout 保证正确；
2. 用 profiler 确认 bank conflict 是主要 stall；
3. 加入 swizzle；
4. 重跑所有 fragment 对照；
5. 再测性能。

不要反过来先复制一个复杂 swizzle，再猜测它为什么正确。

---

## 13. `cp.async` 的数据路径

普通同步加载常见形式：

```text
global -> register -> shared
```

异步拷贝的目标是让数据路径和计算更好地重叠：

```text
global -> shared，同时 warp 可执行其他指令
```

`cp_async_16` 展示 16 字节版本。

### 13.1 Commit group 是什么

`cp.async.commit_group` 把此前一组异步拷贝归入一个组。

等待指令可以按组控制，而不是每次只等待单条拷贝。

### 13.2 `wait_group 0` 的含义

它等待尚未完成的组数不超过 0，即等待所有已提交组完成。

本头文件的 `cp_async_commit_wait` 是最简单形式，适合讲原语，不代表多阶段流水线总应等待全部。

---

## 14. 双缓冲时间线

设 shared 中有 `buf[0]` 和 `buf[1]`。

```text
prologue:
  issue load tile0 -> buf0
  commit group0

loop t=0:
  issue load tile1 -> buf1
  commit group1
  wait group0
  compute tile0 from buf0

loop t=1:
  issue load tile2 -> buf0
  commit group2
  wait group1
  compute tile1 from buf1
```

真正的等待通常用“允许还有 N 个组未完成”来表达，而不是一律 wait 0。

### 14.1 尾部处理

当没有 tile2 时不能发射越界 load。

可选方式：

- 循环只加载 `t+1<K_tiles`；
- 对无效 load 做 predicate 并填零；
- 将最后一次计算移到 epilogue。

### 14.2 Buffer 复用

向 buf0 加载 tile2 前，必须确保 tile0 的计算已读取完毕。

这既涉及 async group，也涉及 CTA 内不同 warp 的同步。

只等待全局拷贝完成，不等于等待其他 warp 的计算完成。

---

## 15. Shared 容量与 Occupancy 的交换

假设一个 CTA 使用：

```text
128 threads
32 KB shared memory
80 registers/thread
```

资源占用会影响同时驻留 CTA 数。

简单估算时必须分别考虑：

- 线程槽位；
- warp 槽位；
- shared 总量；
- register 文件；
- 架构和编译器对齐规则。

不能只算“显存还很多，所以 shared 可以随便增加”。Shared 是 SM 上的稀缺资源，不是 HBM 的一小部分。

### 15.1 双缓冲的代价

若单缓冲 tile 需要 16 KB，双缓冲可能接近 32 KB，三阶段还会进一步增加。

如果增加一个阶段让每 SM 驻留 CTA 从 4 变成 2，延迟隐藏能力可能不升反降。

### 15.2 Register spill

当每线程寄存器需求过高，编译器可能把部分值溢出到 local memory。

Local memory 名字容易误导，其实际流量可能落到全局内存层级，代价远高于普通寄存器访问。

`-Xptxas -v` 和 SASS 检查应成为大 tile 实验的固定步骤。

---

## 16. CuTe Tensor：把地址计算变成代数

`cute_gemm.cu` 中：

```cpp
auto mA = make_tensor(
  make_gmem_ptr(A),
  make_shape(M, K),
  make_stride(K, Int<1>{})
);
```

可以理解为：

\[
A(m,k)=A_{base}+mK+k.
\]

这里没有执行数据分配，只是构造一个带布局的视图。

### 16.1 静态值与动态值

- `Int<1>{}` 是编译期常量；
- M/K 可以是运行期整数；
- 静态信息越多，编译器越容易展开和优化地址计算。

### 16.2 `local_tile` 的逻辑含义

对 A 选择 `(block_m,k_tile)`：

\[
A_{tile}=A[16b_m:16(b_m+1),16k:16(k+1)].
\]

`local_tile` 不移动数据，只生成该区域的视图。

---

## 17. CuTe TiledMMA 的角色分工

代码：

```cpp
auto tiled_mma = make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{});
auto thr_mma = tiled_mma.get_thread_slice(threadIdx.x);
```

可以分三层理解：

1. **MMA atom**：硬件指令的形状、类型和 fragment；
2. **TiledMMA**：如何组织一个或多个 atom；
3. **ThrMMA**：当前 lane 在该组织中的视图。

### 17.1 `partition_A`

把全局 tile 视图转换成当前 lane 应访问的位置。

它对应手写 PTX 中的 `group/in_group` 地址表。

### 17.2 `make_fragment_A`

创建与 MMA 输入要求匹配的寄存器对象。

它不是任意形状的普通数组，而是带有布局信息的 fragment。

### 17.3 `gemm`

根据 TiledMMA 和 fragment 类型选择匹配的指令路径。

如果布局或类型错误，理想情况是在编译期暴露，而不是运行后产生悄悄错误的输出。

---

## 18. 手写 PTX 与 CuTe 的逐项对照

| 任务 | 手写 PTX | CuTe |
|---|---|---|
| A 逻辑 tile | 手动 blockIdx/k0 | `local_tile` |
| A lane 地址 | group/in_group 表 | `partition_A` |
| A 寄存器打包 | `pack2` | `make_fragment_A` + `copy` |
| B lane 地址 | 手写 K/N 索引 | `partition_B` |
| C accumulator | 四个 float | `partition_fragment_C` |
| 矩阵乘加 | 内联 `mma.sync` | `gemm(tiled_mma,...)` |
| 输出写回 | 四个手写坐标 | `partition_C` + `copy` |

CuTe 减少的是手写映射错误，不是寄存器、shared 或硬件约束本身。

---

## 19. 把 CuTe GEMM 嵌回 FlashAttention

Attention 需要：

\[
S=QK^T,
\]

随后不是直接写 C，而是对 S 做：

- mask；
- row max；
- exp；
- row sum；
- rescale old acc；
- 转换为 PV 的 A fragment。

### 19.1 Row reduction 为什么复杂

C fragment 中，一行元素分布在多个 lane 上。

求 row max 不能只在一个 lane 内完成，必须知道：

- 哪些 lane 持有该行；
- 每个 lane 持有该行的哪些列；
- 需要 shuffle 还是 shared；
- 归约结果如何广播回持有该行的 lane。

### 19.2 P fragment 为什么可能需要转换

softmax 后的 P 初始布局来自 score accumulator，而 PV MMA 需要的是 A operand fragment。

如果二者布局不匹配，需要：

- 寄存器内重排；
- shuffle；
- 经 shared 中转；
- 或选择能复用布局的 MMA 组织。

这一步经常是 CuTe FA 最不容易读懂的部分。

### 19.3 Old acc 的缩放

online 更新要求：

\[
acc\leftarrow \alpha acc+PV.
\]

因此必须在 MMA 累加之前按行缩放 C fragment。

如果 alpha 只更新某一个 lane 的值，其他 lane 持有的同一行元素就不会被正确缩放。

---

## 20. Hopper 与更后续架构不能简单替换指令名

从 SM80 风格 MMA 转向 Hopper 时，通常需要重新考虑：

- WGMMA 的 warpgroup 组织；
- TMA 的张量拷贝描述；
- mbarrier 与事务计数；
- shared memory 布局；
- producer/consumer pipeline；
- register 与 shared accumulator 的选择。

将 `mma.sync` 字符串替换为另一条指令，不会自动得到正确的高性能 Hopper FA。

这也是本仓库把架构实验与公共 dense/varlen 语义分开的原因。

---

## 21. 构建错误的分类

### 21.1 找不到 Torch 头文件

原因通常是直接调用 nvcc 编译扩展源文件，却没有 PyTorch include 路径。

应优先通过：

```bash
FLASHMOE_BUILD_CUDA=1 pip install -e . --no-build-isolation
```

让 `torch.utils.cpp_extension` 提供构建设置。

### 21.2 找不到 C10/CUDA stream API

检查 PyTorch 与 CUDA 版本是否匹配，以及是否使用了过新的内部 API。

教学扩展的目标是最小示例，不应在未验证时声称兼容所有 PyTorch 版本。

### 21.3 PTX 指令不支持目标架构

检查：

- `TORCH_CUDA_ARCH_LIST`；
- nvcc 的 `-arch/-gencode`；
- 实际 GPU compute capability；
- PTX 指令的架构要求。

在过低架构上成功编译 PTX 并不意味着可以执行。

### 21.4 CuTe 模板编译失败

记录：

- CUTLASS 精确 commit；
- nvcc 版本；
- GPU 架构；
- 完整的第一条模板错误。

不要只截取最后几百行“instantiation failed”，真正原因通常在更早的位置。

---

## 22. 从 PTX 到 SASS：为什么还要往下看

PTX 是虚拟 ISA，最终驱动或编译流程会生成实际架构代码。

需要确认：

- MMA 是否真的被生成；
- 是否出现意外 local load/store；
- 寄存器使用是否与 ptxas 报告一致；
- 异步拷贝是否落入预期指令；
- 循环是否被过度展开。

一个高层源码中的 `gemm` 调用，不应仅凭名字就推断最终硬件行为。

---

## 23. Nsight Compute 的阅读顺序

建议按以下顺序，而不是一次打开所有指标：

1. **Duration**：先确认比较的是同一个 kernel；
2. **Memory Throughput**：是否接近带宽瓶颈；
3. **Compute Throughput**：对应执行管线是否繁忙；
4. **Achieved Occupancy**：实际驻留情况；
5. **Warp Stall Reasons**：为何无法发射；
6. **Register/Shared/Spill**：资源代价；
7. **Source Counters**：回到具体指令或源码行。

### 23.1 高带宽不等于高性能

如果 kernel 做了大量无效读写，即使带宽利用很高，也可能只是浪费得很好。

### 23.2 低 occupancy 不等于必须优化 occupancy

一个使用大 tile、深流水线的 kernel 可能故意用较少 CTA 换取更多单 CTA 复用。

必须结合 stall 和吞吐判断。

---

## 24. 可复现实验设计

### 实验 A：标量 CUDA 与 Triton 的分界

目的：观察同步和矩阵 tile 对 online softmax 的影响。

固定：

- FP32 输入；
- 小 batch；
- 相同 causal 和 scale；
- 相同输出契约。

记录：

- 正确性；
- kernel 时间；
- 全局临时分配；
- Nsight 时间线。

不要把 Python/Triton JIT 时间与 CUDA kernel 混成一个指标。

### 实验 B：MMA fragment 正确性

构造 A 为单位矩阵、B 为已知矩阵。

理论输出应是 B 的转置逻辑视图。

再换成非对称随机矩阵，避免单位矩阵掩盖 B 映射错误。

### 实验 C：shared 双缓冲

先实现单缓冲正确版本，再增加双缓冲。

每次只改：

- buffer 数；
- 或 tile 大小；
- 或 stage 数。

记录 shared 使用量与 occupancy，避免把正确性提升误当性能提升。

### 实验 D：CuTe 与手写 PTX

两者保持：

- 相同 M/N/K；
- 相同 FP16 输入；
- 相同 FP32 输出；
- 相同 grid/warp 组织。

先 bitwise/容差比较，再看生成代码和性能。

---

## 25. 进阶练习

### 练习 1：删除一个 barrier

预测哪一种输出会先出错，再用 compute-sanitizer racecheck 验证。

不要在生产代码中保留这个实验；它的目标是建立同步推理能力。

### 练习 2：为 PTX GEMM 增加边界

当前要求 M/N/K 整除。设计支持余数的 shared padding。

验收：说明 global load、MMA 和 C store 分别如何处理无效区域。

### 练习 3：把 `pack2` 换成 shared + ldmatrix

先写出 shared tile 的坐标表，再写代码。

验收：输出与原微内核一致，并能解释每个 lane 的 shared 地址。

### 练习 4：加入双缓冲

验收：不仅输出正确，还要证明没有 buffer 复用竞争。

### 练习 5：打印 CuTe layout

选择 lane 0/1/4，打印其 A/C 逻辑坐标，与第 8、9 节表格对照。

### 练习 6：构造 spill 反例

逐步增加 tile，直到 ptxas 报告 local memory。

验收：解释为什么更大的理论复用反而可能导致性能下降。

---

## 26. 本章最终检查表

完成后应能回答：

- 为什么 naive CUDA 的两阶段比融合版本更容易调试？
- 为什么 online CUDA 的每个 key 需要多个 barrier？
- 为什么 shuffle 归约会改变浮点误差？
- 为什么一个 lane 不拥有完整 MMA 输出 tile？
- 为什么 `[N,K]` 行主序可表达逻辑 B 的列主序？
- 为什么 `ldmatrix` 仍需要正确的每 lane 地址？
- 为什么 wait async copy 不等于完成 CTA 内同步？
- 为什么 shared 双缓冲可能降低 occupancy？
- 为什么 CuTe 能减少映射错误，却不能消除硬件资源约束？
- 为什么 PTX 存在不等于最终 SASS 符合预期？
- 为什么 score fragment 到 P/A fragment 是 CuTe FA 的关键难点？

只有这些问题都能从源码和坐标表回答，才适合继续阅读大型 CUTLASS 示例或编写完整架构特化 Attention。
