# 06｜CUTLASS/CuTe：把 Layout 和 MMA 变成可检查对象

对应代码：`csrc/cute/cute_gemm.cu`。

## 1. 为什么不是直接复制一个大型 CuTe FlashAttention

完整高性能 FA 同时包含 layout、异步流水、causal 分块、在线归一化和架构特化。若一次性给出，读者很难判断哪一行解决哪个问题。本仓库先给出**完整可运行的小 GEMM**，让 CuTe 的 Tensor、TiledMMA、partition 和 fragment 一一可见，再指出它如何嵌回 online softmax。

## 2. Tensor = pointer + shape + stride

```cpp
auto mA = make_tensor(make_gmem_ptr(A),
                      make_shape(M, K), make_stride(K, Int<1>{}));
```

这不是新分配矩阵，而是给现有地址加上布局代数。B 使用 `[N,K]` 行主序，等价于 MMA 所需的 K×N 列主序逻辑视图。

`local_tile(mA, Shape<_16,_16>{}, coord)` 选出 CTA/warp 当前负责的 tile。静态维度让编译器知道形状，运行时 M/N/K 只用于网格和全局视图。

## 3. TiledMMA 与 thread slice

```cpp
auto tiled_mma = make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{});
auto thr_mma = tiled_mma.get_thread_slice(threadIdx.x);
```

atom 描述一条架构 MMA；TiledMMA 描述如何由 atom 组成更大的协作计算。`thr_mma` 把 warp 级视图变为当前 lane 的视图。

- `partition_A/B`：给出当前 lane 应读取的逻辑位置；
- `make_fragment_A/B`：创建寄存器 fragment；
- `partition_fragment_C`：创建 FP32 accumulator；
- `gemm(tiled_mma, tArA, tBrB, tCrC)`：发射匹配的 MMA；
- `copy(tCrC, tCgC)`：按 lane 映射写回 C。

与上一章手写 fragment 表相比，CuTe 没有消除映射，而是让映射由布局对象生成，减少人工错位。

## 4. 与手写 PTX 微内核的对应

| 手写 PTX | CuTe |
|---|---|
| `pack2(A + ...)` | `partition_A` + `copy` |
| `pack2(B + ...)` | `partition_B` + `copy` |
| `mma_m16n8k16_f32` | `gemm(tiled_mma, ...)` |
| 手写 C lane 地址 | `partition_C` + `copy` |

二者使用相同的受限形状契约，便于比较生成代码与正确性。

## 5. 编译运行

```bash
export CUTLASS_ROOT=/path/to/cutlass
nvcc -std=c++17 -O3 -arch=sm_80 \
  -I$CUTLASS_ROOT/include csrc/cute/cute_gemm.cu -o cute_gemm
./cute_gemm
```

程序自己做 CPU GEMM 对照并返回非零错误码。具体 CuTe API 随 CUTLASS 版本演进，若编译失败应记录 CUTLASS commit 与 nvcc 版本，不应靠删除类型检查“修好”。

## 6. 从 GEMM 回到 FlashAttention

把在线 softmax 的每个 KV tile 看作两个小 GEMM：

1. `S_tile = Q_tile @ K_tile^T`，累加器是 score fragment；
2. 在 fragment 上计算每行 max、exp 和 sum，需要理解哪些 lane 持有同一行；
3. 将 P fragment 的布局转换为下一次 MMA 的 A fragment；
4. `acc = alpha * acc + P_tile @ V_tile`，acc fragment 的缩放与布局必须匹配；
5. 最终除 normalizer 并按 O 的布局写回。

真正难点常在第 2–4 步：row reduction 跨 lane，P 与 A fragment 不一定天然一致，K/V shared layout 要同时服务 copy 和 MMA。Hopper 还需要用 TMA/WGMMA 和相应的 barrier 重新组织流水，而不是只替换一条 PTX。

## 7. 推荐进阶练习

1. 把全局 copy 改为 `TiledCopy`，打印每个 lane 的坐标；
2. 增加 shared memory staging，再比较 ldmatrix 与直接 copy；
3. 让 CTA tile 覆盖多个 MMA atom，观察寄存器变化；
4. 只对 16×16 score tile 实现 online softmax，并写出 lane/row 表；
5. 用 Nsight Compute 验证瓶颈后再扩大 shape，不先追求“完整且难读”。
