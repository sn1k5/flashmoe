# 05｜CUDA、Warp 归约与 PTX Tensor Core

## 1. CUDA L0：把内存代价暴露出来

`csrc/cuda/attention_baseline.cu` 包含两个内核。

### `fa_naive_cuda`

- `score_kernel`：一个线程计算一个 score，结果写入全局 `[B,H,Sq,Sk]`；
- `softmax_pv_kernel`：一个线程负责一个 query 行，读取全局 scores，再计算 PV。

这个实现刻意简单，能直接观察 O(S²) 分配。它只支持连续 FP32 BSHD 和 head_dim≤256，不代表完整生产后端。

### `fa_online_cuda`

一个 CTA 负责一个 query，不再分配 S×S。每个 key 的计算为：

1. 各 lane 计算部分 `q[d]*k[d]`；
2. `__shfl_down_sync` 做 warp 内归约；
3. 各 warp partial 写入 shared；
4. lane 0 更新 online softmax 状态；
5. 所有 lane 更新自己负责的输出维度；
6. barrier 后进入下一个 key。

它比 Triton tile kernel 慢是合理现象：每个 key 有多次 CTA 同步，无法形成高效 QK/PV 矩阵流水。教学价值在于把数据竞争和同步必要性展示出来。去掉任一 `__syncthreads()` 都应重新推导 shared state 的读写先后。

## 2. Stream 与错误处理

扩展使用 `at::cuda::getCurrentCUDAStream()`，因此调用者的 stream 语义得到保留。`CUDAGuard` 确保在当前 tensor 所在设备上启动。启动后用 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 检查 launch 错误；异步执行错误仍需要同步或调试工具才能暴露。

## 3. 从 CUDA 到 PTX：为何要读 fragment

CUDA C++ 的 `a * b` 最终可能由标量 FMA 执行，而 tensor core 需要 warp 协作和特定寄存器布局。`csrc/ptx/mma_sync.cuh` 使用：

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
```

含义是 M=16、N=8、K=16，A row-major、B column-major，FP16 输入、FP32 累加。一个 warp 共同完成该指令。

## 4. A/B/C fragment 的 lane 映射

`mma_microkernel.cu` 用一个 warp 计算一个 16×8 C tile。令：

```text
group = lane / 4
in_group = lane % 4
```

A 的四个 32-bit 寄存器各装两个 half：

| 寄存器 | 行 | K 列 |
|---|---|---|
| a0 | group | `2*in_group, 2*in_group+1` |
| a1 | group+8 | 同上 |
| a2 | group | 上述列再 +8 |
| a3 | group+8 | 上述列再 +8 |

B 的 `b0/b1` 对应 K 的低/高 8 行。C 的 `d0/d1` 是第 group 行的相邻两列，`d2/d3` 是 group+8 行。代码直接写 load/store 映射，不用漂亮抽象掩盖它。

调用契约：A `[M,K]` FP16，B `[N,K]` FP16，输出 FP32 `[M,N]`；M/16、N/8、K/16 整除。支持 CUDA ≥ SM80 的相应指令环境，实际编译需为目标架构设置合适 flags。

## 5. `ldmatrix` 为什么出现

手写全局地址到 fragment 的转换可读但不高效。`ldmatrix.sync.aligned.m8n8.x4.shared.b16` 从 shared memory 一次读入多个 8×8 矩阵，匹配 MMA fragment。头文件提供 `ldmatrix_x4`，地址必须先转为 shared 窗口地址。

要把它集成进完整 GEMM，需要：

1. 设计 global→shared 的 tile copy；
2. 处理 shared 地址 swizzle 与 bank conflict；
3. 为每个 lane 生成正确的 ldmatrix 地址；
4. 再传给 `mma.sync`。

这也是下一章使用 CuTe 的原因：layout 代数可以检查这些映射，而不是把地址公式散在代码里。

## 6. `cp.async` 与双缓冲

`cp_async_16` 展示 16 字节异步全局到 shared 拷贝，`cp_async_commit_wait` 展示提交和等待。最小多阶段流水线需要按组等待，而不是所有 load 都无差别等待。实际实现还要考虑：

- predicated copy 的越界填充；
- `__syncthreads()` 与 async group 的协作；
- shared 容量对 occupancy 的影响；
- K 循环末尾不发射多余 load；
- producer/consumer barrier。

这些原语没有被拼成一个难以验证的“半完整”FA kernel；它们分别以可编译微内核和文档形式出现。

## 7. 构建与检查

```bash
FLASHMOE_BUILD_CUDA=1 pip install -e . --no-build-isolation
pytest -q -m cuda tests/test_cuda_extension.py
# 构建日志中增加 -Xptxas -v 可查看寄存器/shared/spill；
# 对生成的扩展查看实际 SASS：
cuobjdump -sass /path/to/flashmoe_cuda.so | less
```

PTX 是可移植虚拟 ISA，不等于最终 SASS。要确认实际指令、寄存器和 spill，需要查看编译后的 cubin/SASS，并用 Nsight Compute 验证执行行为。
