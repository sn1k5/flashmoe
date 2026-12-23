// A complete SM80 mma.sync GEMM microkernel: C[M,N] = A[M,K] * B[N,K]^T.
// Shapes: M%16==0, N%8==0, K%16==0, FP16 inputs, FP32 output.
// One warp computes one 16x8 output tile. Fragment loads are written explicitly
// so the PTX register-to-lane mapping is visible; production uses ldmatrix.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include "mma_sync.cuh"

namespace {
__device__ __forceinline__ uint32_t pack2(const __half* p) {
  __half2 pair = __halves2half2(p[0], p[1]);
  return *reinterpret_cast<uint32_t*>(&pair);
}

__global__ void mma_gemm_kernel(const __half* A, const __half* B, float* C, int M, int N, int K) {
  int tile_m = blockIdx.y;
  int tile_n = blockIdx.x;
  int lane = threadIdx.x;
  int group = lane >> 2;       // row group 0..7
  int in_group = lane & 3;     // selects column pairs
  int row = tile_m * 16 + group;
  int col = tile_n * 8 + group;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

  for (int k0 = 0; k0 < K; k0 += 16) {
    int a_col = k0 + in_group * 2;
    uint32_t a0 = pack2(A + (row)*K + a_col);
    uint32_t a1 = pack2(A + (row + 8)*K + a_col);
    uint32_t a2 = pack2(A + (row)*K + a_col + 8);
    uint32_t a3 = pack2(A + (row + 8)*K + a_col + 8);
    int b_row = k0 + in_group * 2;
    uint32_t b0 = pack2(B + col*K + b_row);
    uint32_t b1 = pack2(B + col*K + b_row + 8);
    mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }
  int out_col = tile_n * 8 + in_group * 2;
  C[row*N + out_col] = d0;
  C[row*N + out_col + 1] = d1;
  C[(row + 8)*N + out_col] = d2;
  C[(row + 8)*N + out_col + 1] = d3;
}
}  // namespace

torch::Tensor ptx_gemm(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf, "FP16 only");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.is_contiguous() && b.is_contiguous(), "contiguous matrices required");
  int M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "B must be [N,K]");
  TORCH_CHECK(M % 16 == 0 && N % 8 == 0 && K % 16 == 0, "M%16, N%8, K%16 required");
  c10::cuda::CUDAGuard guard(a.device());
  auto out = torch::empty({M, N}, a.options().dtype(at::kFloat));
  dim3 grid(N / 8, M / 16);
  mma_gemm_kernel<<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
      out.data_ptr<float>(), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
