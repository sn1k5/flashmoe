// Build: nvcc -std=c++17 -O3 -arch=sm_80 -I$CUTLASS_ROOT/include cute_gemm.cu -o cute_gemm
// C = A[M,K] * B[N,K]^T. M%16=0, N%8=0, K%16=0. One warp per 16x8 tile.
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace cute;

__global__ void cute_gemm_kernel(const half_t* A, const half_t* B, float* C, int M, int N, int K) {
  auto mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, Int<1>{}));
  auto mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(K, Int<1>{}));
  auto mC = make_tensor(make_gmem_ptr(C), make_shape(M, N), make_stride(N, Int<1>{}));

  auto tiled_mma = make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{});
  auto thr_mma = tiled_mma.get_thread_slice(threadIdx.x);
  auto gC = local_tile(mC, Shape<_16, _8>{}, make_coord(blockIdx.y, blockIdx.x));
  auto tCrC = thr_mma.partition_fragment_C(gC);
  clear(tCrC);

  for (int k = 0; k < K / 16; ++k) {
    auto gA = local_tile(mA, Shape<_16, _16>{}, make_coord(blockIdx.y, k));
    auto gB = local_tile(mB, Shape<_8, _16>{}, make_coord(blockIdx.x, k));
    auto tAgA = thr_mma.partition_A(gA);
    auto tBgB = thr_mma.partition_B(gB);
    auto tArA = thr_mma.make_fragment_A(tAgA);
    auto tBrB = thr_mma.make_fragment_B(tBgB);
    copy(tAgA, tArA);
    copy(tBgB, tBrB);
    gemm(tiled_mma, tArA, tBrB, tCrC);
  }
  auto tCgC = thr_mma.partition_C(gC);
  copy(tCrC, tCgC);
}

int main() {
  constexpr int M = 32, N = 16, K = 32;
  std::vector<half_t> hA(M*K), hB(N*K);
  std::vector<float> hC(M*N);
  for (int i = 0; i < M*K; ++i) hA[i] = half_t((i % 13) * 0.0625f);
  for (int i = 0; i < N*K; ++i) hB[i] = half_t((i % 11) * -0.03125f);
  half_t *A, *B; float* C;
  cudaMalloc(&A, sizeof(half_t)*M*K); cudaMalloc(&B, sizeof(half_t)*N*K); cudaMalloc(&C, sizeof(float)*M*N);
  cudaMemcpy(A, hA.data(), sizeof(half_t)*M*K, cudaMemcpyHostToDevice);
  cudaMemcpy(B, hB.data(), sizeof(half_t)*N*K, cudaMemcpyHostToDevice);
  dim3 grid(N/8, M/16);
  cute_gemm_kernel<<<grid, 32>>>(A, B, C, M, N, K);
  cudaMemcpy(hC.data(), C, sizeof(float)*M*N, cudaMemcpyDeviceToHost);
  auto error = cudaGetLastError();
  if (error != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(error)); return 1; }
  double max_error = 0;
  for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
    float ref = 0;
    for (int k = 0; k < K; ++k) ref += float(hA[m*K+k]) * float(hB[n*K+k]);
    double diff = ref > 0 ? std::abs((hC[m*N+n]-ref)/ref) : std::abs(hC[m*N+n]-ref);
    max_error = std::max(max_error, diff);
  }
  std::printf("CuTe GEMM max relative/absolute error: %.6g\n", max_error);
  cudaFree(A); cudaFree(B); cudaFree(C);
  return max_error < 2e-3 ? 0 : 2;
}
