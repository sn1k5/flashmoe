// L0 CUDA: materialize SxS scores, then one thread owns one query row.
// This is a correctness/memory-traffic baseline, not a performance kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>

namespace {
constexpr int kMaxHeadDim = 256;

__global__ void score_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    float* __restrict__ scores, int batch, int q_heads, int kv_heads,
    int q_len, int k_len, int d, float scale, bool causal) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int total = batch * q_heads * q_len * k_len;
  if (index >= total) return;
  int key = index % k_len;
  int query = (index / k_len) % q_len;
  int head = (index / (k_len * q_len)) % q_heads;
  int b = index / (k_len * q_len * q_heads);
  int kv_head = head / (q_heads / kv_heads);
  long q_base = ((long)b * q_heads + head) * q_len * d + (long)query * d;
  long k_base = ((long)b * kv_heads + kv_head) * k_len * d + (long)key * d;
  float dot = 0.f;
  for (int i = 0; i < d; ++i) dot += q[q_base + i] * k[k_base + i];
  bool valid = !causal || key <= query + k_len - q_len;
  scores[index] = valid ? dot * scale : -CUDART_INF_F;
}

__global__ void softmax_pv_kernel(
    const float* __restrict__ scores, const float* __restrict__ v,
    float* __restrict__ out, int batch, int q_heads, int kv_heads,
    int q_len, int k_len, int d) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int total = batch * q_heads * q_len;
  if (row >= total) return;
  int query = row % q_len;
  int head = (row / q_len) % q_heads;
  int b = row / (q_len * q_heads);
  int kv_head = head / (q_heads / kv_heads);
  const float* row_scores = scores + (long)row * k_len;
  float m = -CUDART_INF_F;
  for (int key = 0; key < k_len; ++key) m = fmaxf(m, row_scores[key]);
  if (isinf(m)) {
    for (int i = 0; i < d; ++i) out[(long)row * d + i] = 0.f;
    return;
  }
  float l = 0.f;
  for (int key = 0; key < k_len; ++key) l += expf(row_scores[key] - m);
  for (int i = 0; i < d; ++i) {
    float acc = 0.f;
    for (int key = 0; key < k_len; ++key) {
      long v_index = (((long)b * kv_heads + kv_head) * k_len + key) * d + i;
      acc += expf(row_scores[key] - m) * v[v_index];
    }
    out[(long)row * d + i] = l == 0.f ? 0.f : acc / l;
  }
}

__global__ void online_query_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out,
    int batch, int q_heads, int kv_heads, int q_len, int k_len, int d,
    float scale, bool causal) {
  int row = blockIdx.x;
  if (row >= batch * q_heads * q_len) return;
  int query = row % q_len;
  int head = (row / q_len) % q_heads;
  int b = row / (q_len * q_heads);
  int kv_head = head / (q_heads / kv_heads);
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int warps = (blockDim.x + 31) >> 5;
  extern __shared__ float shared[];
  float* partial = shared;               // [warps]
  float* state = shared + warps;         // m, alpha, probability, normalizer
  if (threadIdx.x == 0) {
    state[0] = -CUDART_INF_F;
    state[3] = 0.f;
  }
  float acc = 0.f;
  const float* q_row = q + (long)row * d;
  __syncthreads();

  for (int key = 0; key < k_len; ++key) {
    float dot = 0.f;
    bool valid = !causal || key <= query + k_len - q_len;
    if (valid && threadIdx.x < d) {
      long k_index = (((long)b * kv_heads + kv_head) * k_len + key) * d + threadIdx.x;
      dot = q_row[threadIdx.x] * k[k_index];
    }
    // FP32 warp reduction; no hidden fast-math or reduced-precision accumulator.
    for (int delta = 16; delta > 0; delta >>= 1)
      dot += __shfl_down_sync(0xffffffff, dot, delta);
    if (lane == 0) partial[warp] = dot;
    __syncthreads();
    if (threadIdx.x == 0) {
      float score = 0.f;
      for (int w = 0; w < warps; ++w) score += partial[w];
      score = valid ? score * scale : -CUDART_INF_F;
      float old_m = state[0];
      float new_m = fmaxf(old_m, score);
      float safe_m = isinf(new_m) ? 0.f : new_m;
      float safe_old = isinf(old_m) ? 0.f : old_m;
      float alpha = expf(safe_old - safe_m);
      float p = expf(score - safe_m);
      state[3] = state[3] * alpha + p;
      state[0] = new_m;
      state[1] = alpha;
      state[2] = p;
    }
    __syncthreads();
    if (threadIdx.x < d) {
      long v_index = (((long)b * kv_heads + kv_head) * k_len + key) * d + threadIdx.x;
      acc = acc * state[1] + state[2] * v[v_index];
    }
    __syncthreads();
  }
  if (threadIdx.x < d) out[(long)row * d + threadIdx.x] = state[3] == 0.f ? 0.f : acc / state[3];
}

void check_common(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat,
              "teaching CUDA kernels accept FP32 only");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "BSHD required");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "contiguous BSHD required");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(3) == k.size(3), "incompatible q/k");
  TORCH_CHECK(k.sizes() == v.sizes(), "k and v shapes must match");
  TORCH_CHECK(q.size(1) % k.size(1) == 0, "q_heads must be divisible by kv_heads");
  TORCH_CHECK(q.size(3) <= kMaxHeadDim, "head_dim must be <= 256");
}
}  // namespace

torch::Tensor fa_naive_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, double scale, bool causal) {
  check_common(q, k, v);
  c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(q);
  auto scores = torch::empty({q.size(0), q.size(1), q.size(2), k.size(2)}, q.options());
  int total_scores = scores.numel();
  int threads = 128;
  score_kernel<<<(total_scores + threads - 1) / threads, threads, 0, stream>>>(
      q.data_ptr<float>(), k.data_ptr<float>(), scores.data_ptr<float>(),
      q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3), scale, causal);
  int rows = q.size(0) * q.size(1) * q.size(2);
  softmax_pv_kernel<<<(rows + threads - 1) / threads, threads, 0, stream>>>(
      scores.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
      q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor fa_online_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, double scale, bool causal) {
  check_common(q, k, v);
  c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(q);
  int rows = q.size(0) * q.size(1) * q.size(2);
  int threads = std::max(32, ((int)q.size(3) + 31) / 32 * 32);
  int warps = threads / 32;
  size_t shared_bytes = (warps + 4) * sizeof(float);
  online_query_kernel<<<rows, threads, shared_bytes, stream>>>(
      q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
      q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3), scale, causal);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
