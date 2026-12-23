#include <torch/extension.h>

torch::Tensor fa_naive_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, double scale, bool causal);
torch::Tensor fa_online_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, double scale, bool causal);
torch::Tensor ptx_gemm(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fa_naive", &fa_naive_cuda, "L0 materialized-score FP32 attention (BSHD)");
  m.def("fa_online", &fa_online_cuda, "L1 online-softmax FP32 attention (BSHD)");
  m.def("ptx_gemm", &ptx_gemm, "SM80 mma.m16n8k16 FP16 GEMM microkernel");
}
