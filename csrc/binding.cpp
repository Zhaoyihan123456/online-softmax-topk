#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>

#include <tuple>

at::Tensor softmax_cuda(const at::Tensor& logits, bool online);
std::tuple<at::Tensor, at::Tensor> topk_cuda(const at::Tensor& logits, int64_t k);
std::tuple<at::Tensor, at::Tensor> fused_cuda(const at::Tensor& logits, int64_t k, bool online);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("softmax", &softmax_cuda);
    module.def("topk", &topk_cuda);
    module.def("fused", &fused_cuda);
}
