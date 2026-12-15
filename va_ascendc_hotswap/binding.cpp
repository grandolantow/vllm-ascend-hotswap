#include <torch/csrc/utils/pybind.h>
#include <ATen/ATen.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

extern "C" void launch(void*, void*, unsigned, void*);
at::Tensor run(const at::Tensor& x) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.device().index() == 0 &&
                x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
                x.dim() == 2 && x.size(1) == 37888 && x.size(0) > 0 && x.size(0) <= 4096,
                "expected contiguous npu:0 BF16 [1..4096,37888]");
    auto y = at::empty({x.size(0), 18944}, x.options());
    auto stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("VaSwiGlu");
    cmd.SetCustomHandler([=]() {
        launch(x.data_ptr(), y.data_ptr(), x.size(0), stream);
        return 0;
    });
    cmd.Run();
    return y;
}
PYBIND11_MODULE(va_native, m) { m.def("run", &run); }
