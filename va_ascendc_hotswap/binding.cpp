#include <torch/csrc/utils/pybind.h>
#include <ATen/ATen.h>
#include <optional>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "abi.h"

extern "C" void launch(void*, void*, unsigned, unsigned, void*, uint64_t, void*);
__attribute__((section(".note.vahs.abi"), aligned(8), used))
static const char note[] = VAHS_NOTE;
extern "C" __attribute__((visibility("default"))) const char* vahs_abi_info() { return note; }

at::Tensor run(const at::Tensor& x, std::optional<at::Tensor> witness) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
                x.dim() >= 2 && x.numel() > 0 && x.size(-1) % (2 * TILE) == 0,
                "expected contiguous NPU BF16 with two tiled halves");
    auto shape = x.sizes().vec();
    shape.back() /= 2;
    const auto width = shape.back(), rows = x.numel() / x.size(-1);
    TORCH_CHECK(width <= UINT32_MAX && rows <= UINT32_MAX, "shape overflow");
    if (witness) {
        TORCH_CHECK(witness->device() == x.device() && witness->scalar_type() == at::kLong &&
                    witness->is_contiguous() && witness->numel() >= 4 &&
                    reinterpret_cast<uintptr_t>(witness->data_ptr()) % 32 == 0,
                    "expected 32-byte aligned int64 witness on the input device");
    }
    auto y = at::empty(shape, x.options());
    auto stream = c10_npu::getCurrentNPUStream(x.device().index()).stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("VaSwiGlu");
    cmd.SetCustomHandler([=]() {
        launch(x.data_ptr(), y.data_ptr(), rows, width, witness ? witness->data_ptr() : nullptr,
               VAHS_TAG, stream);
        return 0;
    });
    cmd.Run();
    return y;
}
PYBIND11_MODULE(va_native, m) {
    m.def("run", &run, pybind11::arg("x"), pybind11::arg("witness") = pybind11::none());
    m.def("abi_info", [](){ return std::string(note); });
}
