// src/kernels/cuda/window_gemm_detail.cu - the wgemm::detail Kernel table providers for a pre-sm_89 build.
// v0.7.1 moved the BF16/Q8 (window_gemm_f8.cu) and NVFP4 (window_gemm_nvfp4.cu) providers into translation
// units whose templates lower the E4M3/E2M1 cvts (even the via_f16 fallback's cvt.rn.f16x2.e4m3x2) that
// ptxas refuses below sm_89, so those TUs are not built -- but window_gemm.cu's k_chunk() still names
// detail::bf16/q8/nvfp4/nvfp4_swiglu on every path. These stubs answer with an unusable entry (a null fn):
// kernel_for() refuses F8/NVFP4 formats at the call below sm_89, and a Bf16/Q8 Call only reaches detail::
// through kernel_for, so the null entries are never launched.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
// one never-launched descriptor: fn == nullptr is the loud failure if a pre-sm_89 build ever routes here
const Kernel& dead() {
    static const Kernel k = {};
    return k;
}
}  // namespace

const Kernel& f8(int, int) { return dead(); }
const Kernel& bf16(int) { return dead(); }
const Kernel& q8(int) { return dead(); }
const Kernel& nvfp4(int) { return dead(); }
const Kernel& nvfp4_swiglu(int) { return dead(); }

}  // namespace basalt::kernels::wgemm::detail
