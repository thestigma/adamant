// src/kernels/cuda/fp8_a8_gemm_stub.cpp - the FP8 A8 GEMM's host surface without its kernels.
//
// fp8_tma (src/kernels/cuda/fp8_gemm.cu) needs sm_90+ mbarrier/.op_restrict/cluster staging, so the
// target is excluded from the sm_86/sm_89 build like prefill_fp4. The single entry point fails loudly:
// the only caller (qwen4exp prefill/layer.cpp's f8 branch) is unreachable below sm_89, because
// core::hc_fp8_loaded() is false there and no tensor ever carries fp8_scales -- the int8 copies' and
// BF16's routes cover every pack the Ada/Ampere port loads.
//
// hermes_session=local-85cbfbbb3cb2933af6b13eef1575dd5871099253926ee713fee92d4218eb579f created=2026-12-08 purpose="Rebase step 4 FP8 A8 carve-out"
#include "basalt/kernels/fp8_gemm.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::kernels {

void fp8_a8_gemm_f32(const Fp8A8Gemm& /*g*/, float* /*y*/, void* /*stream*/) {
    std::fprintf(stderr, "fp8_a8_gemm_f32: FP8 A8 GEMM needs sm_90 staging (excluded from this build)\n");
    std::abort();   // unreachable: hc_fp8_loaded() is false below sm_89, so no tensor has fp8_scales
}

}  // namespace basalt::kernels
