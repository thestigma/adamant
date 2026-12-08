// src/models/qwen4exp/kernels/hc_fp8_mix_stub.cpp - the FP8 mix chain's host surface without its kernels.
//
// hc_fp8_mix.cu needs sm_90a+ instructions (the block-scaled FP8 mma, griddepcontrol), so the target is excluded
// from the sm_86/sm_89 build like prefill_fp4. The three entry points keep their exact semantics: nothing is ever
// registered, so has() is false and read() refuses -- every caller (gr.cu, fused_gr.cu, hc8.cpp, hc_fused.cu)
// takes its non-FP8 route, the same route the Ada/Ampere port has always run.
//
// hermes_session=local-85cbfbbb3cb2933af6b13eef1575dd5871099253926ee713fee92d4218eb579f created=2026-12-08 purpose="Rebase step 4 FP8 carve-out"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

namespace basalt::kernels {

void hc_fp8_mix_register(const void* /*w*/, const std::uint8_t* /*codes*/, const std::uint16_t* /*scales*/) {}

bool hc_fp8_mix_has(const void* /*w*/) { return false; }

bool hc_fp8_mix_read(const HcFusedArgs& /*a*/, void* /*stream*/) { return false; }

}  // namespace basalt::kernels
