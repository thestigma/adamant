#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const basalt::kernels::LoopStep& stp, const core::LayerView& v, const core::WeightRef* wgi,
                                              const core::WeightRef* wsg, const core::WeightRef* wsu, const core::WeightRef* wsd,
                                              bool gate_done) {
    const int64_t l = stp.layer;
    const int pass = stp.pass;
    // the shared expert and its scalar gate
    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
    if (loop_on) {
        basalt::kernels::loop_lora_add(m.mixed, (int) N, m.sgate, basalt::kernels::cpu::FF, pass, l,
                                       basalt::kernels::LoopTarget::kShGate, (int) T, m.cs);
        basalt::kernels::loop_lora_add(m.mixed, (int) N, m.sup, basalt::kernels::cpu::FF, pass, l,
                                       basalt::kernels::LoopTarget::kShUp, (int) T, m.cs);
    }
    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
    if (loop_on)
        basalt::kernels::loop_lora_add_f16(m.sh_h, basalt::kernels::cpu::FF, m.shared, (int) N, pass, l,
                                           basalt::kernels::LoopTarget::kShDown, (int) T, m.cs);
    if (gate_done) return true;   // the router's launch computed the scalar gate
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
