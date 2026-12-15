#include "run.hpp"
#include "basalt/log.hpp"   // DIAGNOSTIC (round 13): the state-address printf
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include <cuda_bf16.h>   // DIAGNOSTIC (round-11): __bfloat162float for the operand census

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    // DIAGNOSTIC (TEMPORARY, round 13): the prefill-side state pointer layer 0's
    // gdn_recurrence receives -- compare against the decode-side 'state addr decode'
    // printf (record_gdn.cpp). Same address settles GLM's offset hypothesis (i).
    if (gdn_index == ss.gdn_ord0) {
        static bool once_prefill_state = false;
        if (!once_prefill_state) {
            once_prefill_state = true;
            basalt::log::info("verify geom", "state addr prefill: gi=%lld ord0=%lld floats=%lld -> %p",
                              (long long) gdn_index, (long long) ss.gdn_ord0, (long long) gdn_floats, (void*) state);
        }
    }
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native GGUF blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    // DIAGNOSTIC (round-11e, TEMPORARY): UNCONDITIONAL probe -- is Chunk::gdn reached, with what T,
    // and does getenv see the watch flag? (statics count per (T,env) tuple; total cap 12 lines)
    {
        static int probe = 0;
        static int64_t lastT = -1;
        static const char* e = getenv("ADAMANT_GDN_LAYER_WATCH");
        if (probe++ < 200 && T != lastT) {
            lastT = T;
            basalt::log::info("tap", "gdn-probe T=%lld env=%s", (long long) T, e ? e : "(null)");
        }
    }
    if (getenv("ADAMANT_GDN_LAYER_WATCH") && (T == 65 || T == 68 || T == 78 || T == 64)) {
        static int seen65 = 0, seen68 = 0, seen78 = 0, seen64 = 0;
        int& seen = T == 65 ? seen65 : T == 68 ? seen68 : T == 78 ? seen78 : seen64;
        if (seen++ < 40) {
            cudaStreamSynchronize(m.cs);
            std::vector<float> blk(gdn_floats);
            cudaMemcpy(blk.data(), state, (size_t) gdn_floats * 4, cudaMemcpyDeviceToHost);
            const int64_t rec = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            int64_t nfm = 0, nfc = 0;
            for (int64_t i = 0; i < gdn_floats; ++i)
                if (!std::isfinite(blk[i])) { if (i < rec) ++nfm; else ++nfc; }
            const int64_t HVn = HV, Ssz = g.ssm_state_size;
            const int64_t gate_n = T * HVn;
            const int64_t glim = gate_n < 8192 ? gate_n : 8192;
            std::vector<float> gf(glim), bf(glim);
            cudaMemcpy(gf.data(), m.gate, (size_t) glim * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(bf.data(), m.beta, (size_t) glim * 4, cudaMemcpyDeviceToHost);
            int64_t nfg = 0, nfb = 0;
            for (int64_t i = 0; i < glim; ++i) { if (!std::isfinite(gf[i])) ++nfg; if (!std::isfinite(bf[i])) ++nfb; }
            // LOG FIRST (state/gate/beta are proven-safe); the bf16 operand scan follows in a second
            // line, so a null m.qkv/m.z cannot eat the state census.
            basalt::log::info("tap", "gdn-layer gi=%lld T=%lld pre: state-m=%lld state-c=%lld gate=%lld/%lld beta=%lld",
                              (long long) gdn_index, (long long) T, (long long) nfm, (long long) nfc,
                              (long long) nfg, (long long) glim, (long long) nfb);
            auto nan_bf16 = [&](const uint16_t* p, int64_t n) {
                int64_t c = 0;
                const int64_t lim = n < 512 ? n : 512;   // leading-only: cannot cross any row allocation
                if (!p) return (int64_t)-1;   // null operand: report -1, never deref
                for (int64_t i = 0; i < lim; ++i)
                    if (!std::isfinite(__bfloat162float(p[i]))) ++c;
                return c;
            };
            const int64_t qkv_row = (2 * (int64_t)g.ssm_k_heads + HVn) * Ssz;
            const int64_t z_row = HVn * Ssz;
            basalt::log::info("tap", "gdn-layer gi=%lld T=%lld pre-ops: qkv=%lld/512 z=%lld/512 (leading-scan)",
                              (long long) gdn_index, (long long) T,
                              (long long) nan_bf16(m.qkv, qkv_row),
                              (long long) nan_bf16((const uint16_t*)m.z, z_row));
        }
    }
    if (!g.native_dense) {
        // the norm writes ssm_out's int8 activations into the bound plane
        void* plane = m.gemm.i8_plane();
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, (int8_t*) plane,
                            i8::plane_scales(plane, T, K));
        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
    } else {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, m.yn, nullptr, (int) HV, nullptr, nullptr);
        bf16_to_f16(m.yn, m.yn, T * K, m.cs);
        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
