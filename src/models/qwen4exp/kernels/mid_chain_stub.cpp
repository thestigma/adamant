// src/models/qwen4exp/kernels/mid_chain_stub.cpp - the mid chain's host surface without its kernels.
//
// mid_chain.cu is a v0.7.1-only persistent kernel whose phases hand over through mbarrier/TMA staging
// (TmaDesc, mbar_expect_tx, bulk_g2s in attn_chain_kernel.cuh), so the target is excluded from the
// sm_86/sm_89 build like prefill_fp4. The entry points keep the exact semantics the fork point had:
// the chain is never supported, so record_layer.cpp's mid_ok stays false and the recorder takes the
// non-mid-chain route (the separate dense_tc/dec_gdn_rec/dense_tc_pair passes -- the bits the port
// has always run). init() allocates nothing; out_exact() reports "no exact row" so `ma.out` is false
// and the projection would run as dense_tc if the chain were ever entered; the launch aborts loudly.
//
// hermes_session=local-85cbfbbb3cb2933af6b13eef1575dd5871099253926ee713fee92d4218eb579f created=2026-12-08 purpose="Rebase step 4 mid-chain carve-out"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::kernels {

void mid_chain_init() {}

bool mid_chain_supported(const MidChainArgs& /*a*/) { return false; }

int mid_chain_ring_slots(int /*type_q*/, int /*type_z*/, int /*type_o*/) { return 0; }

bool mid_chain_out_exact(int /*type_o*/, const void* /*wo*/) { return false; }

void mid_chain(const MidChainArgs& /*a*/, void* /*stream*/) {
    std::fprintf(stderr, "mid_chain: the persistent mid chain needs sm_90 TMA (excluded from this build)\n");
    std::abort();   // unreachable: every caller gates on mid_chain_supported()
}

}  // namespace basalt::kernels
