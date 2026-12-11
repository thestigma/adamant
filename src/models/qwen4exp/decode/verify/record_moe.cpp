#include "common.hpp"
#include "record.hpp"
#include "basalt/kernels/wait_abort.hpp"   // the step-9 v120: ev_record registry
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include <exception>
#include <string>

// the step-9 v95b: the counter lives in basalt::core (capture.cpp's namespace)
namespace basalt::core { extern unsigned g_basalt_graph_stamp; }

namespace basalt::core {
using namespace verify_detail;

// post(l, group): experts, combine
bool Verifier::WindowRecorder::post(int64_t l) {
    using namespace basalt::kernels;
    if (g.dense()) {
        // the step-9 v113 (GLM E1): post(l)'s boundary stamp (dense early-return arm)
        if (v_.ev_post_.size() > (size_t) (l - v_.lb_)) basalt::kernels::ev_record("post-boundary", v_.ev_post_[(size_t) (l - v_.lb_)], cs);
        return layer_tail(l);   // the feed-forward ran in `pre`
    }
    const int n = T;
    const uint32_t ring = (uint32_t) (l - v_.lb_ + 1);
    const int64_t cap = (int64_t) n * K, capx = (int64_t) v_.max_t_ * K;
    int32_t* pl = v_.plan_;
    const int32_t* p_counts = pl;
    const int32_t* p_start = pl + 4;
    const int32_t* p_dst = p_start + capx + 1;
    const int32_t* p_tok = p_dst + capx;
    const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
    const unsigned long long* p_ptr2 = p_ptr + capx;
    const int32_t* p_start2 = pl + ptr_off + 4 * capx;
    float* hit_out = v_.hit_out_;
    float* parts_out = v_.parts_;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    // the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
    // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
    auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf) {
        // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
        const auto& f = lay.fmt[(size_t) l];
        const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
        native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                              v_.nat_xq_, v_.hit_scratch_, dst_buf, cs, gy, (uint32_t*) v_.dm_->m_strip);
    };
    // the step-9 cycle cut: lz_next/pf hoisted to function scope so the relocated lazy-commit
    // branch (below the ev_join_[l] wait) sees them; the dm block still fills pf.
    const bool lz_next = lazy && l + 1 < v_.le_ && (lazy_layer(l + 1) || is_qsa_layer(g, l + 1));
    GdnLazyPf pf;
    bool lz_forked = false;   // the step-9 cycle cut: set at the lz branch's lz_fork_ record
    if (dm) {   // CUDA0's entries straight into their parts rows; the other tiers are read by the combine
        stamp(l, 19);
        const auto& f = lay.fmt[(size_t) l];
        const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
        // the grouped call's activation: the layer input's float rows (the route kernel's xm) or the q8_1 rows, by the
        // layer's activation kind (as native_expert_act_rows)
        const void* gx = f.gu_act == basalt::kernels::cpu::kNativeActF32 ? (const void*) v_.mixed_ : (const void*) v_.nat_xq_;
        DmPlan* P = v_.dm_->plan;
        // the next GDN layer's commit (and later ones while this layer waits for the CPU), and the next layer's
        // projection weights into L2 while this layer's combine waits
        if (lz_next) {
            {
                const LayerView nv(wt, l + 1);
                const char* names_gdn[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"};
                const char* names_qsa[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight",
                                           "indexer.k_proj.weight", "attn_output.weight"};
                const bool qsa = is_qsa_layer(g, l + 1);
                const int nr = qsa ? 6 : 3;
                int r = 0;
                auto add = [&](const void* p, uint64_t b) {
                    if (p == nullptr || (b & ~15ull) == 0) return;
                    if (r == kLazyPfRanges) { note_fallback("lazy L2 prefetch list full: a range is left out", kLazyPfRanges, qsa ? 1 : 0); return; }
                    pf.p[r] = p; pf.n[r++] = b & ~15ull;
                };
                for (int i = 0; i < nr; ++i) {
                    const WeightRef* w = nv.get(qsa ? names_qsa[i] : names_gdn[i]);
                    if (w == nullptr) continue;
                    if (w->native_data != nullptr)
                        add(w->native_data, (uint64_t) iq_row_bytes(w->native_type, w->ne0) * (uint64_t) w->ne1);
                    else
                        add(w->data, w->bytes);
                }
                // then the FFN read's matrices: its 8-bit copies (codes and scales are one range), the router and
                // the shared expert's gate row
                for (const char* nm : {"hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_up.weight"}) {
                    const WeightRef* w = nv.get(nm);
                    basalt::kernels::Hc8View hv;
                    if (w != nullptr && basalt::kernels::hc8_view(w->data, hv)) add(hv.q, hv.bytes);
                }
                for (const char* nm : {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"}) {
                    const WeightRef* w = nv.get(nm);
                    if (w != nullptr) add(w->data, w->bytes);
                }
                pf.ids = v_.ids_; pf.n_ids = n * (int) K; pf.n_expert = (int) g.n_expert; pf.ptab = v_.dm_->ptab0 + l * g.n_expert;
            }
        }
        if (lz_next) {
            // the step-9 v64: the v46 ev_join_[l] fork edge is RETIRED -- v49 (11:39)
            // and v54 (12:03) show join[32]='r' (the recorded ev_join_ edge COMPLETED)
            // yet word 41=32 (ring 33's combine never entered): the ev_join_ fork's
            // wait_event on lz_s_ is itself the starved link. Back to the dedicated
            // lz_fork_ edge (the 09:15 pre-cut :104 shape) with the live :216 skip --
            // the v46 x live-guard cross was never smoked; v56 mapped cseen + v60
            // dumps + v62/v63 priority/PDL exonerations all stay
            basalt::kernels::ev_record("lz_fork_", v_.lz_fork_, cs);
            cudaStreamWaitEvent(v_.lz_s_, v_.lz_fork_, 0);
            // the step-9 v108: the DIAGNOSTIC pre-raise -- the host writes the ring's mark
            // into cseen (the v99b Portable page) BEFORE the lazy commit's launch, so
            // tier_wait's stop poll sees the value at its FIRST read: if the run passes,
            // the sole broken leg is the GPU->host visibility of the combine's :380 mark
            // (the host's own dm_note read lands per v99b, so the address is right); if it
            // still wedges at kind 32, the commit polls a DIFFERENT translation than the
            // host writes -- and the v99b alias itself is the flaw. NOT a fix: the ring
            // order (the 258993f2 re-poll's premise) is intentionally violated for one run
            if (v_.dm_->h_cseen != nullptr)
                *(volatile uint32_t*) v_.dm_->h_cseen = (uint32_t) ring;
            gdn_commit_lazy(lazy_args, v_.commit_ctl_,
                            lazy_layer(l + 1) ? (int) (gdn_idx[(size_t) (l + 1)] - gdn_first) : 0,
                            // the step-9 v110 (Qwen4Max round-6 §2): stop=nullptr -- the
                            // expert's structural read is VERIFIED in the tree: lz_fork_
                            // records at :119 and dec_moe_combine records at :280 of the
                            // SAME post(l), so commit(l+1) and combine(l+1) are siblings
                            // after the fork point -- there is NO cycle in the recorder
                            // order (the v46-v109 'cycle' model was wrong, which is why
                            // v1/v4/v6 cleared the stream and v52/v81/v91 died 'unjoined':
                            // the :252 wait was never a back-edge). The cseen gate only
                            // enables speculative extra claiming (a correctness hazard:
                            // it commits layers whose h_L_ the window has not produced)
                            // and the L2 prefetch (an optimization). With stop==nullptr
                            // the kernel claims exactly its must items, the :536-era
                            // early-return skips tier_wait entirely, lz_join_ fires
                            // promptly, and NOTHING waits on cseen -- the single-line
                            // removal of the fragile cross-stream dependency class
                            nullptr, ring, v_.lz_s_, v_.fin_blocks_, &pf,
                            (uint32_t*) v_.dm_->m_strip);
            basalt::kernels::ev_record("lz_join_", v_.lz_join_, v_.lz_s_);
            lz_open = true;
            lz_forked = true;   // the step-9 v2 shape (bisected: v4's fork-below-:189 fixes the
                                 // 48-ring wedge but deterministically crashes mtp prefill at
                                 // stream-sync -- v2 is the only cut proven cycle-free AND
                                 // mtp-clean; it keeps word 41 = 32 until the v4 regression is
                                 // root-caused)
        }
        if (glue_on) {
            DmGlueArgs ga;
            ga.ids = v_.ids_; ga.ptab = v_.dm_->ptab0 + l * g.n_expert;
            ga.n_tok = n; ga.k = (int) K; ga.n_expert = (int) g.n_expert;
            ga.plan = P; ga.xq = v_.nat_xq_;
            { ga.ring_on = true; ga.ring = glue_ring; }
            if (v_.dm_->landed_pin != nullptr) {
                ga.landed = v_.dm_->landed + (l - v_.lb_);
                ga.landed_need = v_.dm_->landed + v_.dm_->rings;
                ga.landed_stop = v_.dm_->m_w + 60;
            }
            dec_moe_glue(L, ga, v_.hit_scratch_, parts_out, (int) cap, cs);
        } else if (v_.dm_->vram >= 0 && f.gu_act != basalt::kernels::cpu::kNativeActF32) {   // the persistent kernel reads q8_1 rows
            v_.landed_glue_ = false;
            dec_moe_vram(L, P, v_.nat_xq_, v_.dm_->vscr, parts_out, v_.dm_->vsync, cs, v_.dm_->vram,
                         (int) cap);
        } else {
            v_.landed_glue_ = false;
            native_expert_grouped(L, P->ptr, P->start, P->counts, P->dst, P->tok, cap, cap,
                                  gx, v_.hit_scratch_, parts_out, cs, 0, (uint32_t*) v_.dm_->m_strip);
        }
        if (v_.dm_->stage_src != nullptr && v_.batch_rec_) {   // the staged share, once its copy is in staging
            cudaStreamWaitEvent(cs, v_.dm_->st_join, 0);
            PdlScope pst(false);
            native_expert_grouped(L, P->sptr, P->sstart, P->scounts, P->sdst, P->stok, cap, cap, gx,
                                  v_.hit_scratch_, parts_out, cs, kPcieGroupRows, (uint32_t*) v_.dm_->m_strip);
        }
        stamp(l, 20);
        stamp(l, 21);
        stamp(l, 22);
    } else if (v_.ar_on()) {
        stamp(l, 19);
        if (v_.tile_layer(l)) {   // every entry's bits are its own at any window size (expert_tile.cuh)
            const auto& f = lay.fmt[(size_t) l];
            basalt::kernels::moe::Experts ex;
            ex.n_expert = (int) g.n_expert;
            ex.hidden = (int) f.n_embd;
            ex.ff = (int) f.n_ff;
            const basalt::kernels::moe::TilePlan tp{p_ptr, p_start, p_counts, p_dst, p_tok, n * (int) K};
            uint16_t* h16 = static_cast<uint16_t*>(v_.hit_scratch_);
            PdlScope ps(pdl);   // after the plan's kernel; gate/up and down wait for their inputs (moe_tile.cu)
            basalt::kernels::moe::gate_up_tile(ex, tp, v_.mixed_, n, v_.xh16_, h16, cs);
            basalt::kernels::moe::down_tile(ex, tp, h16, parts_out, cs);
        } else {
            grouped(p_ptr, p_start, p_counts, 0, parts_out);
        }
        stamp(l, 20);
    } else {
        if (v_.device_plan_) {   // skipped when the device planned this group (all its experts resident)
            wait_flag_ge_or(v_.m_flagA_, ring, v_.skip_, cs);
            copy_i32_from_mapped_unless(pl, v_.m_plan_, v_.plan_i32_, v_.skip_, ring, cs);
        } else {
            wait_flag_ge(v_.m_flagA_, ring, cs);                  // the pool published this group's GPU plan
            copy_i32_from_mapped(pl, v_.m_plan_, v_.plan_i32_, cs);
        }
        stamp(l, 19);
        grouped(p_ptr, p_start, p_counts, 0, hit_out);
        stamp(l, 20);
        if (v_.device_plan_) wait_flag_ge_or(v_.m_flagB_, ring, v_.skip_, cs);
        else wait_flag_ge(v_.m_flagB_, ring, cs);                 // the PCIe groups are planned
        {   // stage them with a copy kernel, then point at staging (timed in a batch window: the rate the copies reach beside the pool)
            const int64_t per = kStagingBlobs;
            uint8_t* stage = v_.staging_;
            const bool timed = v_.batch_rec_ && v_.link_st_ != nullptr && !v_.prof_on_;
            if (timed) gpu_stamp(v_.link_st_ + 2 * (l - v_.lb_), 0, cs);
            fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
            rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
            if (timed) gpu_stamp(v_.link_st_ + 2 * (l - v_.lb_), 1, cs);
        }
        stamp(l, 21);
        // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (none when the
        // share is 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
        grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRowsHost, hit_out);
        stamp(l, 22);
        if (v_.device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
            wait_flag_ge_or(v_.m_flag_, ring, v_.skip_, cs);
            copy_or_zero_from_mapped(parts_out, v_.m_ymiss_, (long long) n * K * N,
                                     v_.skip_, ring, cs);
        } else {
            wait_flag_ge(v_.m_flag_, ring, cs);               // the CPU's share is in the mapped rows
            stamp(l, 23);
            // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
            copy_rows_from_mapped(parts_out, v_.m_ymiss_, (int64_t) n * K, N,
                                  p_dst, p_counts + 1, cs);
        }
        moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
    }
    // the step-9 cycle cut (Qwen4Max round-5 §6 / Q-new-3): the ev_join_[l] wait orders cs_
    // (hence combine(l+1) and every later cs_ node) behind the shared chain, while the
    // side-stream commit(l+1) -- forked from cs_ ABOVE this wait -- spins for a cseen(l+1) that
    // only combine(l+1) can raise: combine(l+1) -> ev_join_[l] -> sh_cs_ (forked below the
    // lz_fork_ point) -> ... -> commit(l+1) -> cseen(l+1) -> combine(l+1). The back-edge is
    // THIS wait: skip it when the branch already forked (the z-side inputs pf/ids_/ptab0 were
    // read before the fork, so the chain's own ordering stays intact).
    if (!lz_forked && !v_.prof_on_ && (v_.sh_hi_ != nullptr || v_.sh_cs_ != nullptr) && v_.ev_fork_ != nullptr &&
        l - v_.lb_ >= 0 && (size_t) (l - v_.lb_) < v_.ev_join_.size() && v_.ev_join_[(size_t) (l - v_.lb_)] != nullptr) {
        // the step-9 v115: the v2 differential on the v110/v111 base -- v2 (436cf075)
        // was the ONLY mtp-CLEAN :104-fork shape, and its unique trait is skipping
        // THIS wait (the :250 !lz_forked guard excludes forking layers; v110/v111 run
        // it). v115 skips :252 while KEEPING v111's :266 ring-join: if mtp goes clean,
        // the ev_join_ cs_ edge (the shared-chain completion joining the combine's
        // stream) is the crash correlate -- if it still crashes, the correlate is the
        // :266 join or the must-only shape, and v116 runs the :266-off cross.
        // (The guard is redundant with :250's !lz_forked -- kept for explicitness.)
        if (!lz_forked) cudaStreamWaitEvent(cs, v_.ev_join_[(size_t) (l - v_.lb_)], 0);
        // the step-9 v81: the ring-launch back-edge skipped on the forked shape -- the
        // :232-236 comment ALREADY names THIS wait as 'the back-edge' of the
        // combine -> ev_join_[l] -> sh_cs_ -> commit(l+1) -> cseen(l+1) -> combine(l+1)
        // cycle, yet the :238 guard only covers the ev_join_ wait; with v80's live :216
        // skip the ring fork (ev_ring_join_ recorded on ring_hi_ at record_layer.cpp:446,
        // ringJ=- in every L1 matrix) stays the surviving cs_ anchor ahead of combine(33)
        // the step-9 v91: the :240 ring-launch wait guarded with the VERIFIED-LIVE flag
        // on the v83 join-legal shape (v72b's pre-cut :216 + the live-guarded :54 tail) --
        // v81/v82's 'unjoined work' ran with :216 SKIPPED (the mid-window cut); the
        // :54-tail-skip line (v46/v49/v72b/v83/v90) is the only capture-legal back-edge
        // cut, so the ring fork's own cs_ anchor (record_layer.cpp:446 records
        // ev_ring_join_ on ring_hi_; ringJ=- in every L1 matrix) drops for the forking
        // window while :216 keeps lz_join_ joined for EndCapture
        if (ring_fork) cudaStreamWaitEvent(cs, v_.ev_ring_join_, 0);   // v92: pre-cut
    }
    // the step-9 v117 (GLM 5.3 followup1 §2): the co-occurrence telemetry -- ring_fork
    // (pk_ring && !glue_on) and lz_forked (lazy && l+1<le_ && lazy(l+1)) must co-occur
    // for the :266-skipped race to be LIVE; without this line a green/black v111 is
    // uninformative (glue shape => race dormant). One raw log per forking layer.
    if (dm && ring_fork)
        basalt::log::raw("v117 l=%lld glue=%d ring_fork=%d lz_next=%d lz_forked=%d",
                         (long long) l, (int) glue_on, (int) ring_fork,
                         (int) lz_next, (int) lz_forked);
    // the step-9 v111 (GLM 5.3 round-6 §3/§6.1): the ev_ring_join_ wait sits INSIDE the
    // :250 'if (!lz_forked && ...)' block, so on FORKING layers (lz_forked set at :148)
    // BOTH the :252 ev_join_ and the :266 ev_ring_join_ waits are skipped -- dropping the
    // ordering edge that puts cs_ behind ring_hi_'s mode-2 route header writes. The
    // WAITC gate's ring_hdr->n_cpu/ring_counts[3] reads then race the route store: the
    // '4dcc6b34/a90fc15d GPU reads 0 / host dump reads 80' family = a self-inflicted data
    // race, not WDDM incoherence -- and a correctness bug (wrong gate on running rings).
    // Restore the join on the forking shape too: ring_hi_'s route(l+1) is recorded in
    // pre(l+1) -- ABOVE the :119 fork -- so this adds no cycle; v91's 'unjoined work'
    // died on the :216-MID skip, not on this edge, and :216 stays pre-cut (v109d).
    // the step-9 v116: the :266 re-join RETIRED on the forking shape (back to v110's
    // :250-guarded state) -- v115 proved the :252 skip alone does NOT reproduce v2's
    // mtp-clean state, so the surviving correlates are (a) v110's stop=nullptr spin
    // removal or (b) v111's :266 join; v116 isolates (b): if v116 (= v110 exactly)
    // crashes and v111 crashed too, (b) is exonerated and (a) is the correlate --
    // meaning the mtp relay expects the commit's cseen-gated timing, i.e. the must-only
    // commit drains EARLIER than the spinning commit did, and the relay's R_rows
    // lifetime assumes the later drain. v117 then tests the spin back (stop=cseen).
    if (dm) {
        // the combine polls the peers' rows themselves (with further peers always: the wait counts one done word);
        // one peer's done word also ends the poll, but with further peers only a release does (word 60).  Without
        // --wait-stats it also waits for the CPU pool's word itself, with no wait launch before it.
        const bool dm_tag = v_.dm_->tags || (v_.dm_->tag && (v_.dm_->wstat == nullptr || !v_.dm_->xp.empty()));
        const volatile uint32_t* tag_done = !dm_tag ? nullptr : v_.dm_->xp.empty() ? v_.dm_->m_w + 16 : v_.dm_->m_w + 60;
        if (!v_.dm_->tags) {
            PdlScope pw(false);
            dec_moe_wait(v_.dm_->plan, v_.dm_->m_w + 16, v_.m_flag_, ring, cs, v_.dm_->wstat, (int) l, true, dm_tag);
        }   // true: the combine is the wait's programmatic dependent
        stamp(l, 23);
        try {
            dec_moe_combine(v_.parts_, v_.dm_->m_rows, v_.m_ymiss_, v_.dm_->plan, v_.w_, v_.shared_, v_.bo_, N, K, n, nullptr, nullptr,
                            ring, cs, !v_.dm_->tags, tag_done, v_.dm_->tags ? v_.m_flag_ : nullptr, v_.dm_->cseen,
                            sh_read ? v_.sh_g_ : nullptr, (uint32_t*) v_.dm_->m_strip, v_.dm_->h_ring + (ring - 1),
                            v_.dm_->landed, g_basalt_graph_stamp,
                            v_.dm_->tags ? (uint32_t*) v_.dm_->landed_pin : nullptr);   // v98: the Portable page (slot 0)
        } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
    } else if (n == 1 && l + 1 < v_.le_ && !cvec().covers(l) && dec_hc && K <= 16) {
        // a one-token step: the next layer's first read forms it (flush_comb when that read does not apply it); a
        // wide window keeps the kernel, whose work the read would repeat per token
        comb_def = true;
    } else if (n > 1) {   // one launch for the window's rows
        try {
            native_moe_combine_multi(v_.parts_, v_.w_, v_.shared_, v_.bo_, N, K, n, cs);
        } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
    } else
    for (int t = 0; t < T; ++t) {
        MoEBuffers mb = ss.moe;
        mb.weights = v_.w_ + t * K; mb.shared = v_.shared_ + t * N;
        if (!moe_combine_parts(g, l, K, mb, v_.parts_ + (size_t) t * K * N, v_.bo_ + t * N, cs, err)) return false;
    }
    stamp(l, 24);
    return layer_tail(l);
}

void Verifier::WindowRecorder::flush_comb() {
    comb_def = false;
    basalt::kernels::native_moe_combine_multi(v_.parts_, v_.w_, v_.shared_, v_.bo_, g.n_embd, K, T, cs);
}

// the layer's output is written (the last layer's, when the head does not fuse it) and a control vector applied
bool Verifier::WindowRecorder::layer_tail(int64_t l) {
    using namespace basalt::kernels;
    const int n = T;
    if (l == g.n_layers - 1) {
        if (!fuse_head_gr) {
            for (int t = 0; t < T; ++t) gr_write(Rt(t), v_.bo_ + t * N, v_.inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(0), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
        }
    } else if (cvec().covers(l)) {
        cvec_apply(Rt(0), l, n, HC * N, v_.bo_, N, v_.inj2_, HC, true, cs);
    }
    return true;
}

// a dense model's feed-forward: gate and up on the ffn read's rows, silu(gate) * up, down, into the layer's output
bool Verifier::WindowRecorder::dense_ffn(int64_t l, const LayerView& v) {
    using namespace basalt::kernels;
    const int n = T;
    const WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                    *wd = need(v, "ffn_down.weight", err);
    if (!wg || !wu || !wd) return false;
    if (!native_of(wg, v.name("ffn_gate.weight"), err) || !native_of(wu, v.name("ffn_up.weight"), err) ||
        !native_of(wd, v.name("ffn_down.weight"), err))
        return false;
    NativeSharedWeights nsw;
    nsw.gate_type = wg->native_type; nsw.gate_data = wg->native_data;
    nsw.up_type = wu->native_type; nsw.up_data = wu->native_data;
    nsw.down_type = wd->native_type; nsw.down_data = wd->native_data;
    nsw.q8_1 = v_.xq_;
    try {
        PdlScope psh(false);
        native_quantize_q8_1(v_.mixed_, v_.xq_, (int) N, n, cs);
        shared_expert_multi_rows(n, nsw, nullptr, v_.sh_gate_, v_.sh_up_, v_.bo_, N, g.n_ff, cs);
    } catch (const std::exception& e) {
        err = std::string("verify dense feed-forward: ") + e.what();
        return false;
    }
    stamp(l, 18);
    // the step-9 v113 (GLM E1): post(l)'s boundary stamp (the main return)
    if (v_.ev_post_.size() > (size_t) (l - v_.lb_)) basalt::kernels::ev_record("post-boundary", v_.ev_post_[(size_t) (l - v_.lb_)], cs);
    return true;
}

}  // namespace basalt::core
