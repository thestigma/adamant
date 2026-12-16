#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/elementwise.hpp"   // DIAGNOSTIC (TEMPORARY): copy_from_mapped for the in-graph tap
#include "basalt/core/diag.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t rope_pos = (int32_t) (pos0 + t) + solo_rope_off_;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) (h_flag_ + 8) = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
    // DIAGNOSTIC (TEMPORARY, NOT for commit): the round-6 geometry printf -- every window's
    // (base, T) with the live max_t_/solo_max_t, both trees, one line per run().
    basalt::log::info("verify geom", "stage base=%lld T=%d max_t=%d solo_max=%d", (long long) pos0, T,
                      max_t_, solo_max_t());
}

// One window through every stage: all of them launch first (a later stage's graph waits on the hand-off flag its
// predecessor's graph raises), then the host serves each stage's rings in turn.  Stages that share a card (a split's
// reference with both on CUDA0, --diag-gpu-same) launch each once the one before has ended: a later stage's wait for
// the hand-off would hold the card its predecessor's layers need, and the window would never reach its first ring.
bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const std::function<void()> served = std::move(served_hook_);
    served_hook_ = nullptr;
    bool one_card = false;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->lb_ > 0 && v->h_flag_ != nullptr) *(volatile uint32_t*) (v->h_flag_ + 12) = 0;
        one_card = one_card || (v->next_ != nullptr && v->next_->device_ == device_);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto release_from = [](Verifier* first, Verifier* stop) {
        for (Verifier* s = first; s != stop; s = s->next_) {
            s->release_gpu_waits(5000);
            (void) s->peer_released();
        }
    };
    for (Verifier* v = this; v != nullptr && !one_card; v = v->next_)
        if (!v->run_begin(T, tokens, pos0, err)) {
            release_from(this, v);
            return false;
        }
    void* u = user;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (one_card && !v->run_begin(T, tokens, pos0, err)) return false;
        if (!v->run_serve(pool, u, err)) {
            release_from(v, one_card ? v->next_ : nullptr);
            return false;
        }
        if (v->next_ == nullptr && served) served();
        if (v->next_ == nullptr && !v->commit_early(err)) return false;
        if (!v->run_end(v->next_ == nullptr ? out : nullptr, err)) {
            release_from(v->next_, one_card ? v->next_ : nullptr);
            return false;
        }
        u = v->next_user_;
    }
    // DIAGNOSTIC (TEMPORARY, NOT for commit): the PER-WINDOW trajectory. run() is the true
    // per-window choke point on both trees, so this captures every window -- including the
    // prefill windows at pos 0, 8, 16, ... that never reach commit(), which is why every
    // dump to date started at position 96. R_ holds this window's final rows until the next
    // run() overwrites them.
    if (!dump_win_path_.empty()) dump_rows(dump_win_path_, T, pos0);
    return true;
}

// The window's staging and launch, and the flags that need no host service.
bool Verifier::run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after) {
    using namespace basalt::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > solo_max_t()) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    refresh_ar();
    // DIAGNOSTIC (TEMPORARY, RB3 round-2 12-16, Sol-6.2 session 3): graph decision for this solo window
    {
        const bool ex = T < 9 && exec_[T], exn = T < 9 && exec_nr_[T];
        const bool st = T < 9 && stale_[T], stn = T < 9 && stale_nr_[T];
        const char* cls = (ex || exn) ? ((st || stn) ? "stale" : "replay") : "missing";
        basalt::log::info("basalt verify", "rb3diag: GRAPH pos0=%lld T=%d ar_off=%lld staged=%d exec=%d exec_nr=%d stale=%d stale_nr=%d class=%s",
                          (long long) pos0, T, (long long) ar_off_, staged_ ? 1 : 0,
                          ex ? 1 : 0, exn ? 1 : 0, st ? 1 : 0, stn ? 1 : 0, cls);
    }
    if (!capture(T, err) || !capture_commit(err)) return false;
    DecodeGaps& gm = decode_gaps();
    gm.mark(11);
    const Clock::time_point t0 = Clock::now();
    decode_events().record(DecodeEvents::kRunEntry, cs_, 1);
    if (!staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool ple_on = ss.ple.ready() && ple_stage();
    static const bool ple_check = basalt::core::exp_flag("ple_dev", 0) == 2;   // both gathers, compared at the end
    const bool do_ple = ple_on && (ple_dev_ == nullptr || ple_check);   // the host's gather
    if (ple_on && ple_dev_ != nullptr) {
        h_pprev_[0] = ss.ple_prev[0];
        h_pprev_[1] = ss.ple_prev[1];
    }
    fl_.ple_rows.resize((size_t) kVerifyMaxT * PLE_N_HEADS);
    uint32_t* const ple_rows = fl_.ple_rows.data();
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        ss.ple.table->prefetch_batch(ple_rows, (size_t) T);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gm.mark(12);
    gs_split_ = dm_ != nullptr && gs_mixl_ != nullptr;
    if (gs_split_ && !gs_live_ && !gs_move(true, err)) return false;
    if (dm_ != nullptr) {   // this window's residency, then the peer window ahead of CUDA0's
        if (!dm_begin(err, &gm)) return false;
    }
    ms_host += ms_since(t0);
    if (prof_on_) decode_gaps().verify_end = 0;   // set again only by a collected window
    const Clock::time_point tl = Clock::now();
    DecodeEvents& dev = decode_events();
    dev.stamp(5);
    if (next_ == nullptr && dev.on) { dev.next_window(); dev.record(DecodeEvents::kVerifyPre, cs_); }
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // an async commit still running: the window's first node waits for it once the commit's begin kernel has run (the
    // device then knows the epoch); if that does not happen within moments, the window follows the commit on the device
    if (!finisher_on() || (commit_pending_ && !commit_begun()))
        order_after_commit(true);
    if (after != nullptr) cudaStreamWaitEvent(cs_, after, 0);   // behind another verifier's work on the same state
    if (wait_ev_ != nullptr) {
        cudaStreamWaitEvent(cs_, wait_ev_, 0);
        wait_ev_ = nullptr;
    }
    *(volatile int32_t*) h_head_from_ = head_sampling_ ? std::clamp(head_from_, 0, T) : T;
    head_from_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    set_head_keep(head_keep());
    if (!hs_launch(T, err)) {
        if (dm_ != nullptr) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    const cudaError_t le = cudaGraphLaunch(ar_off_ ? exec_nr_[T] : exec_[T], cs_);
    in_place_run_ = T == 1 ? (ar_off_ ? 1 : 0) : -1;
    if (next_ == nullptr) dev.record(DecodeEvents::kVerifyPost, cs_);
    ms_launch += ms_since(tl);
    if (le != cudaSuccess) {
        if (dm_ != nullptr) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    lz_pending_ = false;   // the window applies the lazy layers (lazy_on) before their GDN kernels
    lz_forked_ = false;   // the step-9 v47: fresh window; the :216 observation sets it live
    // a sampled or penalized request's head sampling queued behind the window now, not after a sync
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool biased = sampling_.logit_bias != nullptr;
    const bool early_sample = le_ >= g.n_layers && head_sampling_ && (sampled || hist_d_ != nullptr || biased);
    // the draft probe: row t asks for the probability of the window's token t + 1
    const bool probe = draft_probe_ && head_sampling_ && sampled && T > 1 && le_ >= g.n_layers;
    // the sampled rows' kept lists; the wide path keeps none
    top_valid_ = head_sampling_ && sampled && le_ >= g.n_layers &&
                 sampler_list_len(sampling_.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
    if (probe)
        for (int t = 0; t + 1 < T; ++t) h_q_[t] = tokens[t + 1];
    if (early_sample) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
    }
    (void) cudaStreamQuery(cs_);
    if (taps_hook_) {
        const std::function<void()> f = std::move(taps_hook_);
        taps_hook_ = nullptr;
        f();
    }
    if (auto f = take_post_launch()) f();
    gm.mark(15);
    fl_.T = T;
    fl_.pos0 = pos0;
    fl_.k = 0;
    fl_.waiting = false;
    fl_.do_ple = do_ple;
    fl_.sampled = sampled;
    fl_.biased = biased;
    fl_.early_sample = early_sample;
    fl_.probe = probe;
    if (ar_on()) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            ms_host += ms_since(tp);
        }
        ar_handoff();
    } else {
    // the side branch of layer 1's PLE projections (and a stage starting at layer 1) waits for the rows alone
    const bool ple_early = (ple_side_ || lb_ == 1) && do_ple;
    if (ple_early) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        *(volatile uint32_t*) (h_flag_ + 8) = 1;
        ms_host += ms_since(tp);
    }
    fl_.ple_early = ple_early;
    }
    return true;
}

// The host's side of the window: each layer's ring, served as the GPU reaches it.
bool Verifier::run_serve(PoolMultiFn pool, void* user, std::string& err) {
    for (;;) {
        const int r = serve_poll(pool, user, err);
        if (r != 0) return r > 0;
        basalt::platform::cpu_relax();
    }
}

int Verifier::serve_poll(PoolMultiFn pool, void* user, std::string& err) {
    using namespace basalt::kernels;
    if (ar_on()) return 1;   // the graph plans every layer on the device
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_.T;
    const bool do_ple = fl_.do_ple, ple_early = fl_.ple_early;
    const uint32_t* const ple_rows = fl_.ple_rows.data();
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    while (fl_.k < steps) {
        const int64_t k = fl_.k;
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        if (!fl_.waiting) {
            fl_.waiting = true;
            // the step-9 E1b fix: this branch is re-entered after every `return 0` spin slice --
            // re-stamping wait_t0 made every ring log 'observed at 0 ms'. Stamp once per flight.
            // RB1-RB2 class fix (Sol-6.2 consult, 12-16): `fl_.spins` is NOT reset by run_begin()
            // (:228-229 reset k/waiting only), so a ring that timed out or completed with a nonzero
            // spin count left spins > 0; the NEXT flight's first wait saw spins != 0, skipped the
            // stamp, inherited a stale wait_t0 -- and the 120 s watchdog fired within the same
            // second ('verify: timed out at layer 0; 0 rings published', deterministic on round 2
            // of a reused server). spins is cleared two lines below, so 'once per flight' holds.
            fl_.wait_t0 = Clock::now();
            fl_.last_flush = Clock::now();
            fl_.spins = 0;
            progress_at("verify window: waiting for the GPU to reach layer", l);
        }
        if (*seq < want) {
            if ((++fl_.spins & 1023u) != 0) return 0;
            if (basalt::kernels::wait_abort_code() != 0) {   // the step-9 E1: a bounded device wait
                // aborted -- stop serving garbage rings; report the TRUE layer and dump at the wedge
                // (the v76/v87 strip[56] gate witness went with the drift-audit #11 pass; the
                // release_gpu_waits-BEFORE-dm_note words-only 0 ms arm stays).
                const bool drained = release_gpu_waits(0);
                const std::string words = dm_note();
                err = "verify: device wait aborted at layer " + std::to_string(l) + words + released_note(drained) + peer_released();
                return -1;
            }
            const auto now = Clock::now();
            if (now - fl_.last_flush > std::chrono::microseconds(2000)) {
                fl_.last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return -1;
                }
            }
            if (now - fl_.wait_t0 > std::chrono::seconds(120)) {   // the step-9 probe: 20 s could not cover a cold first CPU-tier dispatch
                // the caller ends the engine; no spin kernel may outlive it
                const std::string words = dm_note();   // read before the release overwrites them
                const bool drained = release_gpu_waits(5000);
                err = "verify: timed out at layer " + std::to_string(l) + words + released_note(drained) + peer_released();
                return -1;
            }
            return 0;
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        fl_.waiting = false;
        const Clock::time_point a = fl_.wait_t0;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        const int n = T;
        progress_at("verify window: the CPU experts of layer", l);
        if (dm_ != nullptr) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& R = dm_->h_ring[k];
            sink_.ext_kind = R.kind;
            if (pool != nullptr)
                pool(user, dm_->h_x + (size_t) k * dm_->x_stride, R.ids, n, ss.k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr)
            pool(user, h_x_, h_ids_, n, ss.k,
                 h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !ple_early) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return -1;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            ms_host += ms_since(tp);
        }
        *flag = want;
        if (dm_ != nullptr && dm_->warm != nullptr && l + 1 < le_) {   // the next layer's warm-up
            CpuWarm& w = *dm_->warm;
            warm_pool_->idle_stop();
            w.layer = (int) (l + 1);
            w.n_tok = std::min(n, (int) kVerifyMaxT);
            w.xq = dm_->h_xq + (size_t) k * dm_->xq_stride;
            w.res0 = dm_->shadow0.data() + (size_t) (l + 1) * g.n_expert;
            w.res1 = dm_->pdev >= 0 ? dm_->shadow1.data() + (size_t) (l + 1) * g.n_expert : nullptr;
            w.arrive.store(0, std::memory_order_relaxed);
            w.ready.store(0, std::memory_order_relaxed);
            w.blob = nullptr;
            warm_pool_->idle_start(&warm_job, &w);
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        ++fl_.k;
    }
    if (dm_ != nullptr && dm_->warm != nullptr) warm_pool_->idle_stop();
    return 1;
}

// The window's results are garbage when one of its bounded device waits timed out (wait_abort.hpp).
bool Verifier::window_intact(std::string& err) {
    const unsigned long long code = basalt::kernels::wait_abort_code();
    if (code == 0) return true;
    err = "verify: a device wait timed out (" + basalt::kernels::wait_abort_text(code) + "); the window is discarded; restart the engine";
    return false;
}

// The zero-doorbell graph plans every layer on the device and never rings h_seq_: the host raises the hand-off once,
// after the window's PLE rows are in h_ple_, and then only waits for the window's end.
void Verifier::ar_handoff() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    *(volatile uint32_t*) h_flag_ = 1;
    *(volatile uint32_t*) (h_flag_ + 8) = 1;
}

bool Verifier::ar_plan_intact(std::string& err) {
    if (!ar_on() || ar_forced_ || h_plan_err_ == nullptr || *(volatile uint32_t*) h_plan_err_ == 0) return true;
    *(volatile uint32_t*) h_plan_err_ = 0;   // the table changed under the window
    err = "verify: the zero-doorbell plan met an expert that is not in VRAM (the residency table changed during the window)";
    return false;
}

// DIAGNOSTIC (TEMPORARY, NOT for commit): the round-6 per-read tap. Records one phase of one
// layer of the CURRENT window into the pinned arena; the D2H copies are recorded inside the
// captured graph (fixed pointers, so every replay refreshes the arena). Slot layout per phase:
//   R [T*HC*N] | bo-or-emb [T*N] | rs [T*HC] | inj [T*HC] | inj2 [T*HC] | lo [T*hc_lr] | mixed [T*N]
// Phase 0 fills emb (the broadcast seed's source) + R; phase 2 fills bo only (+R for scale).
// The per-record tags (window_id, base, T, layer, half, phase, geometry) are written by
// run_end()'s flush header, which mirrors the arena's fixed slot order.
void Verifier::tap(int layer, int half, int phase, int T) {
    using namespace basalt::kernels;   // copy_from_mapped (elementwise.hpp:104)
    if (tap_host_ == nullptr || layer > 1) return;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, LR = g.hc_lr;
    const int64_t RN = (int64_t) T * HC * N;
    const int64_t slot = 1 + (int64_t) layer * 4 + phase;   // slot 0: the seed (phase 0)
    float* d = tap_host_ + slot * (int64_t) tap_stride_;
    // DIAGNOSTIC (TEMPORARY): round-7 witness arming -- the l=0 read0 seam opens the window's
    // witness slot (NaN = 'never set'); the l=0 mixer seam brings the device accumulator
    // (xq_ xor-hashes + y_/z_/state sums-of-squares) into the arena's tail via the proven
    // in-graph copy_from_mapped. The header stores the raw bit patterns.
    if (layer == 0 && phase == 1) {
        tap_witness_pending_ = true;
        tap_w_xq_pre_ = tap_w_xq_post_ = tap_w_y_ = tap_w_z_ = tap_w_state_ = std::numeric_limits<float>::quiet_NaN();
        if (tap_witness_dev_ != nullptr) basalt::kernels::dec_gdn_tap_witness_reset(tap_witness_dev_, cs_);
        // DIAGNOSTIC (TEMPORARY, round 13): the post-reset accumulator into the arena tail
        // (floats [SLOTS*stride .. +8]: 5 words + padding) -- in-graph, so EVERY record's
        // header can read its own window's witnesses offline. Proves the reset fires per window.
        if (tap_witness_dev_ != nullptr) {
            copy_from_mapped(tap_host_ + 9 * (int64_t) tap_stride_, (const float*) tap_witness_dev_, 12, cs_);
            static bool once_t1 = false;
            if (!once_t1) { once_t1 = true;
                basalt::log::info("verify geom", "tap stamp phase1: tail=%p dev=%p stride=%d",
                                  (void*) (tap_host_ + 9 * (int64_t) tap_stride_), (void*) tap_witness_dev_, tap_stride_); }
        }
    }
    // DIAGNOSTIC (TEMPORARY): the round-6 in-graph cudaMemcpyAsync D2H proved dead on replay
    // (round 5/6: recorded memset + memcpys leave the pinned arena zero), so the taps use
    // copy_from_mapped -- the same float4 kernel the hand-off uses to write pinned host
    // inside the captured graph (record.cpp:52), i.e. the proven in-graph host-write path.
    copy_from_mapped(d, R_, RN, cs_);
    if (phase == 2) {
        copy_from_mapped(d + RN, bo_, (int64_t) T * N, cs_);
    } else if (phase == 0) {
        copy_from_mapped(d + RN, emb_, (int64_t) T * N, cs_);
    }
    if (phase >= 1) {
        float* p = d + RN + T * N;
        copy_from_mapped(p, rs_, (int64_t) T * HC, cs_); p += T * HC;
        copy_from_mapped(p, phase == 3 ? inj2_ : inj_, (int64_t) T * HC, cs_); p += T * HC;
        copy_from_mapped(p, phase == 3 ? inj_ : inj2_, (int64_t) T * HC, cs_); p += T * HC;
        copy_from_mapped(p, lo_, (int64_t) T * LR, cs_); p += T * LR;
        copy_from_mapped(p, mixed_, (int64_t) T * N, cs_);
        // DIAGNOSTIC (TEMPORARY, round 13): the FINAL per-window witness stamp -- the
        // l=1 phase-3 read0 is the first tap seam AFTER all l=0 gdn() witness writes
        // (xq_pre, state, z, y, xq_post), so the tail holds this window's final
        // accumulator. (record_layer only ever calls phase 3 at layer 1 -- a layer==0
        // gate here would be dead code, as round 13 proved.)
        if (layer == 1 && phase == 3 && tap_witness_dev_ != nullptr)
            copy_from_mapped(tap_host_ + 9 * (int64_t) tap_stride_, (const float*) tap_witness_dev_, 12, cs_);
    }
}

// The window's end: the GPU's finish, the profile, and on the last stage the head's picks.
bool Verifier::run_end(int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    DecodeGaps& gm = decode_gaps();
    const int T = fl_.T;
    const int64_t pos0 = fl_.pos0;
    const bool sampled = fl_.sampled, biased = fl_.biased, early_sample = fl_.early_sample, probe = fl_.probe;
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall watchdog
    // then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no spin kernel
    // outlives the process - which could leave the GPU in a lost state.  The wait itself stays a blocking sync: polling
    // with cudaStreamQuery here would cost decode time (a core calling the driver beside the expert workers).
    // the step-9 Qwen4Max 6.3: a commit forked in the last post() ran on lz_s_ -- the window's cs_
    // sync does not cover it, and cseen is never reset between windows, so an orphan's 60 s bound
    // burns against the NEXT window's marks and sets the sticky abort on a healthy window.
    if (lz_s_ != nullptr) cudaStreamSynchronize(lz_s_);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    gm.mark(-1);
    const bool dm_ok = dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (hs_two_ && head_screened_ && basalt::kernels::q80p_vhead_link_failed(hs_link_)) {
        err = "verify: the peer's share of the head did not answer; the window is discarded; restart the engine";
        return false;
    }
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    // DIAGNOSTIC (TEMPORARY, NOT for commit): the round-6 tap flush -- the arena the graph
    // refreshed during this window is appended to the tap file after the cs_ sync (the true
    // choke point on both trees). One header + the fixed slot array per window; parse
    // window_id/base offline. Header int32s:
    //   [0] magic  [1] window_id  [2] (int32)base  [3] T  [4] layer_count(2)  [5] phases(4)
    //   [6] stride floats  [7] n_embd  [8] hc  [9] hc_lr  [10] max_t_  [11] solo_max_t()
    //   [12] ar_on()  [13] gdn_gate_silu  [14] idx_pooled_stride  [15] idx_dim
    //   [16] tap_max_base_ (the flush ceiling in force)  [17..19] reserved
    //   [20] finiteness: count of non-finite floats over the whole arena (host-checked)
    if (tap_host_ != nullptr && !dump_tap_path_.empty()) {
        const ModelGeometry& g = *g_;
        const int T = last_t_;
        int64_t bad = 0;
        const int64_t total = (int64_t) (1 + 2 * 4) * tap_stride_;
        // The 3837-token warmup runs ~1900 prefill windows in the same process; the
        // analysis only needs the probe's windows (base <= tap_max_base_, default 256),
        // so skip the flush beyond the ceiling (the arena stays valid; the next
        // in-range window rewrites it).
        if (last_pos0_ > tap_max_base_) { ++tap_id_; }
        else {
        // DIAGNOSTIC (TEMPORARY): the round-13 per-record witness -- the header reads the
        // arena TAIL the graph stamped (post-reset at phase 1, final at phase 3). The
        // round-12 live D2H remained as a fallback for the first record if no tail stamp
        // was captured (NaN tail = 'never set' -> keep the live-read host members).
        if (tap_witness_pending_ && tap_witness_dev_ != nullptr) {
            basalt::kernels::TapWitness tw{};
            if (cudaMemcpy(&tw, tap_witness_dev_, sizeof tw, cudaMemcpyDeviceToHost) == cudaSuccess) {
                tap_w_xq_pre_ = *(const float*) &tw.xq_pre; tap_w_xq_post_ = *(const float*) &tw.xq_post;
                tap_w_y_ = tw.y_sos; tap_w_z_ = tw.z_sos; tap_w_state_ = tw.state_sos; tap_w_state_head_ = tw.state_head;
            }
            tap_witness_pending_ = false;
        }
        const float* tail = tap_host_ + 9 * (int64_t) tap_stride_;
        if (((uint32_t) *(const int32_t*) tail) != 0 || tail[1] != 0.f || tail[2] != 0.f ||
            tail[3] != 0.f || tail[4] != 0.f) {   // a stamped window's accumulator is never all-zero words
            tap_w_xq_pre_ = tail[0]; tap_w_xq_post_ = tail[1];
            tap_w_y_ = tail[2]; tap_w_z_ = tail[3]; tap_w_state_ = tail[4];
            tap_w_state_head_ = (uint32_t) *(const int32_t*) (tail + 5);   // round-13c: state[0] raw bits
        }
        for (int64_t i = 0; i < total; ++i) {
            const uint32_t u = (uint32_t) tap_host_[i];
            if (((u >> 23) & 0xFF) == 0xFF && (u & 0x7FFFFFu) != 0) ++bad;   // inf/nan exponent mask
        }
        const int32_t h[26] = {0x54415031, tap_id_, (int32_t) last_pos0_, T, 2, 4, tap_stride_,
                               (int32_t) g.n_embd, (int32_t) g.hc, (int32_t) g.hc_lr, max_t_, solo_max_t(),
                               (int32_t) ar_on(), (int32_t) g.gdn_gate_silu,
                               (int32_t) ss_->qsa_states[ss_->qsa_primary()].idx_pooled_stride,
                               (int32_t) g.idx_key_dim, (int32_t) tap_max_base_, (int32_t) last_tokens_[0],
                               0, (int32_t) tap_w_state_head_, (int32_t) bad,   // [19] round-13c: state[0] raw bits at the l=0 seam
                               /*[21..25] float bit patterns: rms(xq_) pre/post, rms(y_), rms(z_), rms(state)*/
                               (int32_t) *reinterpret_cast<const uint32_t*>(&tap_w_xq_pre_),
                               (int32_t) *reinterpret_cast<const uint32_t*>(&tap_w_xq_post_),
                               (int32_t) *reinterpret_cast<const uint32_t*>(&tap_w_y_),
                               (int32_t) *reinterpret_cast<const uint32_t*>(&tap_w_z_),
                               (int32_t) *reinterpret_cast<const uint32_t*>(&tap_w_state_)};
        if (FILE* f = std::fopen(dump_tap_path_.c_str(), "ab")) {
            std::fwrite(h, sizeof h, 1, f);
            // round 13: the arena is 9*stride SLOTS + an 8-float witness tail; the flush
            // must cover BOTH or the in-graph stamps never reach the file.
            std::fwrite(tap_host_, sizeof(float), (size_t) total + 12, f);   // round-13c: +12-float tail (5 witnesses + state_head + padding)
            std::fclose(f);
        } else {
            basalt::log::error("verify geom", "tap flush: cannot open %s", dump_tap_path_.c_str());
        }
        ++tap_id_;
        }
    }
    // DIAGNOSTIC (TEMPORARY, NOT for commit): round-6 payload 5 -- the analytic check's
    // weight inputs, dumped ONCE (device tensors: a plain D2H beside the synced stream, not
    // inside the graph). File <tap-path>.weights, per tensor: int32 name_len, name chars,
    // int32 dtype (0 f32 / 1 bf16), int64 layer, int64 half, int64 rows(=ne1), int64
    // cols(=ne0), int64 payload_bytes, then payload_bytes bytes (the arena's full w->bytes,
    // which may exceed rows*cols*esz with plane padding -- the parser MUST read the stated
    // length). norm is a 1-D [hc*n_embd] vector: rows=0, cols=10240.
    if (tap_host_ != nullptr && !dump_tap_path_.empty() && !tap_weights_done_) {
        tap_weights_done_ = true;
        if (FILE* f = std::fopen((dump_tap_path_ + ".weights").c_str(), "wb")) {
            const int64_t N = g_->n_embd, HC = g_->hc, LR = g_->hc_lr;
            const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
            for (int64_t l = 0; l <= 1; ++l) {
                const LayerView lv(*wt_, l);
                for (int half = 0; half < 2; ++half) {
                    const char* nm[4] = {"norm", "down", "up", "inject"};
                    for (int k = 0; k < 4; ++k) {
                        const WeightRef* w = lv.get((std::string(pfx[half]) + nm[k] + ".weight").c_str());
                        if (w == nullptr) continue;
                        // canonical shapes (hc_fused.hpp:41-44): norm [hc*n_embd] f32,
                        // down bf16 [hc_lr][hc*n_embd], up bf16 [hc*n_embd][hc_lr],
                        // inject bf16 [hc][hc*n_embd] -- rows=ne1, cols=ne0 from the loader.
                        const int dtype = (k == 0) ? 0 : 1;   // norm f32, the rest bf16 (record_layer.cpp:154-155)
                        const int64_t rows = w->ne1, cols = w->ne0;
                        const int64_t payload = (int64_t) w->bytes;
                        const int32_t nl = (int32_t) std::strlen(nm[k]);
                        std::fwrite(&nl, 4, 1, f); std::fwrite(nm[k], 1, nl, f);
                        std::fwrite(&dtype, 4, 1, f);
                        const int64_t half64 = half;   // int loop var: an 8-byte fwrite of `&half` would read 4 garbage bytes
                        std::fwrite(&l, 8, 1, f); std::fwrite(&half64, 8, 1, f);
                        std::fwrite(&rows, 8, 1, f); std::fwrite(&cols, 8, 1, f);
                        std::fwrite(&payload, 8, 1, f);
                        std::vector<uint8_t> host((size_t) w->bytes);
                        if (basalt::core::device_copy(host.data(), w->data, (size_t) w->bytes, cudaMemcpyDeviceToHost) == cudaSuccess)
                            std::fwrite(host.data(), 1, (size_t) w->bytes, f);
                    }
                }
            }
            std::fclose(f);
        }
    }
    if (!ar_plan_intact(err)) return false;
    if (fl_.do_ple && ple_dev_ != nullptr) {   // --exp ple_dev=2: the device's rows against the host's
        const size_t nf = (size_t) T * (size_t) g.n_embd;
        std::vector<float> dv(nf);
        basalt::core::device_copy(dv.data(), ple_, nf * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0, first = nf;
        for (size_t i = 0; i < nf; ++i)
            if (std::memcmp(&dv[i], &h_ple_[i], 4) != 0) { ++bad; if (first == nf) first = i; }
        if (bad > 0)
            basalt::log::warn("basalt ple", "check: T %d pos %lld prev %d %d tok0 %d: %zu of %zu differ, first %zu (%g vs %g)", T,
                              (long long) pos0, h_pprev_[0], h_pprev_[1], h_tok_[0], bad, nf, first, dv[first], h_ple_[first]);
    }
    constexpr int64_t wstat_every = 200;   // windows per report
    if (dm_ != nullptr && dm_->wstat != nullptr && (dm_->wstat_t += T, ++dm_->wstat_windows == wstat_every)) {
        // --wait-stats: the last wstat_every windows' counters
        std::vector<unsigned long long> w((size_t) kDmStatWords);
        basalt::core::device_copy(w.data(), dm_->wstat, w.size() * 8, cudaMemcpyDeviceToHost);
        cudaMemset(dm_->wstat, 0, w.size() * 8);
        const double nw = (double) dm_->wstat_windows;
        basalt::log::raw("basalt verify: dm_wait over %lld windows (avg T %.2f):\n%s", (long long) dm_->wstat_windows,
                     dm_->wstat_t / nw, basalt::kernels::dec_moe_stats_text(w.data(), nw).c_str());
        dm_->wstat_windows = 0;
        dm_->wstat_t = 0;
    }
    // the window does not retire the commit: whoever reads the session from the host or another stream calls wait_commit(),
    // and a finished event is noticed here at no cost
    if (commit_pending_ && cudaEventQuery(commit_done_) == cudaSuccess) commit_pending_ = false;
    if (commit_pending_) (void) cudaGetLastError();   // absorb the query's NotReady: the old ev_chk brackets cleared the slot every capture phase (DRIFT-AUDIT-2026-12-12)
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    gm.mark(0);
    if (prof_on_) collect_profile();   // the window's GPU stage stamps
    gm.mark(1);
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the position it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        return true;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr || biased) && !early_sample) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err))
            return false;
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    gm.mark(2);
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    // DIAGNOSTIC (TEMPORARY, RB3 round-2 12-16, Sol-6.2 session 3): the sampler-input row as recorded, rows 64-70
    // (first numerical difference vs first VISIBLE difference). Post-pick host readback; interloper must survive.
    if (pos0 >= 64 && pos0 <= 70 && T == 1 && le_ >= g.n_layers) {
        std::vector<float> row((size_t) n_vocab_);
        if (cudaMemcpy(row.data(), head_logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            int t1 = 0, t2 = -1;
            float s1 = row[0], s2 = -INFINITY;
            for (int v = 1; v < (int) n_vocab_; ++v)
                if (row[v] > s1) { s2 = s1; t2 = t1; s1 = row[v]; t1 = v; }
                else if (row[v] > s2) { s2 = row[v]; t2 = v; }
            uint64_t mix = 1469598103934665603ULL;   // FNV-1a over the row bits
            const uint8_t* raw = (const uint8_t*) row.data();
            for (size_t i = 0; i < (size_t) n_vocab_ * 4; ++i) { mix ^= raw[i]; mix *= 1099511628211ULL; }
            uint32_t b1 = 0, b2 = 0, b25 = 0, b579 = 0;
            std::memcpy(&b1, &row[t1], 4);
            if (t2 >= 0) std::memcpy(&b2, &row[t2], 4);
            std::memcpy(&b25, &row[25], 4); std::memcpy(&b579, &row[579], 4);
            basalt::log::info("basalt verify", "rb3diag: ROW pos=%lld picked=%d hash=%016llx top1=%d:%08x top2=%d:%08x s25=%08x s579=%08x screened=%d biased=%d hist=%d",
                              (long long) pos0, (int) out[0], (unsigned long long) mix, t1, b1, t2, b2, b25, b579,
                              head_screened_ ? 1 : 0, sampling_.logit_bias != nullptr ? 1 : 0, hist_len_);
        }
    }
    gm.mark(3);
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot() {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.staging_cap = kStagingHost;
}

// Flag B only rises.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    // Upstream v0.7.1 shape (DEVIATIONS row 46, reverted 2026-12-12). The step-9 rewrite added a
    // volatile initial load, relaxed CAS tags and a trailing store_fence on top of the 'stale cached
    // line' diagnosis -- which the hunt itself later recorded as WRONG: raise_flag is not in the
    // solo lane's live path (the combine polls m_flag_ = h_flag_, raised by *flag = want in
    // serve_poll). The Qwen4Max argument for the loop over a plain load-compare-store still holds
    // and is upstream's: lock cmpxchg is a full barrier on x86 whatever the memory-order tags say,
    // so the CAS fails against release_gpu_waits' concurrent UINT32_MAX store and can never lower
    // the word. Same reasoning as publish_plan's volatile store, minus the dead-lane annotations.
    std::atomic_ref<uint32_t> f(*flag);
    uint32_t cur = f.load();
    while (cur < value && !f.compare_exchange_strong(cur, value)) {}
}

// The PCIe groups are planned: raise flag B for the layer (the graph waits for it before staging them).
void Verifier::raise_flag_b(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    raise_flag(v->h_flagB_, v->cur_layer_ + 1);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    basalt::platform::store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

}  // namespace basalt::core
