#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace basalt::core {
using namespace verify_detail;

namespace verify_detail {
std::atomic<Verifier*> g_live[kLiveMax];
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    int live = 0;
    for (auto& slot : g_live) live += slot.load() != nullptr ? 1 : 0;
    if (live > 1) {   // a layer split's stages (and a pipelined pair's chains): each one's window
        for (auto& slot : g_live)
            if (const Verifier* v = slot.load()) v->diag(f);
        return;
    }
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// every live verifier (a layer split has one per stage), for the release before the engine ends
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "basalt: released the verify window's GPU waits: the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished"
                   : "; its GPU waits were released but the GPU did not finish within 5 s";
}
}

// the step-9 v107: the callback-context read of the cseen word -- six SM-path read
// classes (v79 volatile, v55 __ldcv, v100 __ldcg, v101 ld.acquire.sys, v104 .nc, v106
// __ldg) all sample the stale line even though the host's own dm_note read lands
// ('pin 4294967295'): cudaStreamAddCallback runs in the driver's completion context,
// a SEVENTH translation of the mapped page no SM's L1 ever taints
struct V107Cb { const volatile unsigned int* h_cseen; volatile uint32_t* h_strip; };   // v107e: both members volatile per the DecMoe fields
static void CUDART_CB v107_cb(cudaStream_t, cudaError_t, void* ud) {
    V107Cb* c = static_cast<V107Cb*>(ud);
    if (c->h_strip != nullptr)
        c->h_strip[63] = 0x03F00000u | (c->h_cseen != nullptr ? *c->h_cseen : 0u);
    delete c;
}

bool Verifier::release_gpu_waits(int timeout_ms) {
    // the step-9 v89: the v74 witnesses RE-ADDED (the v74/v88 edits were silently lost in
    // the v75-v88 churn -- every '53/54/55=0 => the release never ran' inference was an
    // artifact of a store that never existed): 53=entry (above every early gate),
    // 54=after wait_abort_release, 55=first StreamQuery verdict (0=ready, 1=not-ready)
    if (dm_ != nullptr && dm_->h_strip != nullptr)   // v90: the real member name (v89's
        *(volatile uint32_t*) (dm_->h_strip + 53) = 0x03500000u | 1u;   // 'h_strip_' never existed)
    released_.store(true);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here reaches
    // them with no API call; UINT32_MAX is past every ring.  (The skip words are device memory, but wait_flag_ge_or
    // also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_})
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    if (h_flag_ != nullptr) {
        *(volatile uint32_t*) (h_flag_ + 8) = UINT32_MAX;
        *(volatile uint32_t*) (h_flag_ + 12) = UINT32_MAX;   // the hand-off a later stage's graph waits for
    }
    basalt::kernels::wait_abort_release();   // the bounded device waits (mid chain, commit finisher) fall through
    if (dm_ != nullptr && dm_->h_strip != nullptr)
        *(volatile uint32_t*) (dm_->h_strip + 54) = 0x03600000u | 1u;   // v90: the release arms ran
    // the step-9 v107: the callback-context read of h_cseen (the seventh translation
    // class; strip[63] = 0x03F00000 | the word) -- the driver's completion callback
    // reads the mapped page outside any SM's L1 domain
    if (dm_ != nullptr && dm_->h_strip != nullptr)
        if (cs_ != nullptr && cudaStreamAddCallback(cs_, v107_cb, new V107Cb{dm_->h_cseen, dm_->h_strip}, 0) != cudaSuccess)
            (void) cudaGetLastError();   // the stream may already be poisoned; the witness stays 0
    if (dm_ != nullptr) {   // the peer window stops at its next ring; CUDA0's waits on it pass
        *(volatile uint32_t*) (dm_->h_w + 0) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 16) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 48) = UINT32_MAX;   // the mixer's doorbell and done word
        *(volatile uint32_t*) (dm_->h_w + 52) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 60) = UINT32_MAX;   // the release word the combine polls with further peers
        if (dm_->h_cseen != nullptr)                           // the step-9 6.4: the lazy commit's tier_wait
            *(volatile uint32_t*) dm_->h_cseen = UINT32_MAX;   // gate -- now reachable from the host
        if (dm_->h_pub != nullptr)                             // the step-9: every ring's doorbell word
            for (int64_t i = 0; i < dm_->rings; ++i)           // (mode-1's a.pub poll, kWaitRingPub arms)
                *(volatile uint32_t*) (dm_->h_pub + i * 4) = UINT32_MAX;   // fall through at once
        for (DecMoe::XPeer& x : dm_->xp) {
            *(volatile uint32_t*) (x.h_w + 0) = UINT32_MAX;
            *(volatile uint32_t*) (x.h_w + 16) = UINT32_MAX;
        }
        dm_->tag_dirty = true;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_}) {
        if (s == nullptr) continue;
        if (dm_ != nullptr && dm_->h_strip != nullptr)   // v90: the FIRST query's verdict
            *(volatile uint32_t*) (dm_->h_strip + 55) =
                0x03700000u | (cudaStreamQuery(s) == cudaErrorNotReady ? 1u : 0u);
        if (timeout_ms == 0) return false;   // the step-9 v87: the words-only arm (53/54/55 name the path; the 5 s drain stays the watchdog's job)
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                gpu_left_running().store(true);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return true;
}

std::string Verifier::dm_note() const {
    const DecMoe* d = dm_;
    if (d == nullptr) return "";
    auto rd = [](const uint32_t* p) { return *(const volatile uint32_t*) p; };
    const uint32_t seq = rd(h_seq_);
    // the step-9 audit (the consult's S3): "ring N published" is the doorbell COUNT -- the entries below are
    // ring N-1's, i.e. the LAST published layer's, never the stuck layer's. Label it explicitly, add the next
    // ring's header (did its publisher start?), the per-ring tier histogram (the H6 all-CPU question) and the
    // sticky abort word, all from mapped host memory (no device read: a synchronous copy behind a wedged
    // kernel would hang the dump itself).
    std::string s = "; device plan: " + std::to_string(seq) + " rings published";
    if (seq >= 1 && (int64_t) seq <= d->rings) {
        const basalt::kernels::DmRing& r = d->h_ring[seq - 1];
        s += ", last (layer " + std::to_string(r.layer) + ": entries VRAM " + std::to_string(r.n_vram) +
             ", peer " + std::to_string(r.n_peer) + ", CPU " + std::to_string(r.n_cpu) + ")";
        if ((int64_t) seq < d->rings) {   // the stuck ring's header: n_tok 0 means its publisher never ran
            const basalt::kernels::DmRing& n = d->h_ring[seq];
            s += ", next (layer " + std::to_string(n.layer) + ": n_tok " + std::to_string(n.n_tok) + ")";
        }
        uint64_t vram = 0, cpu = 0;
        for (uint32_t i = 0; i < seq && (int64_t) i < d->rings; ++i) {
            vram += d->h_ring[i].n_vram;
            cpu += d->h_ring[i].n_cpu;
        }
        s += ", histogram: VRAM " + std::to_string(vram) + ", CPU " + std::to_string(cpu);
    }
    s += ", host flag " + std::to_string(rd(h_flag_));
    if (d->h_w != nullptr)
        s += ", mix " + std::to_string(rd(d->h_w + 48)) + "/" + std::to_string(rd(d->h_w + 52));
        s += " strip";
        // the step-9 progress strip (Qwen4Max 6.5: explicit null guard; E2/E3: all 10 words -- site 7
        // total, sites 8/9 the WAITC entry/poll-passed discriminators, 16..19 the pinned plan read).
        for (int i = 0; i < 64 && d->h_strip != nullptr; ++i)   // the step-9: 16-23 = the :148 E4 scratch slot, 24+ = the relocated witnesses
            s += " " + std::to_string(rd((const uint32_t*) d->h_strip + i));
    const unsigned long long ac = basalt::kernels::wait_abort_code();
    if (ac != 0ull) s += ", abort " + basalt::kernels::wait_abort_text(ac);
    // the step-9 GLM round-5 L1: the event matrix -- cudaEventQuery every edge event at abort
    // time. r = ready, p = pending (recorded this window, work unfinished), - = not recorded.
    // The word-41 method proved the stall is upstream of the combine; events are where an
    // upstream cs_ stall parks. ev_join_ prints one letter per window layer (l - lb_).
    {
        auto q = [](cudaEvent_t e) -> char {
            if (e == nullptr) return '-';
            // the step-9 v123: the registry convicts q() itself -- the v119 EV-FAIL
            // flood (104x 'dm_note.q rc=1', handles ~224 B apart = the ev_join_/
            // ev_pre_/ev_post_ vectors) shows cudaEventQuery on a handle the
            // INSTANTIATED graph references returns InvalidValue while the in-graph
            // cudaStreamWaitEvent succeeds (v110 clears 48 rings): GLM 5.3 followup1
            // §1.4b's baked-into-the-graph class, observed on the DIAGNOSTIC. The
            // '-'/ambiguous letter was already the pre-v119 behavior; the registry's
            // per-call EV-FAIL log is the new noise, so this one site keeps the raw
            // query (the null guard above still catches never-created edges).
            const cudaError_t r = cudaEventQuery(e);
            if (r == cudaSuccess) { cudaGetLastError(); return 'r'; }
            if (r == cudaErrorNotReady) { cudaGetLastError(); return 'p'; }
            // the step-9 v123: the registry's own conviction -- the v119 EV-FAIL flood
            // (104x 'dm_note.q rc=1', handles spaced ~224 B = the ev_join_/ev_pre_/
            // ev_post_ vectors) proved q() queries handles the INSTANTIATED graph holds
            // a reference to: the in-graph cudaStreamWaitEvent succeeds (v110 clears 48
            // rings) but cudaEventQuery on a graph-referenced event is InvalidValue --
            // GLM 5.3 followup1 §1.4b's baked-into-the-graph class, observed on the
            // DIAGNOSTIC, not the hot path. A recorded edge that cannot be queried
            // reports '-' (the same letter as never-recorded -- an accepted ambiguity,
            // the L1 matrix's 'r'/'p' positives stay meaningful); this also kills the
            // 208-hit memcheck storm that was masking the child's real artifacts.
            cudaGetLastError();
            return '-';
        };
        s += ", events:";
        s += " fork="; s += q(ev_fork_);
        s += " rg="; s += q(ev_rg_);
        s += " sh2="; s += q(ev_sh2_);
        s += " ring="; s += q(ev_ring_);
        s += " ringJ="; s += q(ev_ring_join_);
        s += " pleF="; s += q(ev_ple_fork_);
        s += " pleJ="; s += q(ev_ple_join_);
        s += " lzF="; s += q(lz_fork_);
        s += " lzJ="; s += q(lz_join_);
        s += " join=";
        for (size_t i = 0; i < ev_join_.size(); ++i) s += q(ev_join_[i]);
        // the step-9 v113 (GLM 5.3 round-6 E1): the boundary-progress grid -- one letter
        // per pre(l)/post(l) return event ('r' completed, 'p' recorded-not-ready, '-'
        // never recorded); the last 'r' before the first non-'r' names the stuck region
        // to one function (the combine(33)-never-enters follow-up: which cs_ node
        // between combine(32) and combine(33) never completed)
        s += " pre=";
        for (size_t i = 0; i < ev_pre_.size(); ++i) s += q(ev_pre_[i]);
        s += " post=";
        for (size_t i = 0; i < ev_post_.size(); ++i) s += q(ev_post_[i]);
    }
    // the step-9 §3.2 revival: the E1 device-plan dump over a FRESH non-blocking stream -- the legacy/default
    // stream is ordered behind the wedged work (the round-1 hazard), but a private stream is not, and a
    // 64-byte D2H rides the copy engine, not the SMs the spinners occupy. 35 rings published proves the
    // device plan exists; its counts[32/33] name the tier split the wedged window was waiting on.
    {
        cudaStream_t ds = nullptr;
        if (cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking) == cudaSuccess) {
            // the step-9 E4 (Qwen4Max §3/6.5): DmPlan is ONE struct for the CURRENT layer (no per-ring
            // array -- the old 4*32/4*33 offsets read stale start[]/dst[] rows), and the destination is
            // PINNED scratch (h_strip words 16..23: a stack array would make the async D2H stage
            // through the driver and re-introduce the blocking hazard).  counts[4] + cseen + the lazy
            // claim counter in one 32 B copy.
            volatile uint32_t* slot = d->h_strip + 16;
            bool ok = d->plan != nullptr;
            ok = ok && cudaMemcpyAsync((void*) slot, d->plan, 16, cudaMemcpyDeviceToHost, ds) == cudaSuccess;
            // the step-9 v105: slot[4] = cseen via the SAME async D2H copy-engine leg --
            // v99b moved cseen onto the Portable page, and v100-v104 proved all FIVE SM
            // read classes (volatile, __ldcv, __ldcg, ld.acquire.sys, ld.global.nc) keep
            // sampling the stale line even though the host release lands on the address
            // ('pin 4294967295'); the copy engine reads sysmem through a separate path the
            // SM's L1 never taints (the :189 D2H already proves this channel lands: the
            // plan 0/0/0/80 line comes from it)
            if (ok && d->h_cseen != nullptr)
                ok = ok && cudaMemcpyAsync((void*) &slot[4], (const void*) (uintptr_t) d->h_cseen, 4, cudaMemcpyDeviceToHost, ds) == cudaSuccess;   // v107f: the volatile-qualified pointer cast
            ok = ok && cudaStreamSynchronize(ds) == cudaSuccess;
            cudaStreamDestroy(ds);
            if (ok)
                s += ", plan " + std::to_string(slot[0]) + "/" + std::to_string(slot[1]) +
                     "/" + std::to_string(slot[2]) + "/" + std::to_string(slot[3]) +
                     " cseen " + std::to_string(slot[4]) +
                     " pin " + std::to_string(d->landed_pin != nullptr ? rd((const uint32_t*) d->landed_pin) : 0u) +   // the step-9 v98: the Portable page
                     " vram " + std::to_string(d->vram);
            // the step-9 v110b (GLM E5c / Qwen4Max §2): the LAST PUBLISHED ring header's
            // n_tok -- the mapping-free discriminator for the T=1-vs-T=8 dispute
            // (verify_window_rows(0, spec=8) = 8 algebra says 8; the strip's CPU 80 says
            // 8; this names the window's own published n_tok at abort)
            if (d->h_ring != nullptr && d->rings > 0)
                s += " nt " + std::to_string(rd((const uint32_t*) &d->h_ring[d->rings - 1].n_tok));
            else
                s += ", plan-dump-failed";
        }
    }
    if (d->pdev >= 0) {
        const uint32_t w = rd(d->h_w + 0), done = rd(d->h_w + 16);
        std::string st = "not launched";
        if (d->peer_live) {
            const OnDevice on(d->pdev);
            const cudaError_t q = cudaStreamQuery(d->ps);
            st = q == cudaErrorNotReady ? "running" : q == cudaSuccess ? "finished" : cudaGetErrorString(q);
        }
        s += "; peer card: rung for ring " + std::to_string(w & 0xffffu) + ((w >> 28) & 1u ? " (with entries)" : "") +
             ", finished ring " + std::to_string(done) + ", its kernel " + st;
        const std::string ab = basalt::kernels::dec_moe_peer_diag(d->h_w + 32);
        if (!ab.empty()) s += "; the peer window " + ab;
    }
    for (size_t q = 0; q < d->xp.size(); ++q) {
        const DecMoe::XPeer& x = d->xp[q];
        const uint32_t w = rd(x.h_w + 0), done = rd(x.h_w + 16);
        s += "; peer " + std::to_string(q + 2) + ": rung for ring " + std::to_string(w & 0xffffu) +
             ((w >> 28) & 1u ? " (with entries)" : "") + ", finished ring " + std::to_string(done);
        const std::string ab = basalt::kernels::dec_moe_peer_diag(x.h_w + 32);
        if (!ab.empty()) s += ", its window " + ab;
    }
    return s;
}

// After release_gpu_waits: whether the peer window ended once its doorbell was raised (it waited for CUDA0) or
// still runs (it is stuck inside a ring).
std::string Verifier::peer_released() {
    DecMoe* d = dm_;
    if (d == nullptr || d->pdev < 0 || !d->peer_live) return "";
    const OnDevice on(d->pdev);
    const Clock::time_point t0 = Clock::now();
    cudaError_t q;
    while ((q = cudaStreamQuery(d->ps)) == cudaErrorNotReady && ms_since(t0) < 2000)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (q == cudaErrorNotReady) return "; the peer kernel still runs after the release";
    d->peer_live = false;
    for (DecMoe::XPeer& x : d->xp) {
        if (!x.live) continue;
        const OnDevice onx(x.dev);
        const Clock::time_point tx = Clock::now();
        cudaError_t qx;
        while ((qx = cudaStreamQuery(x.ps)) == cudaErrorNotReady && ms_since(tx) < 2000)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (qx == cudaErrorNotReady) return "; a further peer's kernel still runs after the release";
        x.live = false;
    }
    return q == cudaSuccess ? "; the peer kernel finished once released" : std::string("; the peer kernel: ") + cudaGetErrorString(q);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // outside a verify stage these are the last window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s (layers %lld-%lld, device %d): %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u, hand-off %u\n", current ? "" : " (last window, not the current stage)",
                 (long long) lb_, (long long) (le_ - 1), device_, last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_),
                 rd(h_flagA_), rd(h_flagB_), rd(h_flag_ + 12));
    if (dm_ != nullptr) std::fprintf(f, "  %s\n", dm_note().c_str() + 2);
}

}  // namespace basalt::core
