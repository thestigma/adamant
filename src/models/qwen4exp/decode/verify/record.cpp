#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <string>

namespace basalt::core {
using namespace verify_detail;

// The decode window's overlap structure (all always on): in windows of 2+ tokens the shared expert's side kernels run
// at the greatest stream priority, so their blocks are scheduled ahead of the routed experts' queued blocks; in windows
// of 1-2 tokens a GDN layer's z projection is forked at that priority beside the qkv projection; the MoE route is
// split (CUDA0's plan and q8_1 rows on the main stream, the ring for the peer card and the CPU pool on a stream of its
// own) with the hc read's router items writing the FFN input's q8_1 rows and the gate/up launch building CUDA0's plan
// itself; the combine runs as the wait kernel's programmatic dependent.  A QSA layer's K, V and the indexer key/query
// run on branches of their own beside the query projection; its block scores skip a window whose selections are all
// the identity; the head's hyper-connection read does every column in one launch; layer 1's PLE takes two launches;
// the attention's merge also writes the output projection's q8_1 rows.  The attention's hc read writes the
// projections' q8_1 rows, and a GDN layer's qkv and z projections are one dense_tc_pair launch.

// ================================ THE WINDOW, AS CAPTURED ================================
//
// The stream is ordered pre(0) | post(0) pre(1) | post(1) pre(2) | ...: each layer's mixer and router, then its
// experts and combine, with the next layer's mixer launched behind them.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    // the step-9 v17: a DISCARDED PDL capture (retry_plain) may leave lz_fork_/lz_join_ with
    // a pending recorded-edge state in the driver, and the NEXT window's EndCapture then
    // reports 'capturing stream has unjoined work' even at T=1 (where the lazy branch never
    // runs) -- the v1-v16 constant. Re-arm BOTH events on cs_ OUTSIDE any capture (this runs
    // before BeginCapture at capture.cpp:58): a fresh Record clears the pending state, so
    // every window starts from clean events regardless of what the previous capture threw
    // away. (The 09:15 green run never hit this because nothing read lz_forked_ -- the cut's
    // pre() skips are the first code to depend on a pristine cross-capture event state.)
    if (lz_fork_) cudaEventRecord(lz_fork_, cs_);
    if (lz_join_) cudaEventRecord(lz_join_, cs_);
    WindowRecorder recorder(*this, T, cs, err);
    return recorder.run();
}

bool Verifier::WindowRecorder::run() {
    using namespace basalt::kernels;
    if (!inputs()) return false;
    fuse_head_gr = (v_.le_ == g.n_layers) && (v_.head_ != nullptr && v_.head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    if (!pre(v_.lb_)) return false;
    for (int64_t l = v_.lb_; l < v_.le_; ++l) {
        if (!post(l)) return false;
        if (l + 1 < v_.le_ && !pre(l + 1)) return false;
    }
    // the step-9 graph-dump conviction (Research\...\rebase-run\graph-dumps-2026-12-11):
    // verify-T*.dot proves the ring-33 combine's transitive cs_ predecessors END at
    // gdn_commit_finish_kernel -- the commit graph's LAST node, whose gdn_commit_layers_dyn
    // spins for cseen(33) that only that combine raises:
    // combine(33) <- ... <- commit_finish <- lz_join_ <- commit(33) <- cseen(33) <- combine(33).
    // THE CAPTURE CYCLE (GLM round-5 §6), edge-by-edge. The :104 fork (lz_forked_) sits above
    // the post() ev_join_[l] join, so this pre() back-edge is the cycle's only stream edge:
    // skip it for that shape. (v1-v11: every below-:189 fork cleared the 48-ring stream
    // because it sat behind this same wait; the 09:15 cde4be10 rebuild re-proved the wedge.)
    // the step-9 graph-dump cut: the :104 fork (lz_forked_) sits ABOVE the post()
    // ev_join_[l] join, so this pre() back-edge (combine <- ... <- commit_finish <-
    // lz_join_) is the capture cycle's only stream edge -- skip the WAIT. The 09:19 run
    // proved the guard must NOT swallow lz_open=false: without it the next post()
    // re-Records an unjoined lz_fork_ ('capturing stream has unjoined work').
    if (lz_open) {
        if (!v_.lz_forked_) cudaStreamWaitEvent(cs, v_.lz_join_, 0);
        lz_open = false;
    }
    if (v_.le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = v_.hand_out_;
        copy_from_mapped(hout, v_.R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, v_.bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, v_.inj2_, (int64_t) T * HC, cs);
        if (!v_.batch_rec_ && v_.next_ != nullptr && v_.next_->m_flag_ != nullptr) signal_flag(v_.next_->m_flag_ + 12, 1, cs);
        return true;
    }
    // the layers are done, so are a solo window's taps: the drafter's commit of its rows may start beside the head
    // (df_taps_event; beside the layers it would slow their full-GPU kernels by as much as it saves)
    if (v_.df_taps_event() != nullptr && !v_.batch_rec_ && cs == v_.cs_ && !v_.df_layers_.empty())
        cudaEventRecordWithFlags(v_.df_taps_ev_, cs, cudaEventRecordExternal);
    return head();
}

}  // namespace basalt::core
