#include "common.hpp"
#include "basalt/kernels/wait_abort.hpp"   // the step-9 v121: ev_chk
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).
void Verifier::refresh_ar() {
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 off ? "have experts out of VRAM: the doorbell graph runs the windows"
                     : "are 100% VRAM resident again: the zero-doorbell graph");
}

// --exp ple_dev, decided before the first graph that reads PLE rows: they gather on the device or copy the host's
void Verifier::pick_ple_dev() {
    if (ple_dev_tried_ || ss_ == nullptr || !ss_->ple.ready() || !ple_stage()) return;
    ple_dev_tried_ = true;
    if (basalt::core::exp_flag("ple_dev", 0) == 0) return;
    std::string why;
    ple_dev_ = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
    if (ple_dev_ == nullptr) basalt::log::warn("basalt ple", "device gather off: %s", why.c_str());
}

bool Verifier::capture(int T, std::string& err) {
    pick_ple_dev();
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    bool& stale_t = ar_off_ ? stale_nr_[T] : stale_[T];
    if (exec_t != nullptr && !stale_t) return true;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        if (exec_t != nullptr) cudaGraphExecDestroy(exec_t);
        exec_t = nullptr;
        stale_t = false;
        return capture(T, err);
    };
    basalt::kernels::ev_chk("capture.begin");   // the step-9 v121: the sticky-error origin bracket
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = basalt::kernels::pdl_count();
    cudaGraph_t graph = nullptr;
    basalt::kernels::ev_chk("capture.end-pre");   // the step-9 v121
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    basalt::kernels::ev_chk("capture.end-post");  // the step-9 v121
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        if (pdl_try) {
            // the step-9 v44: TOLERATE the pre-existing T=1 PDL failure when record_window
            // reports no reason -- the 07:24/09:15 logs show 'capturing stream has unjoined
            // work' as a WARNING on the green exe, then 'captured the 1-token window'
            // (the legacy !ok recursion re-captured plain and SUCCEEDED: rerr empty means
            // the capture loop broke on a benign condition, not a failed kernel launch).
            // Every v1-v43 variant made this warning fatal via some retry restructure; the
            // cut returns to the 09:15 state machine, which tolerates it.
            const bool ok2 = retry_plain(rerr);
            if (rerr.empty() && ok2) return true;
            return ok2;
        }
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ce));
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // the step-9 v60: the §6 graph dump RE-ADDED (the v42 checkout cde4be10 dropped it; the
    // 07:52 run proved it capture-safe when env-gated) -- the v15-era .dot files are stale
    // for the v56 (mapped cseen) + v58 (sh_hi_ chain) + v59 (Ex witnesses) tree
    static const char* const s_dump_dir = getenv("BASALT_GRAPH_DUMP_DIR");   // local static
    if (s_dump_dir != nullptr) {
        char dpath[512];
        snprintf(dpath, sizeof dpath, "%s/verify-T%d.dot", s_dump_dir, T);
        cudaGraphDebugDotPrint(graph, dpath, cudaGraphDebugDotFlagsVerbose);
        cudaGetLastError();   // a print failure must never fail the capture
    }
    const bool updated = exec_t != nullptr && stale_t;
    basalt::kernels::ev_chk("instantiate-pre");   // the step-9 v121
    const cudaError_t ie = place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority) ? cudaSuccess : cudaGetLastError();
    basalt::kernels::ev_chk("instantiate-post");  // the step-9 v121
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ie));
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (updated) return true;   // (a graph pointed at another session: no new capture to report)
    if (pdl_try)
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
    else
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                     cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

// the step-9 v95: bumped per successful cudaGraphInstantiate; the recorder passes it as
// the combine's gstamp tail arg (the landed :154 tail-arg class) so the kernel's
// strip[61] witness names WHICH captured generation is replaying -- the v60 dump proved
// the combine(33) node EXISTS in the captured graph (graph_428_node_28) yet strip[41]=33
// never lands: a stale T=32-class exec updated/replayed for the T=33 window names it
unsigned g_basalt_graph_stamp = 0;

bool Verifier::place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(ex, graph, &info) == cudaSuccess) return true;
        (void) cudaGetLastError();   // not the same work (the driver says why in info): a new instance
        cudaGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    const cudaError_t v95e = cudaGraphInstantiateWithFlags(&ex, graph, flags);
    if (v95e == cudaSuccess) ++g_basalt_graph_stamp;
    return v95e == cudaSuccess;
}

}  // namespace basalt::core
