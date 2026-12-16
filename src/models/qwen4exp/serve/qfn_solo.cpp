// src/models/qwen4exp/serve/qfn_solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.
#include "basalt/kernels/logprobs.hpp"
#include <cstdio>   // DIAGNOSTIC: std::fopen/fwrite for the per-token serve dump
#include <vector>   // DIAGNOSTIC: the host-staging buffer for device_copy
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

bool QfnEngine::solo_enter(int b, int64_t pos) {
    (void) pos;
    if (solo_off_ || bslot_ss.empty() || !stages.empty() || ((slots_running_ > 1 || read_others_) && !turns)) return false;
    std::string e;
    if (solo_bound_ != nullptr && solo_b_ == b) return true;
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch)
    if (solo_bound_ != nullptr) solo_leave(e);
    make_view(rviews[(size_t) b], b);
    basalt::core::SessionState* view = &rviews[(size_t) b];
    // each slot that runs alone keeps its own set of solo graphs, up to kSoloSets of them (a slot past that takes the least
    // recently used slot's set, pointed at it); a set takes device memory: with the elastic KV it comes out of the expert
    // cache, as a batch window's does
    if (!ver.has_solo_set(view)) {
        constexpr int kSoloSets = 4;
        constexpr uint64_t kSoloGraphBytes = 48ull << 20;
        const int sets = ver.solo_set_count();
        bool fresh = sets < kSoloSets;
        // DIAGNOSTIC (TEMPORARY, RB3 round-2 12-16, Sol-6.2 session 3): expert residency BEFORE warming
        auto res_fnv = [&](const char* tag) {
            uint64_t mix = 1469598103934665603ULL;
            for (size_t i = 0; i < host_res.size(); ++i) { mix ^= (uint64_t)(uint32_t) host_res[i]; mix *= 1099511628211ULL; }
            basalt::log::info("basalt serve", "rb3diag: RES %s slot=%d sets=%d fresh=%d xcache_slots=%lld res=%016llx",
                              tag, (int) b, sets, fresh ? 1 : 0, (long long) xcache.slots(), (unsigned long long) mix);
        };
        res_fnv("pre");
        if (fresh) {
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            fresh = (kv_floor > 0 || (int64_t) fb >= ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kSoloGraphBytes + (208ll << 20)) &&
                    graph_room(kSoloGraphBytes, e);
        }
        if ((!fresh && sets == 0) || !ver.warm_session(view, e, fresh)) {
            if (!e.empty()) basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
        res_fnv("post");   // DIAGNOSTIC (TEMPORARY, RB3): residency AFTER warming (graph_room may shrink xcache)
    }
    if (!ver.bind_session(view, e) || (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    solo_bound_ = view;
    solo_b_ = b;
    return true;
}

// The first slot's solo windows' graphs captured at the start, the first conversation's room for them made
// then, so no prompt's first window waits on them: the same graphs the first window would capture.
void QfnEngine::warm_solo_graphs() {
    if (!solo_enter(0, 0)) return;
    std::string e;
    solo_leave(e);
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
void QfnEngine::solo_leave(std::string& e) {
    if (solo_bound_ == nullptr) {   // without slot sessions the windows ran on the main session: their commit lands now
        if (solo()) (void) ver.wait_commit(e);
        return;
    }
    (void) ver.wait_commit(e);
    if (solo_bound_ != &ss) {
        basalt::core::SessionState& t = slot_state(solo_b_);
        t.ple_prev[0] = solo_bound_->ple_prev[0];
        t.ple_prev[1] = solo_bound_->ple_prev[1];
        t.ple_token = solo_bound_->ple_token;
    }
    (void) ver.bind_session(&ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    solo_bound_ = nullptr;
    solo_b_ = -1;
}

Result QfnEngine::solo_window(int b, const basalt::model::DecodeRequest& r) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;
    std::string e;
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    if (!df_rings(b, e)) return {kv_short ? Status::Refused : Status::Error, e};
    if (r.pos == 0 && (!commit_settle(e) || !ver.wait_commit(e) || !zero_slot(b, e))) return {Status::Error, e};
    if (r.pos == 0 && solo_bound_ != nullptr && solo_bound_ != &ss) make_view(*solo_bound_, b);   // (zeroed: the view's PLE window too)
    if (bslot_ss.empty()) {   // a start without slots has no round to run these
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!round_begin(1, e)) return {Status::Error, e};
    } else if (solo_bound_ != &ss && solo_bound_ != &rviews[(size_t) b]) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    basalt::kernels::SamplerParams sp;
    sp.greedy = true;
    if (r.sampling != nullptr) sp = *r.sampling;
    ver.set_sampling(sp);
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        (!ver.reserve_wide_sampler(e) || (pipe_on && !ver_b.reserve_wide_sampler(e))))
        return {Status::Error, e};
    // the penalty histories: one row of hist_n per window row, -1 in front
    const int hn = r.history != nullptr ? r.history_len : 0;
    if (hn > 0) {
        const int rows = r.n_tokens;
        for (int j = 0; j < rows; ++j) {
            int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
            std::copy(r.history + (size_t) j * hn, r.history + (size_t) (j + 1) * hn, row);
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "the penalty histories could not be staged"};
    }
    ver.set_history(hn > 0 ? d_hist : nullptr, hn);
    if (turns && bias_any_ && bias_bound_ != b) {   // the slots share the verifier: its bias is the window's slot's
        static const std::vector<float> none;
        const std::vector<float>& v = (size_t) b < slot_bias_.size() ? slot_bias_[(size_t) b] : none;
        if (!ver.set_logit_bias(v, e)) return {Status::Error, e};
        bias_bound_ = b;
    }
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        ver.set_solo_rope_offset(ro);
        if (pipe_on) ver_b.set_solo_rope_offset(ro);
        if (mtp_on) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    // the block drafter's commit of the window's rows starts from the graph's taps event, beside the window's head
    solo_early_ = false;
    solo_early_err_.clear();
    if (df_on && ver.df_taps_event() != nullptr) {
        const int sess = solo_b_ >= 0 ? solo_b_ : 0, n = r.n_tokens;
        const int64_t pos = r.pos;
        ver.set_taps_hook([this, sess, n, pos] {
            solo_early_ = dflash2.commit_after(ver.df_taps_event(), sess, n, pos, ver.stream(), solo_early_err_);
            if (!solo_early_ && solo_early_err_.empty()) solo_early_err_ = "dflash2: the early commit failed";
        });
    }
    const bool ran = ver.run(r.n_tokens, r.tokens, r.pos, win_pool_fn, win_pool_user, solo_out, e);
    ver.set_taps_hook(nullptr);
    if (!ran || drive.d.failed) {
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return {Status::Error, e};
    }
    if (!solo_early_err_.empty()) return {Status::Error, solo_early_err_};
    solo_T_ = r.n_tokens;
    solo_pos_ = r.pos;
    solo_own_ = r.drawn_drafts;
    if (r.row_tokens != nullptr) std::copy(solo_out, solo_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = solo_out[r.n_tokens - 1];
    if (r.logits != nullptr && !ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result QfnEngine::solo_kept(int keep) {
    std::string e;
    solo_kept_ = keep;
    // DIAGNOSTIC (TEMPORARY, NOT for commit): per-token final-residual dumps on the SERVE
    // path. --dump-residual is otherwise written ONLY by one-shot generate
    // (load/decode.cpp:365 -> measure/dump_set.cpp:46-69: the LAST position, no header,
    // no token index). Under --serve it parsed fine and wrote NOTHING (dispatch.cpp:148-229
    // returns serve::run(), never reaching the generate branch).
    // final_R(t) does NOT chase next_ (lifecycle.cpp:447 returns R_ + t*HCN) while
    // final_R_all() does (verify.hpp:436), so rows are indexed off final_R_all() using the
    // HCN = g.hc * g.n_embd convention of qfn_session.cpp:245. The {slot, position, hc,
    // n_embd} header makes two builds diffable PER TOKEN -- the 'first diverging stage'
    // primitive the generate-only dump cannot provide.
    if (!o.dump_residual.empty()) {
        const int64_t HCN = (int64_t) g.hc * g.n_embd;
        const float* Rd = ver.final_R_all();
        // R_ is carved from a cudaMalloc ARENA (decode/verify/lifecycle.cpp:300) -- a DEVICE
        // pointer. Dereferencing it from the host (std::fwrite(Rd + ...)) faulted with
        // EXCEPTION_ACCESS_VIOLATION (read from 0xD76A03500) at pp=101/tg=0, exactly the
        // failure the pristine-tree forensics warned about; the engine's own generate path
        // stages via device_copy (measure/dump_set.cpp:48), so do the same.
        // R_ is sized max_t * HC * N (lifecycle.cpp:249), so rows are bounded by solo_T_,
        // NOT keep (the prompt window's keep=101 would read past it).
        const int rows = solo_T_ < keep ? solo_T_ : keep;
        if (Rd != nullptr && rows > 0) {
            std::vector<float> host((size_t) HCN);
            std::vector<float> host_rs((size_t) g.hc);
            std::vector<float> host_inj((size_t) g.hc), host_inj2((size_t) g.hc);
            std::vector<float> host_bo((size_t) g.n_embd);   // SEPARATE from host(): sharing it
                                                              // would let R's copy overwrite bo
            const float* Rs = ver.rs_all();   // same next_ chain as final_R_all()
            const float* Ij = ver.inj_all();
            const float* Ij2 = ver.inj2_all();
            const float* Bo = ver.bo_all();
            const std::string rs_path = o.dump_residual + ".rs";
            const std::string inj_path = o.dump_residual + ".inj";
            const std::string bo_path = o.dump_residual + ".bo";
            if (FILE* f = std::fopen(o.dump_residual.c_str(), "ab")) {
                FILE* rf = std::fopen(rs_path.c_str(), "ab");
                FILE* jf = std::fopen(inj_path.c_str(), "ab");
                FILE* bf = std::fopen(bo_path.c_str(), "ab");
                for (int i = 0; i < rows; ++i) {
                    if (basalt::core::device_copy(host_rs.data(), Rs + (size_t) i * (size_t) g.hc,
                                                  (size_t) g.hc * sizeof(float),
                                                  cudaMemcpyDeviceToHost) != cudaSuccess ||
                        basalt::core::device_copy(host_inj.data(), Ij + (size_t) i * (size_t) g.hc,
                                                  (size_t) g.hc * sizeof(float),
                                                  cudaMemcpyDeviceToHost) != cudaSuccess ||
                        basalt::core::device_copy(host_inj2.data(), Ij2 + (size_t) i * (size_t) g.hc,
                                                  (size_t) g.hc * sizeof(float),
                                                  cudaMemcpyDeviceToHost) != cudaSuccess ||
                        basalt::core::device_copy(host_bo.data(), Bo + (size_t) i * (size_t) g.n_embd,
                                                  (size_t) g.n_embd * sizeof(float),
                                                  cudaMemcpyDeviceToHost) != cudaSuccess ||
                        basalt::core::device_copy(host.data(), Rd + (size_t) i * (size_t) HCN,
                                                  (size_t) HCN * sizeof(float),
                                                  cudaMemcpyDeviceToHost) != cudaSuccess)
                        break;   // a failed row writes neither: size%stride checks catch truncation
                    const int32_t h[4] = {0, (int32_t) (solo_pos_ + i), (int32_t) g.hc, (int32_t) g.n_embd};
                    std::fwrite(h, sizeof h, 1, f);
                    std::fwrite(host.data(), sizeof(float), (size_t) HCN, f);
                    if (rf != nullptr) {   // {slot, position, hc} + hc float32
                        const int32_t rh[3] = {h[0], h[1], h[2]};
                        std::fwrite(rh, sizeof rh, 1, rf);
                        std::fwrite(host_rs.data(), sizeof(float), (size_t) g.hc, rf);
                    }
                    if (jf != nullptr) {   // {slot, position, hc, n_embd} + hc + hc float32
                        std::fwrite(h, sizeof h, 1, jf);
                        std::fwrite(host_inj.data(), sizeof(float), (size_t) g.hc, jf);
                        std::fwrite(host_inj2.data(), sizeof(float), (size_t) g.hc, jf);
                    }
                    if (bf != nullptr) {   // {slot, position, hc, n_embd} + n_embd float32
                        std::fwrite(h, sizeof h, 1, bf);
                        std::fwrite(host_bo.data(), sizeof(float), (size_t) g.n_embd, bf);
                    }
                }
                std::fclose(f);
                if (rf != nullptr) std::fclose(rf);
                if (jf != nullptr) std::fclose(jf);
                if (bf != nullptr) std::fclose(bf);
            }
        }
    }
    if (solo_T_ > 1 && solo_own_) solo_cum_.observe(solo_conf_, solo_T_ - 1, keep - 1);
    if (solo_rule_on_) solo_rule_.observe(solo_own_ ? solo_T_ - 1 : 0, solo_own_ ? keep - 1 : 0);
    if (solo_rule_on_ && solo_rule_.use_top1 && solo_T_ == 1) {   // a window without drafts: the target's confidence
        float lp[basalt::kernels::kLogprobStride];
        if (ver.row_logprobs(0, 1, solo_out, 1, lp, true)) solo_rule_.top1 = expf(lp[3]);
    }
    // the block drafter's context takes every window's kept rows, drafted after or not
    if (df_on && !solo_early_ && !dflash2.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e))
        return {Status::Error, e};
    if (!ver.commit_defer(keep, e)) return {Status::Error, e};
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result QfnEngine::solo_draft(int32_t anchor, int64_t pos, int n) {
    (void) n;
    std::string e;
    solo_n_ = 0;
    if (df_on) return solo_draft_block(anchor, pos);
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = solo_kept_ - 1;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    solo_out[a] = anchor;
    mtp.set_cum_th(solo_cum_.th());
    mtp.set_host_th(solo_cum_.th());
    if (solo_rule_on_) {
        // a round runs from one draft's start to the next's: its chain and the window it drew, priced by that
        // window's rows (timed from window start to window start, a window's drafts would price the one before it)
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - solo_w0_).count();
        if (solo_dpos_ >= 0 && solo_pos_ == solo_dpos_ && solo_T_ > 0 && ms < 50.0)
            solo_rule_.observe_ms(solo_skipped_ ? 0 : solo_T_, ms);
        solo_w0_ = now;
        solo_dpos_ = pos;
        solo_rule_.fill(solo_rule_now_);
        if (solo_skip_on_ && mtp.can_defer() && basalt::core::DraftRuleAdapt::skip_drafts(solo_rule_now_, S_mtp)) {
            // no drafts: the kept rows wait in the main sequence's store for the next round that drafts (NInfer's
            // bypass), and the commit goes out now
            solo_skipped_ = true;
            if (!mtp.defer_rows(mtp.main_store(), ver.final_R_all(), solo_out, a + 1, solo_pos_, e) || !mtp.idle(e))
                return {Status::Error, e};
            std::string fe;
            const bool flushed = ver.commit_flush(fe);
            if (solo_hook_ != nullptr) (*solo_hook_)();
            if (!flushed) return {Status::Error, fe};
            return {};
        }
        solo_skipped_ = false;
        if (solo_skip_on_ && mtp.can_defer()) {   // the skipped rounds' rows, when they lead up to this window
            const int ms_id = mtp.main_store();
            if (mtp.kept_end(ms_id) != solo_pos_) mtp.drop_rows(ms_id);
            else if (!mtp.flush(ms_id, e)) return {Status::Error, e};
        }
        mtp.set_rule(&solo_rule_now_);
    }
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e, solo_conf_, &solo_chain_);
    mtp.set_launch_hook(nullptr);
    mtp.set_rule(nullptr);   // (a batch window's chains keep the threshold)
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    solo_n_ = solo_chain_;
    return {};
}

// the block drafter: the window's kept rows join its context, then one block from the anchor
Result QfnEngine::solo_draft_block(int32_t anchor, int64_t pos) {
    std::string e, ce;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const cudaStream_t s = ver.stream();
    if (!dflash2.draft(sess, anchor, pos, s, e))
        return {Status::Error, e};
    const bool flushed = ver.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    solo_n_ = dflash2.take(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax);
    return {};
}

Result QfnEngine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(solo_n_, max_n);
    std::copy(solo_draft_, solo_draft_ + n, ids);
    std::copy(solo_conf_, solo_conf_ + n, conf);
    return {};
}

Result QfnEngine::slot_bias(int b, const float* bias) {
    if ((size_t) b >= slot_bias_.size()) slot_bias_.resize((size_t) b + 1);
    std::vector<float>& v = slot_bias_[(size_t) b];
    v.clear();
    if (bias != nullptr) {
        v.resize((size_t) n_vocab);
        if (cudaMemcpy(v.data(), bias, v.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            v.clear();
            return {Status::Error, "the logit bias could not be read"};
        }
        bias_any_ = true;
    }
    bias_bound_ = -2;   // the next window sets its slot's
    return {};
}

Result QfnEngine::solo_bias(const float* bias) {
    std::string e;
    std::vector<float> b;
    if (bias != nullptr) {
        b.resize((size_t) n_vocab);
        if (cudaMemcpy(b.data(), bias, b.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
            return {Status::Error, "the logit bias could not be read"};
    }
    if (!ver.set_logit_bias(b, e)) return {Status::Error, e};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
