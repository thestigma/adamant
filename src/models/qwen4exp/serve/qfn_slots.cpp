// src/models/qwen4exp/serve/qfn_slots.cpp - what a slot's session asks of the engine: its state, cells, running state, prompt
// reads and the facts the shared server reports.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"
#include "qfn_session.hpp"
#include "slot_read.hpp"
#include <cmath>   // DIAGNOSTIC (E1): std::isfinite
#include <cstring>  // DIAGNOSTIC (4d): std::memcpy for the FNV word view
#include <vector>  // DIAGNOSTIC (E1): std::vector<float> host snapshot

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// slot b's state on stage k of a layer split (0: the main card); a start without slots (a KV format whose windows cannot
// batch) has one conversation: each card's own session
basalt::core::SessionState& QfnEngine::stage_state(size_t k, int b) {
    if (bslot_ss.empty()) return k == 0 ? ss : stages[k - 1]->ss;
    return *bslot_ss[k][(size_t) b];
}

basalt::core::SessionState& QfnEngine::slot_state(int b) { return stage_state(0, b); }

// a view of the solo session carrying slot b's state: what the prompt path works on for a prompt read into that slot
void QfnEngine::make_view(basalt::core::SessionState& v, int b, size_t stage) {
    // A start without slots has one conversation, and its state on each card is that card's own session (what
    // `zero_slot` zeroes): a stage's `qsa_ord0` names ordinals of the STAGE's state array, so taking the main card's
    // here hands the stage value-initialised states (no cells, no pools) for every layer it owns.
    const basalt::core::SessionState& t = stage_state(stage, b);
    v = stage == 0 ? ss : stages[stage - 1]->ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    if (stage > 0) return;   // the PLE block runs on the stage that holds layer 1
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// a request that starts at position 0 finds the slot's state as a new sequence's: zeroed, on every stage
bool QfnEngine::zero_slot(int b, std::string& e) {
    // the windows' deferred commit lands before the slot is zeroed: a bound slot's, or the main session's without slot sessions
    if ((solo_b_ == b || solo()) && !ver.wait_commit(e)) return false;
    if (!mrope_host.empty() && !vis_set(b, {}, false, e)) return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (&u == &ss || bslot_ss.empty()) basalt::core::session_zero(u, g, nullptr, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        else basalt::core::slot_state_zero(u, g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        if (cudaStreamSynchronize(k == 0 ? main_stream : stages[k - 1]->stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s state: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        // DIAGNOSTIC (TEMPORARY, NOT for upstream): E4 sentinel -- a diagnostics-only fill so any
        // word that is neither ~12.07f nor a plausible state value carries the writer's footprint.
        // UNITS FIX (round-8 reply-2): z.gdn is BYTES -- the earlier z.gdn*4 overran the plane
        // past its end into the take()-carved QSA/moe regions (the sticky invalid-argument).
        // ROUND-13c: `--exp e4_sentinel=0` disables the fill at RUNTIME (same binary) so
        // state_sos becomes cross-tree comparable -- with the sentinel ON, the rebase's
        // state_sos (~6e4) is literally 12.07^2 x count, masking the true plane values.
        if (!o.dump_tap.empty() && u.gdn_state != nullptr && basalt::core::exp_flag("e4_sentinel", 1) == 1) {
            basalt::core::ConversationStateSizes zs;
            std::string ze;
            if (basalt::core::conversation_state_sizes(g, zs, ze)) {
                const cudaError_t me = cudaMemsetAsync(u.gdn_state, 0x41, zs.gdn,   // BYTES
                                                       (cudaStream_t) (k == 0 ? main_cs : (void*) stages[k - 1]->stream));
                if (me != cudaSuccess)
                    basalt::log::error("tap", "E4 sentinel memset b=%d k=%d: %s", b, (int) k, cudaGetErrorString(me));
            }
        }
    }
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
    }
    return true;
}

// ---- the elastic KV

// The cells slot state `u` needs for `positions`: the positions and the next window.
static int64_t cells_needed(const basalt::core::SessionState& u, int64_t positions) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;   // a slot's window
    return std::min<int64_t>(positions + 2 * MR + 64, u.max_cells);
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t QfnEngine::slot_cells(const basalt::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = basalt::core::session_kv_cells(u);
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

Result QfnEngine::slot_kv_back(int b, int64_t positions) {
    // a slot's first request brings its drafter ring set at admission: short of room it waits or is refused like its KV
    if (std::string re; !df_rings(b, re)) return {kv_short ? Status::Refused : Status::Error, re};
    if (kv_floor <= 0) return {};
    basalt::core::SessionState& u = slot_state(b);
    const int64_t need = cells_needed(u, positions);
    if (need <= basalt::core::session_kv_cells(u)) return {};
    const bool fresh = !u.kv_extra.empty() && basalt::core::session_kv_cells(u) == 0;   // a slot's state backed from nothing
    std::string ke;
    if (kv_fit(u, slot_cells(u, positions), ke, true, need)) {
        if (fresh) basalt::core::slot_state_remap(u);
        return {};
    }
    return {kv_short ? Status::Refused : Status::Error, ke};
}

void QfnEngine::slot_kv_trim(int b, int64_t positions) {
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, false, e);
    if (kv_floor <= 0) return;
    basalt::core::SessionState& u = slot_state(b);
    const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
    if (!kv_release(u, keep, e, false, positions <= 0 && b > 0))
        basalt::log::warn("basalt serve", "elastic KV: %s", e.c_str());
    regrow_due_ = true;
}

// the cache maps its tail again where the cells left room
void QfnEngine::room_take() {
    std::string e;
    if (regrow_due_ && !cache_regrow(e)) basalt::log::warn("basalt serve", "%s", e.c_str());
    regrow_due_ = false;
}

uint64_t QfnEngine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    basalt::core::SessionState& u = slot_state(b);
    if (o.batch > 0 && cells_needed(u, positions) <= basalt::core::session_kv_cells(u)) return 0;   // no grow is due (slot_kv_back)
    const int64_t cells = o.batch > 0 ? slot_cells(u, positions) : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
    const int64_t add = std::max<int64_t>(0, (int64_t) basalt::core::session_kv_grow_bytes(u, cells));
    if (add <= 0) return 0;
    const int64_t room = room_above_reserve();
    return add > room ? (uint64_t) (add - room) : 0;
}

int64_t QfnEngine::room_above_reserve() const {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - pool_headroom());
}

int64_t QfnEngine::slot_kv_bytes(int b) {
    basalt::core::SessionState& u = slot_state(b);
    return (int64_t) (basalt::core::session_kv_mapped_bytes(u) + basalt::core::session_kv_bytes_for(u, 0));
}

std::string QfnEngine::kv_line(int b) {
    if (kv_floor <= 0) return "KV: whole";
    char line[200];
    std::snprintf(line, sizeof line, "elastic KV: slot %d backs %lld cells, the expert cache %lld of %lld slots", b,
                  (long long) basalt::core::session_kv_cells(slot_state(b)), (long long) xcache.slots(),
                  (long long) xcache.full_slots());
    return line;
}

// ---- the running state and the cells
//
// A layer split's later stages hold their layers' part of a slot's conversation on their own cards: their GDN rows,
// indexer tails and cells are saved and restored with the main card's, or a restore leaves them holding the conversation
// the slot served last.

// stage k's part of slot b's running state: its GDN rows, the PLE's history (on the main card, where the PLE block runs)
// and each of its layers' indexer tail
bool QfnEngine::stage_regions(size_t k, int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e) {
    basalt::core::SessionState& u = stage_state(k, b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    out.clear();
    out.push_back({u.gdn_state, z.gdn});
    if (k == 0 && u.ple_hist) out.push_back({u.ple_hist, z.ple});
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        out.push_back({st.idx_tail, z.tail});
        out.push_back({st.idx_dead, z.dead});
        out.push_back({st.idx_block_pos, z.block_pos});
    }
    return true;
}

size_t QfnEngine::running_bytes(int b) {
    size_t n = kHeadBytes;
    std::vector<basalt::core::DeviceRegion> r;
    std::string err;
    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!stage_regions(k, b, r, err)) return 0;
        n += basalt::core::RunningState::sum(r);
    }
    return n;
}

// every card idle: the windows' commit has landed on the main card, and a later stage's work on its own
bool QfnEngine::cards_idle(const char* what, std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

// the head holds the PLE hash's last two tokens; the regions: the main card's part, then each later stage's on its card
bool QfnEngine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    if (save && (!commit_settle(e) || !ver.wait_commit(e) || !cards_idle("running state", e))) return false;   // every stream is idle
    // the head: the PLE hash's last two tokens, the pictures' count and their rows and grids (the slot's table rows follow
    // from them)
    s.head.assign(kHeadBytes, 0);
    if (save) {
        std::memcpy(s.head.data(), u.ple_prev, 2 * sizeof(int32_t));
        const std::vector<VisImg> imgs = vis_head_imgs(b, pos);
        const int32_t n = (int32_t) imgs.size();
        std::memcpy(s.head.data() + 2 * sizeof(int32_t), &n, sizeof n);
        if (n > 0) std::memcpy(s.head.data() + 3 * sizeof(int32_t), imgs.data(), (size_t) n * sizeof(VisImg));
    }
    if (!stage_regions(0, b, s.regions, e)) return false;
    s.stream = nullptr;
    s.peer_regions.clear();
    s.further.clear();
    for (size_t k = 1; k <= stages.size(); ++k) {
        basalt::core::RunningState::LaterCard later;
        if (!stage_regions(k, b, later.regions, e)) return false;
        later.stream = stages[k - 1]->stream;
        later.device = stages[k - 1]->dev;
        if (k == 1) {
            s.peer_regions = std::move(later.regions);
            s.peer_stream = later.stream;
            s.peer_device = later.device;
        } else {
            s.further.push_back(std::move(later));
        }
    }
    return true;
}

bool QfnEngine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        int32_t n = 0;
        std::memcpy(&n, head + 2 * sizeof(int32_t), sizeof n);
        std::vector<VisImg> imgs((size_t) std::clamp<int32_t>(n, 0, kVisMaxImages));
        if (!imgs.empty()) std::memcpy(imgs.data(), head + 3 * sizeof(int32_t), imgs.size() * sizeof(VisImg));
        // a picture's rows past `pos` are still to be read: the rows of the table; else the shift
        const bool rows = std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start + im.n > pos; });
        if (!vis_set(b, std::move(imgs), rows, e)) return false;
    }
    // the indexer's spare pooled row is a copy of the partial block's dead keys, on every stage
    const size_t row = (size_t) pos / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& t = stage_state(k, b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, t, z, e)) return false;
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; z.dead > 0 && j < t.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = t.qsa_states[t.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice,
                                k == 0 ? nullptr : stages[k - 1]->stream) != cudaSuccess) {
                e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    if (!cards_idle("running state", e)) return false;
    // DIAGNOSTIC (TEMPORARY, RB3 round-2 12-16, Sol-6.2 session 3): hash the DESTINATION regions after the
    // restore + fixup (post cards_idle, no running_state() call - it would solo_leave and re-bind state).
    {
        static uint64_t g_restore_seq = 0;
        auto fnv = [](const void* p, size_t n) {
            uint64_t mix = 1469598103934665603ULL;
            const uint8_t* raw = (const uint8_t*)p;
            for (size_t i = 0; i < n; ++i) { mix ^= raw[i]; mix *= 1099511628211ULL; }
            return mix;
        };
        const int32_t* pv = u.ple_prev;
        basalt::core::SessionState& m = stage_state(0, b);
        basalt::core::ConversationStateSizes z;   // (the fixup loop's `z` was block-scoped)
        if (!basalt::core::conversation_session_sizes(g, m, z, e)) return false;
        {
            const basalt::core::OnDevice on0(0);
            std::vector<uint8_t> buf;
            buf.resize(std::max<size_t>(z.gdn, std::max<size_t>(z.ple, std::max(z.dead, z.block_pos))));
            size_t off = 0;
            auto dev_hash = [&](const void* d, size_t n) {
                cudaMemcpy(buf.data(), d, n, cudaMemcpyDeviceToHost);
                return fnv(buf.data(), n);
            };
            const uint64_t hg = dev_hash(m.gdn_state, z.gdn);
            const uint64_t hp = m.ple_hist ? dev_hash(m.ple_hist, z.ple) : 0;
            uint64_t ht = 0, hd = 0, hb = 0, hpo = 0;
            uint64_t hk = 0, hv = 0, hks = 0, hvs = 0, hpq = 0;   // DIAGNOSTIC: prefix K/V snapshot planes
            int kvmode = -1, pmul = -1;
            for (int64_t j = 0; j < m.qsa_alloc; ++j) {
                const basalt::core::QsaState& st = m.qsa_states[m.qsa_ord0 + j];
                if (z.tail)  ht ^= dev_hash(st.idx_tail, z.tail) * (uint64_t)(j + 1);
                if (z.dead)  hd ^= dev_hash(st.idx_dead, z.dead) * (uint64_t)(j + 1);
                if (z.block_pos) hb ^= dev_hash(st.idx_block_pos, z.block_pos) * (uint64_t)(j + 1);
                if (z.dead)  hpo ^= dev_hash(st.idx_pooled + row * (size_t) st.idx_pooled_stride, z.dead) * (uint64_t)(j + 1);
                (void)off;
                // Sol-6.2 session 3 turn 7: the logical prefix K/V the attention reader addresses (grouped
                // strides + host-pool authority handled by the snapshot helper itself; index=true includes the
                // completed pooled rows). Fail visibly - never hash a stale buffer.
                kvmode = st.kv_mode;
                basalt::core::ConversationKv image;
                std::string serr;
                if (!basalt::core::conversation_kv_save(image, st, g, 64, true, serr)) {
                    basalt::log::warn("basalt serve", "rb3diag: KV64 save FAILED slot=%d j=%lld: %s", (int) b, (long long) j, serr.c_str());
                    return false;
                }
                auto buf_hash = [&](const basalt::core::ConversationBuffer& buf, size_t) {
                    uint64_t mix = 1469598103934665603ULL;
                    bool ok = true;
                    const_cast<basalt::core::ConversationBuffer&>(buf).visit(0, buf.size(), [&](uint8_t* p, size_t n, size_t) {
                        for (size_t i = 0; i < n; ++i) { mix ^= p[i]; mix *= 1099511628211ULL; }
                        return ok;
                    });
                    return mix;
                };
                hk  ^= buf_hash(image.k, 0)       * (uint64_t)(j + 1);
                hv  ^= buf_hash(image.v, 0)       * (uint64_t)(j + 1);
                hks ^= buf_hash(image.k_scale, 0) * (uint64_t)(j + 1);
                hvs ^= buf_hash(image.v_scale, 0) * (uint64_t)(j + 1);
                hpq ^= buf_hash(image.pooled, 0)  * (uint64_t)(j + 1);
                if (j == 0) pmul = (int) image.page_size;   // (page_mul lives in the layout; page_size surfaced here)
            }
            basalt::log::info("basalt serve", "rb3diag: DEST seq=%llu slot=%d pos=%lld ple_prev=%d,%d gdn=%016llx ple=%016llx tail=%016llx dead=%016llx bpos=%016llx pooled=%016llx kv=%d,%d kvK=%016llx kvV=%016llx ksc=%016llx vsc=%016llx kpq=%016llx",
                              (unsigned long long) ++g_restore_seq, (int) b, (long long) pos, pv[0], pv[1],
                              (unsigned long long) hg, (unsigned long long) hp, (unsigned long long) ht,
                              (unsigned long long) hd, (unsigned long long) hb, (unsigned long long) hpo,
                              kvmode, pmul,
                              (unsigned long long) hk, (unsigned long long) hv, (unsigned long long) hks,
                              (unsigned long long) hvs, (unsigned long long) hpq);
        }
    }
    return true;
}

// the cells: each stage's layers in turn, the main card's first, then the draft layer's
size_t QfnEngine::slot_cells_bytes(int b, int64_t positions) {
    size_t n = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& u = stage_state(k, b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true);
    }
    if (draft_cells()) n += basalt::core::conversation_kv_bytes(mtp.kv_state(), g, positions, false);
    return n;
}

bool QfnEngine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    if (!ver.wait_commit(e) || !cards_idle("saving cells", e)) return false;
    kv.clear();
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            kv.emplace_back();
            if (!basalt::core::conversation_kv_save(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
        }
    }
    if (draft_cells()) {
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_save(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
    }
    return true;
}

bool QfnEngine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += (size_t) stage_state(k, b).qsa_alloc;
    if (kv.size() != layers + (draft_cells() ? 1 : 0)) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (!cards_idle("restoring cells", e)) return false;
    size_t i = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i)
            if (!basalt::core::conversation_kv_restore(kv[i], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_restore(kv.back(), mtp.kv_state(), g, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess || (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)))
            return false;
    }
    return cards_idle("restoring cells", e);
}

void QfnEngine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; solo_leave(e); }
    basalt::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
}

// ---- the prompt

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector).  0: read; else an error in `e` (or a stop the caller found).
int64_t QfnEngine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, QfnSession* self) {
    // DIAGNOSTIC (part-log v2, TEMPORARY): the REAL routing flag (qfn_slots.cpp:408's condition,
    // recomputed -- the v1 printf printed `self != nullptr`, not `window`: GLM's round-9 catch),
    // plus a state tap on every CONTINUATION part's entry (Qwen4Max 4a: the 69-arm's part-0-end
    // fork -- NaN already? -> read/planner side. Clean? -> part-1 prologue/bridge).
    if (!o.dump_tap.empty()) {
        const bool would_window = self != nullptr && r.n_tokens <= o.short_read && read_windows_ok(r.pos, r.pos + r.n_tokens);
        basalt::log::info("tap", "slot_read b=%d pos=%lld n=%lld window=%d short_read=%lld", b,
                          (long long) r.pos, (long long) r.n_tokens, (int) would_window, (long long) o.short_read);
        if (r.pos > 0) tap_state_plane(b, "part-entry", r.pos);
    }
    solo_leave(e);
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    basalt::core::SessionState& slot = slot_state(b);
    basalt::core::SessionState& view = rviews[(size_t) b];
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return 1; }
    if (!mrope_host.empty()) {   // a read from an earlier position drops the pictures at or past it
        std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
        const size_t had = imgs.size();
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start >= r.pos && !(embedding_read_ && im.start == r.pos); }), imgs.end());
        if (imgs.size() != had && !vis_set(b, std::move(imgs), vis_slot[(size_t) b].range != 0, e)) return 1;
    }
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // the read's draft rows: the main sequence
    read_no_split_ = own_table || sp.embd_rows != nullptr;
    make_view(view, b);
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    // a layer split's later stages read into the slot's own state on their cards too, not their solo session
    for (size_t k = 0; k < stages.size(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
    }
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        if (!reading_.count(b)) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && !reading_.count(b)) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    if (!df_rings(b, e)) return 1;
    df_read_sess = b;
    reading_.insert(b);
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        bool& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    const bool window = self != nullptr && r.n_tokens <= o.short_read && read_windows_ok(r.pos, r.pos + r.n_tokens);
    const auto read_window = [&] {
        // the windows read with the whole expert cache: an earlier part's loan (it stays out between the batched parts)
        // goes back first, as at the prompt's end - the solo windows' room is drained from a cache with no loan out
        QfnRead back(*this, nullptr, nullptr, 0);
        return back.finish(e) && read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r, e);
    };
    const auto read_prompt = [&] {
        QfnRead rd(*this, &view, ids, last);
        const bool ok = rd.read(r.pos, r.pos + r.n_tokens, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e);
        // the read advanced the PLE hash's token window on the view: it is the slot's
        slot.ple_prev[0] = view.ple_prev[0];
        slot.ple_prev[1] = view.ple_prev[1];
        slot.ple_token = view.ple_token;
        return ok;
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    sp.should_stop = nullptr;
    read_no_split_ = false;
    return ok ? 0 : 1;
}

bool QfnEngine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
bool QfnEngine::read_windows(QfnSession& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e) {
    basalt::model::ModelSession* ms = &self;
    std::vector<int32_t> win((size_t) S), nxt((size_t) S);
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(S, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        basalt::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        int keep = T;
        basalt::model::Result res = self.decode_window(d);
        if (res.ok()) res = self.decode_kept(&ms, &keep, 1);
        if (!res.ok()) { e = res.message; return false; }
        if (!commit_settle(e)) return false;
        if (mtp_on) {
            // the draft layer's PLE rows follow the slot's own state when the window ran in a batch
            if (!self.solo_now()) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e);
            if (!self.solo_now()) mtp.set_ple_session(&rviews[(size_t) self.slot()]);
            if (!ok) return false;
        }
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    return ver.wait_commit(e);
}

// DIAGNOSTIC (TEMPORARY, NOT for upstream): E1 -- snapshot the slot's GDN state planes across
// the loan return (QfnRead::finish refills the lent expert-cache slots). pre-refill NaN ->
// the prefill engine left it; pre clean + post NaN -> the REFILL is the writer (H4); both
// clean -> the first window itself made it (witness semantics, E5).
void QfnEngine::tap_state_plane(int b, const char* tag, int64_t positions) {
    if (o.dump_tap.empty()) return;   // diagnostics gate: only with --dump-tap
    basalt::core::SessionState& u = stage_state(0, b);
    basalt::core::ConversationStateSizes z;
    std::string se;
    if (!basalt::core::conversation_state_sizes(g, z, se)) return;   // whole-model z.gdn == session's (gdn_alloc == n_gdn, single card)
    std::vector<float> host(z.gdn / 4);   // z.gdn is BYTES (cudaMemcpy semantics): the plane is z.gdn/4 floats
    if (basalt::core::device_copy(host.data(), u.gdn_state, z.gdn, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    const int64_t n_gdn = g.n_gdn_layers();
    // UNITS (round-8 reply-2 fix): z.gdn is BYTES; host.size() == z.gdn/4 floats (the vector<float> size proves it).
    const int64_t nfloats = (int64_t) host.size();
    const int64_t row = n_gdn > 0 ? nfloats / n_gdn : nfloats;   // per-layer stride in FLOATS (817,152)
    const int64_t live = positions < 0 ? nfloats : std::min<int64_t>(positions * row, nfloats);
    int64_t nf = 0, nfl = 0, sent = 0, sentl = 0;
    double sos = 0;
    // DIAGNOSTIC (4d): per-layer FNV checksums of the rec-matrix and conv-tail regions,
    // split at gdn_state_floats()'s boundary (rec = state_size*v_heads*state_size floats,
    // conv = conv_channels*(d_conv-1)) -- turns "0 NaN" into "bit-identical to golden".
    const int64_t rec = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    uint64_t fnv_rec = 0, fnv_conv = 0;
    for (int64_t i = 0; i < nfloats; ++i) {
        const float f = host[i];
        const bool is_sent = f > 12.07f && f < 12.071f;   // E4: 0x41414141
        if (!std::isfinite(f)) { ++nf; if (i < live) ++nfl; }
        else { sos += (double) f * (double) f; if (is_sent) { ++sent; if (i < live) ++sentl; } }
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if ((i % row) < rec) fnv_rec = (fnv_rec ^ u) * 1099511628211ull;
        else fnv_conv = (fnv_conv ^ u) * 1099511628211ull;
    }
    basalt::log::info("tap", "read_finish %s b=%d gdn nonfinite=%lld/%zu sos=%e sentinel=%lld | LIVE(pos=%lld) nonfinite=%lld/%lld sentinel=%lld | fnv rec=%016llx conv=%016llx",
                      tag, b, (long long) nf, host.size(), sos, (long long) sent,
                      (long long) positions, (long long) nfl, (long long) live, (long long) sentl,
                      (unsigned long long) fnv_rec, (unsigned long long) fnv_conv);
    // DIAGNOSTIC (W-histogram): full host buffer once per tag, for the offline [layer, offset] matrix.
    // Sequence-suffixed (round-10): tag-keyed names OVERWROTE per request (the 82-arm's dump was
    // silently replaced by the later b=1 call -- GLM's 69-arm recheck exposed it).
    if (!o.dump_tap_state_dir.empty()) {
        static int dump_seq = 0;
        const std::string path = o.dump_tap_state_dir + "/gdn_" + std::to_string(++dump_seq) + "-" + tag + ".f32";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(host.data(), sizeof(float), host.size(), f);
            std::fclose(f);
        }
    }
}

bool QfnEngine::read_finish(int b, std::string& e, int64_t positions) {
    reading_.erase(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    tap_state_plane(b, "pre-refill", positions);
    QfnRead rd(*this, nullptr, nullptr, 0);
    const bool ok = rd.finish(e);
    tap_state_plane(b, "post-refill", positions);
    sp.set_session(ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve
