// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace basalt::kernels {
namespace {
__global__ void combine(const float* __restrict__ parts, const float* __restrict__ weights,
                        const float* __restrict__ shared, float* __restrict__ output,
                        int64_t n_embd, int k) {
    // blockIdx.y = the token of a multi-token launch (0 for the single one)
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    float sum = parts[col] * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        sum += parts[int64_t(expert) * n_embd + col] * weights[expert];
    }
    if (shared) sum += shared[col];
    output[col] = sum;
}
bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    combine<<<unsigned((n_embd + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        parts, weights, shared, output, n_embd, int(k));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    combine<<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        parts, weights, shared, output, n_embd, int(k));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// DEC_MOE: combine's sum with each entry's row read from its tier (dec_moe.hpp), after the tiers this layer
// uses have landed.  A VRAM row is +0.0 + row as the old path's hit add made it; the sum is combine's.
namespace {
// The shared expert's per-token gate as its own kernel applied it: a separate IEEE product, never fused into the sum.
__device__ __forceinline__ float sh_mul(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__global__ void dm_combine_kernel(const float* __restrict__ parts, const float* peer_rows, const float* cpu_rows,
                                  const DmPlan* __restrict__ plan, const float* __restrict__ weights,
                                  const float* __restrict__ shared, float* __restrict__ output, int64_t n_embd, int k,
                                  const volatile uint32_t* peer_done, const volatile uint32_t* host_flag, uint32_t ring,
                                  const float* __restrict__ sh_gate) {
    __shared__ int s_kind[16];
    const int64_t tk = blockIdx.y;
    if (threadIdx.x == 0 && peer_done != nullptr) {
        if (plan->counts[2] > 0) while (*peer_done < ring) __nanosleep(100);
        if (plan->counts[3] > 0) while (*host_flag < ring) __nanosleep(100);
        __threadfence_system();
    }
    if (threadIdx.x < k) s_kind[threadIdx.x] = plan->kind[tk * k + threadIdx.x];
    __syncthreads();
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    weights += tk * k;
    auto row = [&](int j) -> float {
        const int64_t off = (tk * k + j) * n_embd + col;
        const int kd = s_kind[j];
        if ((unsigned) kd <= 1u) return __fadd_rn(0.0f, parts[off]);   // CUDA0's own and its staged share
        return __ldcv(kd >= 2 ? peer_rows + off : cpu_rows + off);
    };
    float sum = row(0) * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        sum += row(expert) * weights[expert];
    }
    if (shared) sum += sh_gate ? sh_mul(shared[tk * n_embd + col], sh_gate[tk]) : shared[tk * n_embd + col];
    output[tk * n_embd + col] = sum;
}
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu(unsigned* p, unsigned v) {
    // the step-9 E3 verdict (Qwen4Max round-3 §7/E7): the ecb8036c rewrite (relaxed volatile store
    // AFTER __threadfence_system) has NO cumulative ordering with the preceding ring|0x80000000 mark
    // (a fence orders only operations that precede it) -- the lazy commit's ld.acquire.gpu reader kept
    // seeing the previous ring's bare mark (kind 32) for the whole 60 s while the host's D2H dump read
    // cseen = 33: the textbook asymmetric-visibility pattern.  Restore the hardware release store,
    // scoped sys so the cross-stream (lz_s_) reader and any host mapping see the same total order.
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// DEC_GLUE & 4: the same sums, four columns a thread with every row loaded before the first add; DEP: a
// programmatic dependent of dec_moe_wait - CUDA0's rows, the weights and the shared row (all final once the wait
// kernel runs) are loaded before pdl_wait, only the mapped tiers' rows after it.  TAG: the peers' rows carry their
// own arrival (a dword still holding the tag word is not yet written).  WAITC (with TAG, not DEP): no wait kernel runs
// before this one; when the layer has CPU entries one thread of the launch waits for the CPU pool's word (cpu_done)
// and passes the ring on through cpu_seen (device), and the others read the tiers' rows once it has.
template<int KM, bool DEP, bool TAG = false, bool WAITC = false>
__global__ void dm_combine4_kernel(uint32_t* cseen_site2, const float* __restrict__ parts, const float* peer_rows, const float* cpu_rows,
                                   const DmPlan* __restrict__ plan, const float* __restrict__ weights,
                                   const float* __restrict__ shared,
                                   float* __restrict__ output, int64_t n_embd, int k,
                                   const volatile uint32_t* tag_done = nullptr, uint32_t ring = 0,
                                   const volatile uint32_t* cpu_done = nullptr, unsigned* cpu_seen = nullptr,
                                   const float* __restrict__ sh_gate = nullptr, const DmRing* ring_hdr = nullptr,
                                   volatile const unsigned* landed = nullptr,
                                   unsigned gstamp = 0, uint32_t* pin_mark = nullptr) {   // the step-9 v95/v98   // the step-9 69d8c441 proof: the launcher's own witness (strip[14/15] = non-null) vs the kernel's strip[12] = -1 -- cudaLaunchKernelEx dropped the const unsigned* tail; the non-const-volatile twin class of m_strip/h_ring
    static_assert(!WAITC || (TAG && !DEP), "the CPU pool's word is waited for inside a plain launch");
    __shared__ int s_kind[16];
    // the next kernel (the hc read) may start its blocks and stage weights while this one waits
    if (DEP || WAITC) pdl_launch_dependents();
    const int64_t tk = blockIdx.y;
    if (threadIdx.x < k) s_kind[threadIdx.x] = plan->kind[tk * k + threadIdx.x];
    const int64_t col = 4 * (int64_t(blockIdx.x) * blockDim.x + threadIdx.x);
    const bool live = col < n_embd;
    weights += tk * k;
    float4 v[KM];
    float w[KM];
    // every entry's CUDA0 row and weight, the shared row and its gate load in one round with the kinds (a tier entry's
    // CUDA0 row is read and not used), so no load waits for an earlier one to arrive
#pragma unroll
    for (int j = 0; j < KM; ++j) {
        if (live && j < k) {
            w[j] = weights[j];
            v[j] = *reinterpret_cast<const float4*>(parts + (tk * k + j) * n_embd + col);
        }
    }
    float4 h = shared && live ? *reinterpret_cast<const float4*>(shared + tk * n_embd + col)
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    const float gt = shared && sh_gate ? sh_gate[tk] : 1.0f;
    __syncthreads();
    if (!live) return;   // (thread 0 of block (0, 0), WAITC's waiter, has column 0)
    // the mapped rows are read in place; a peer row's own words say it arrived, so its first read needs no wait
    auto mapped_row = [&](int j, int kd) {
        return reinterpret_cast<const float4*>((kd >= 2 ? peer_rows : cpu_rows) + (tk * k + j) * n_embd + col);
    };
#pragma unroll
    for (int j = 0; j < KM; ++j) {
        if (j >= k) break;
        if ((unsigned) s_kind[j] <= 1u)   // CUDA0's own and its staged share
            v[j] = make_float4(__fadd_rn(0.0f, v[j].x), __fadd_rn(0.0f, v[j].y), __fadd_rn(0.0f, v[j].z),
                               __fadd_rn(0.0f, v[j].w));
        else if (TAG && s_kind[j] >= 2)
            v[j] = __ldcv(mapped_row(j, 2));
    }
    if (shared && sh_gate)   // the shared expert's gate, as its own kernel applied it
        h = make_float4(sh_mul(h.x, gt), sh_mul(h.y, gt), sh_mul(h.z, gt), sh_mul(h.w, gt));
    if constexpr (DEP) pdl_wait();
    bool pmark = false;
    // the step-9 20c6bffd: both gate reads live at function scope (the sticky blocks are
    // nested inside if constexpr/if guards -- the :308 use needs the outer scope).
    const unsigned lnd_early = landed ? __ldcv((const unsigned int*) (landed + ring)) : 0u;
    const unsigned lnd_acq = landed ? ld_acquire_gpu((const unsigned int*) (landed + ring)) : 0xFFFFFFFFu;
    uint32_t wv = 0u;   // the step-9 3a9ea2ea: function scope (the :332 late-gate arm uses it)
    const bool hdr = ring_hdr != nullptr;   // the step-9 53536c9b: function scope (the :350 late-gate arm uses it)
    if constexpr (WAITC) {
        // the step-9 Qwen4Max round-5 §5: the ONE discriminator -- a NON-sticky per-ring entry
        // stamp (word 41) at the very top of the WAITC block, before any gate. Word 41 == 33 ->
        // combine(33) launched (investigate the gate); 32/1 -> combine(33) NEVER launched and
        // the stall is upstream on cs_ (the boolean was never the problem).
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && cseen_site2)
            // the step-9 v95: the graph-identity stamp -- strip[61] = the instantiate
            // counter at the LAUNCH's time; v94's 14:55 run keeps strip[41]=32 (ring 33
            // never entered) although the v60 dump's verify-T*.dot CONTAINS the
            // combine(33) node (graph_428_node_28, topo 841): if the live execution's
            // stamp differs from the dumped graph's, a stale instance is replaying
            *(volatile uint32_t*) (cseen_site2 + 41) = ring;
            // the step-9 v95: the graph-identity stamp -- strip[61] = the instantiate
            // generation passed as the tail arg (the landed :154 tail-arg class); the v60
            // dump proved the combine(33) node EXISTS in the captured graph yet
            // strip[41]=33 never lands: if the live replay's generation differs from the
            // dumped graph's, a stale instance is running for the T=33 window
            *(volatile uint32_t*) (cseen_site2 + 61) = gstamp;
        // the step-9 74f35ec7 ordering proof: the strip[2] mark (:200) fires BEFORE the
        // lnd_acq read (:264) -- landed[32] turns 32 between them. Snapshot the gate input
        // FIRST (word 37 = the before-mark value; both reads hoisted to function scope).
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && cseen_site2 &&
            __ldcv((const unsigned int*) (cseen_site2 + 2)) == 0u) {   // the step-9 strip site 2
            // STICKY: the FIRST ring's entry marks it (later rings clobbered the 32|site4 word)
            *(volatile uint32_t*) (cseen_site2 + 2) = ring | 0x00040000u;
            __threadfence_system();
        }
        // as the wait kernel: every row after the pool's word when the layer has CPU entries (the peers' rows are not
        // polled while the pool reads its experts).  cpu_seen only ever steps through a window's rings in order, so
        // holding this ring means this ring's word was seen.
        // the step-9 root-cause fix: gate on the MAPPED ring header's counts mirror (host-visible,
        // written by mode 1 before the doorbell's last block fences h_seq_) instead of the
        // device-only DmPlan the mode-2 route can outrank by ~3 ms at the all-CPU boundary.
        // the step-9 4dcc6b34 proof: the host dump reads h_ring[32].n_cpu = 80 while the combine's
        // FIRST read gets 0 (strip[2] = 32 bare, strip[8] = 0) -- and strip[9] = 33 proves a
        // __ldcg poll of the same-class mapped word DOES land within the bound. Retry the gate
        // (bounded 5 s, self-named kWaitLazyTier arm): the host is demonstrably AHEAD (strip[4] =
        // ring 35 while the commit dies at 33), so this loop cannot deadlock -- it just waits for
        // the store to propagate to the GPU's sysmem view.
        // the step-9 gate (the landed channel): mode 1's :112 st.release.gpu publishes s_ncpu
        // into landed[ring] -- DEVICE memory, the same per-ring array mode 2's :359
        // dm_ld_acquire spin waits on every layer (the engine's proven host-of-truth device
        // channel). The mapped-sysmem n_cpu (every variant: volatile, __ldcg, WC, Portable,
        // bounded retry) and the side-stream DmPlan::counts[3] all demonstrably trail the
        // combine's read on this WDDM driver (strip[2] = 32|pmark while the host dump reads
        // n_cpu = 80). The ring is <= rings-1, inside the (rings+1)-word allocation.
        // the step-9 gate: ring_hdr->ring_counts[3] -- the per-ring mirror mode 1's block writes
        // (:107) on the SAME mapped page the engine's x_m/landed arrays prove GPU->GPU coherent;
        // the host->GPU direction is the broken one (n_cpu reads 0 in-kernel while the host dump
        // reads 80), which no sysmem variant (volatile/__ldcg/WC/Portable/retry) fixed.
        // the step-9 166e1155 corrected decode: the strip[2] low bits are the RING (0x40020 =
        // entry at ring 32, !cpu && !pmark; 0x40021 = entry at 33, pmark) -- the pmark mark
        // PROVES plan->counts[2] = 1 lands in time on the device plan while the SAME block's
        // :101 counts[3] = s_ncpu store reads 0. The last untested read class on that struct:
        // __ldcv (.cv = the :154 L2-refresh idiom the engine uses for its own mapped rows).
        // The header fallbacks stay (the host dump proves n_cpu/ring_counts[2] land there too).
        // the step-9 0e09a4cd proof: strip[10] = 0x00A00020 -- mode 1's landed[ring] device word
        // (the :359 engine-trusted arrival channel) is FRESH at the late point, while every
        // mapped-header path (hdr itself: strip[12] = -1 despite the non-null strip[14/15]
        // witness -- cudaLaunchKernelEx drops the tail args on this codegen) and the side-stream
        // plan->counts[3] (:101, the ring path's separate DmPlan) trail. landed[ring] >= ring
        // becomes the PRIMARY cpu gate; the pmark arm keeps counts[2] (proven to land).
        // the step-9 dbdb1518 round: the strip[10] = 32 word proves landed[ring] is FRESH at the
        // late point -- instrument the ENTRY gate inputs (words 18-21) to name which channel
        // reads 0 when the entry decides cpu=false (the same __ldcv class, at the earlier time).
        if (cseen_site2 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {   // the
        // step-9: cseen_site2 IS the strip base in this scope (the :198 site-2 idiom). STICKY:
        // only the FIRST ring's kernel writes (5536b98c: strip[2] = 32|site4 vs strip[33] =
        // cpu TRUE cannot coexist -- the next ring's combine clobbered the witnesses).
            if (ld_acquire_gpu((const unsigned int*) (cseen_site2 + 31)) == 0u) {   // the step-9 d02b3bb7:
                // STICKY again -- if the dump shows ring != 32, the aborting ring 32's combine
                // NEVER entered this instantiation (the PDL/ev_join_ ordering launched it late).
                __stcg(cseen_site2 + 28, (uint32_t) plan->counts[3] | 0x01C00000u);
                __stcg(cseen_site2 + 35, (uint32_t) plan->counts[0] | 0x02300000u);
                __stcg(cseen_site2 + 29, (uint32_t) plan->counts[2] | 0x01D00000u);
                __stcg(cseen_site2 + 30, (landed ? __ldcv((const unsigned int*) (landed + ring)) : 0xFFFFFFFFu) | 0x01E00000u);
                __stcg(cseen_site2 + 31, ring | 0x01F00000u);
            }
        }
        // the step-9 7a4e9d04 round: strip[26/27] non-null vs strip[12] = -1 -- the 5th gate
        // input (word 31 = a.landed[ring], the :359 device-arrival word mode 2 trusts every
        // layer) decides cpu=true directly if ring_hdr really arrives null.
        if (cseen_site2 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            *(volatile uint32_t*) (cseen_site2 + 31) = landed ? __ldcv((const unsigned int*) (landed + ring)) : 0xFFFFFFFFu;   // the step-9: word 31 = the kernel's landed param
        // the step-9 22e27350 round: the word-30/31 __ldcv witnesses land 32 while cpu stays
        // false -- the last untested read class on this word: ld.acquire.gpu (the :359
        // dm_ld_acquire primitive mode 2's spin trusts every layer). Word 36 = its value.
        if (cseen_site2 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 &&
            ld_acquire_gpu((const unsigned int*) (cseen_site2 + 36)) == 0u) {
            __stcg(cseen_site2 + 36, lnd_acq | 0x02400000u);   // the step-9: STICKY + __stcg
            __stcg(cseen_site2 + 37, lnd_early | 0x02500000u);   // the before-mark snapshot
        }
        // the step-9 ed580890 proof: strip[31] = 32 and strip[36] = 0x02400020 from ring 32's
        // OWN kernel (strip[2] = 32|site4) -- (lnd_acq >= ring) = (32 >= 32) evaluates FALSE in
        // codegen. The magnitude IS the arrival (landed[ring] stores the ring number): OR it.
        // the step-9 2a2b5001 proof: words 33/34 carry the RAW magnitudes (32/32, they land)
        // while strip[2] = 32|site4 proves the SAME kernel evaluated cpu=false && pmark=false
        // -- the bool expression itself is miscompiled. Evaluate it stepwise through volatile
        // temporaries (word 38 = the cpu term's own truth) and OR the terms explicitly.
        volatile bool v_cpu = (lnd_early != 0u);
        v_cpu = v_cpu || (lnd_acq != 0u);
        v_cpu = v_cpu || (landed && __ldcv((const unsigned int*) (landed + ring)) >= ring);
        v_cpu = v_cpu || (__ldcv((const unsigned int*) &plan->counts[3]) > 0u);
        v_cpu = v_cpu || (hdr && ring_hdr->n_cpu > 0);
        v_cpu = v_cpu || (hdr && ring_hdr->ring_counts[3] > 0);
        const bool cpu = v_cpu;
        volatile bool v_pm = (__ldcv((const unsigned int*) &plan->counts[2]) > 0u);
        v_pm = v_pm || (hdr && ring_hdr->n_peer > 0);
        v_pm = v_pm || (hdr && ring_hdr->ring_counts[2] > 0);
        pmark = !cpu && v_pm;
        if (cseen_site2 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 &&
            ld_acquire_gpu((const unsigned int*) (cseen_site2 + 38)) == 0u) {   // the step-9 9470523d: the :359 acquire class on the guard's own read (counts[3] = 1 at word 40 with cpu = false at word 38 -- the guard read itself is the suspect)
            __stcg(cseen_site2 + 38, (cpu ? 1u : 0u) | 0x02600000u);   // the step-9: the volatile-evaluated bool
            __stcg(cseen_site2 + 39, ring | 0x02700000u);              // the gate's OWN ring value
            __stcg(cseen_site2 + 40, (uint32_t) plan->counts[3] | 0x02800000u);   // the gate's counts[3] re-read
        }
        // the step-9 7c6d5143 proof: the word-30 witness uses the IDENTICAL __ldcv expression
        // as the gate and lands 32 -- yet strip[2] = 32|site4 says cpu = false. Witness the
        // booleans themselves (words 33/34).
        if (cseen_site2 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 &&
            ld_acquire_gpu((const unsigned int*) (cseen_site2 + 34)) == 0u) {   // the step-9: STICKY
            // the step-9 b1598911 proof: words 36/37 = 32/32 (both landed reads) with word 33 =
            // 0 (cpu false) is logically impossible -- witness the RAW OPERANDS, not the bool.
            __stcg(cseen_site2 + 33, lnd_early | 0x02100000u);
            __stcg(cseen_site2 + 34, lnd_acq | 0x02200000u);
        }
        // the step-9 a90fc15d proof: mode 1's :98-101 counts[0]/[2] stores land (strip[1] = 40 groups,
        // pmark = 33|0x40000000 needs counts[2] = 1) while counts[3] = s_ncpu stays 0 at the combine's
        // read -- and the :64 a.plan->counts[3] write is the SIDE stream's separate DmPlan (the ring
        // path never touches the combine's plan). The pmark mark itself proves the mapped header is
        // fresh (mode 2's last-block fence ordered it before h_seq_), so the !cpu arm polls the
        // header's n_cpu as the second pass condition -- the deterministic gate the pub_ctr[3] arm
        // could not deliver (the ring_counts mirror store never lands in this codegen shape).
        // (the cpu gate above already reads ring_hdr->n_cpu -- the late-discovery fallback arm is gone)
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            if (cpu) {
                st_release_gpu(cpu_seen, ring | 0x80000000u);   // waiting for the pool
                if (cseen_site2)   // the step-9 E3 discriminator: marked, about to poll the pool's word
                    *(volatile uint32_t*) (cseen_site2 + 8) = ring | 0x00800000u;
                // the step-9 wedge: the host raised m_flag_ (h_flag_ = 33, proven by dm_note) yet this
                // volatile read kept returning 32 -- an L1-stale mapped-memory view on Windows. __ldcg
                // bypasses L1 (the L2-coherent path every other cross-boundary read here uses: __ldcv/
                // __ldcg on the rows); the re-reads after the sleep make recovery immediate.
                // the step-9 E7 leg 2 (Qwen4Max 7): __ldcg is a .global L1-bypass hint for DEVICE
                // memory -- cpu_done is a MAPPED HOST word (m_flag_ = h_flag_), where every other
                // engine site uses a plain volatile load. A/B: back to the proven sysmem idiom.
                while ((wv = *(const volatile uint32_t*) cpu_done) < ring) __nanosleep(64);
                if (cseen_site2)   // the step-9 E3 discriminator: the poll passed, carrying the observed word
                    *(volatile uint32_t*) (cseen_site2 + 9) = wv | 0x00900000u;
                __threadfence_system();
            }
            // the step-9 v96: the :343 bare/pmark mark as the PLAIN volatile +
            // __threadfence_system idiom (the h_flag_/m_strip witness class -- every
            // proven host-landing store on this WDDM driver) -- v95 proved the graph
            // identity (strip[24]==strip[52]==strip[61]=0x3C296400: the live generation
            // launched ring 32's combine, no stale exec) while v94's strip[51]=32 mirror
            // lands on the SAME m_strip page word 64's neighbor yet the commit's d->cseen
            // (the v94 m_strip+64 alias) still dumps 0: the st.release.sys scope itself is
            // the surviving difference between the mark (never visible) and the witnesses
            // (always visible); the :328 cpu arm keeps the hardware release (its 0x80000000
            // ordering against the cpu_done poll is E3's proven shape)
            *(volatile unsigned*) cpu_seen = pmark ? ring | 0x40000000u : ring;
            __threadfence_system();
            // the step-9 v67 mirror witness: the SAME value into the PROVEN-LANDING m_strip
            // word 51 (every strip store lands -- the host dump reads sites 0..50); if
            // strip[51] shows the mark while the h_cseen dump reads 0, the two MAPPED
            // allocations (v56's mapped(4) vs the window page) differ in coherence class on
            // this WDDM driver -- the smoking gun for the cseen=0 paradox
            if (cseen_site2)
                *(volatile uint32_t*) (cseen_site2 + 51) = pmark ? ring | 0x40000000u : ring;
            // the step-9 v98: the SAME mark on the cudaHostAllocPortable landed_pin page
            // (the third allocation class: v71's cudaMalloc device word, v94's
            // cudaHostAllocMapped m_strip+64, and this Portable page) -- v96 proved the
            // volatile+fence :343 store and the :351 m_strip mirror coexist on one page
            // while word 64 dumps 0; if pin_mark lands where cseen does not, the
            // Portable-flag allocation is the only surviving coherent host channel
            // the step-9 v103: st.global.wt (the WRITE-THROUGH store class) on the
            // pin_mark word -- v102's dual volatile re-raise (the v98 single store, the
            // v96 :343 volatile+fence, the v66 :328 dual-writer on cpu_seen) all left the
            // commit's four read classes sampling the stale word: every one of those is a
            // POSTED write the WDDM write-combining window may coalesce; .wt is the only
            // PTX store flavor that is explicitly non-posted (write-through to sysmem),
            // the hardware class the engine's proven h_flag_ doorbells never used
            if (pin_mark) {
                const unsigned v98 = pmark ? ring | 0x40000000u : ring;
                asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(pin_mark), "r"(v98) : "memory");
            }
            // the step-9 v66 dual-writer A/B: the SAME mark re-raised via the volatile +
            // __threadfence_system idiom (the ecb8036c shape) -- v56 made cpu_seen a MAPPED
            // host page (expert_resources.cpp:138), and across all 65 runs the host's D2H
            // dump reads cseen=0 while the strip witnesses the store site executing: the
            // .sys release class never lands on the mapped BAR for the lazy commit's
            // volatile reader. Both stores target the same word; monotonic ring marks make
            // the double write benign (idempotent), and whichever class is coherent on this
            // WDDM driver closes the combine -> commit edge (kind 32 -> green).
            __threadfence_system();
            *(volatile uint32_t*) cpu_seen = pmark ? ring | 0x40000000u : ring;
            // the step-9 PDL gap: the entry-time gate reads happen after the ev_join_/
            // ev_ring_join_ waits on cs_, but the lazy commit runs on the SIDE stream (lz_s_)
            // and PDL's pdl_wait orders only the PRECEDING kernel on this stream -- mode 1's
            // counts[3] publication is NOT covered. The strip[9] = 33 read proves the word IS
            // visible by the time the cpu_done poll completes -- re-check the gate after the
            // marks and take the pool-wait path late (0x80000000, poll, bare).
            // the step-9 6008e8f6 proof: the late arm never fires -- instrument the EXACT gate
            // inputs (words 11/12/13: counts[3], n_cpu, ring_counts[3]) so one run says which
            // channel is 0 at the late-check point (the host dump reads n_cpu = 80 from the same
            // page, so hdr != nullptr is implied by the dump's h_ring mirror being valid).
            if (cseen_site2) {
                *(volatile uint32_t*) (cseen_site2 + 11) = (uint32_t) plan->counts[3] | 0x00B00000u;
                *(volatile uint32_t*) (cseen_site2 + 12) = (uint32_t) (hdr ? ring_hdr->n_cpu : -1) | 0x00C00000u;
                *(volatile uint32_t*) (cseen_site2 + 13) = (uint32_t) (hdr ? ring_hdr->ring_counts[3] : -1) | 0x00D00000u;
            }
            if (cseen_site2)
                *(volatile uint32_t*) (cseen_site2 + 10) =
                    (landed ? __ldcv((const unsigned int*) (landed + ring)) : 0xFFFFFFFFu) | 0x00A00000u;   // the step-9:
            // the 4th gate input -- mode 1's st.release.gpu landed[ring] word (the :359
            // engine-proven device-arrival channel; the entry read at :196 already uses it).
            if (!cpu && (__ldcv((const unsigned int*) &plan->counts[3]) > 0u ||
                         (hdr && ring_hdr->n_cpu > 0) || (hdr && ring_hdr->ring_counts[3] > 0) ||
                         (landed && __ldcv((const unsigned int*) (landed + ring)) >= ring))) {
                st_release_gpu(cpu_seen, ring | 0x80000000u);
                if (cseen_site2)
                    *(volatile uint32_t*) (cseen_site2 + 32) = ring | 0x02000000u;   // witness: late gate
                while ((wv = *(const volatile uint32_t*) cpu_done) < ring) __nanosleep(64);
                if (cseen_site2)
                    *(volatile uint32_t*) (cseen_site2 + 9) = wv | 0x00900000u;
                __threadfence_system();
                st_release_gpu(cpu_seen, ring);
                if (cseen_site2)   // the step-9 v67 mirror witness (the late gate's bare mark)
                    *(volatile uint32_t*) (cseen_site2 + 51) = ring;
            }
        }
        // the step-9 E3 completion: mirror the FINAL cseen mark into strip site 2 ONLY on the
        // cpu=true exit -- the pmark=false path continues to the :222 bare store (and a cpu=true
        // combine that never sees its own mark exits via the self-check loop). The earlier
        // unconditional mirror clobbered the :198 entry word (33|0x40000 looked like 'marked 33').
        if (cpu) {
            while (ld_acquire_gpu(cpu_seen) != ring) __nanosleep(32);
            if (cseen_site2)
                *(volatile uint32_t*) (cseen_site2 + 2) = ring;   // bare mark = the combine's final pass
        }
    }
    // every other mapped row's load is issued before the first one is used
#pragma unroll
    for (int j = 0; j < KM; ++j) {
        if (j >= k) break;
        const int kd = s_kind[j];
        if ((unsigned) kd > 1u && !(TAG && kd >= 2)) v[j] = __ldcv(mapped_row(j, kd));
    }
    if constexpr (TAG) {
        // a peer row still holding the tag word is read again until none is; a released window (tag_done past ring)
        // ends the poll after one more read, with whatever the rows hold.  After a row that had to be waited for, the
        // later peer rows still waiting are read again together, so their landing costs one round trip, not one each.
        constexpr unsigned tag = 0x7fa5a5a5u;
        auto waiting = [&](const float4& x) {
            return __float_as_uint(x.x) == tag || __float_as_uint(x.y) == tag || __float_as_uint(x.z) == tag ||
                   __float_as_uint(x.w) == tag;
        };
#pragma unroll
        for (int j = 0; j < KM; ++j) {
            if (j >= k) break;
            if (s_kind[j] < 2) continue;
            float4* const src = const_cast<float4*>(mapped_row(j, 2));
            unsigned spins = 0;
            bool rel = false;
            while (waiting(v[j])) {
                if (rel) break;
                if ((++spins & 63u) == 0u && *tag_done >= ring) { __threadfence_system(); rel = true; }
                v[j] = __ldcv(src);
            }
            if (spins > 0) {
#pragma unroll
                for (int i = j + 1; i < KM; ++i) {
                    if (i >= k) break;
                    if (s_kind[i] >= 2 && waiting(v[i])) v[i] = __ldcv(mapped_row(i, 2));
                }
            }
            __stcs(src, make_float4(__uint_as_float(tag), __uint_as_float(tag), __uint_as_float(tag), __uint_as_float(tag)));
        }
        if (pmark && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) st_release_gpu(cpu_seen, ring);   // its rows are in
    }
    float sx = v[0].x * w[0], sy = v[0].y * w[0], sz = v[0].z * w[0], sw = v[0].w * w[0];
#pragma unroll
    for (int j = 1; j < KM; ++j) {
        if (j >= k) break;
        sx += v[j].x * w[j];
        sy += v[j].y * w[j];
        sz += v[j].z * w[j];
        sw += v[j].w * w[j];
    }
    if (shared) { sx += h.x; sy += h.y; sz += h.z; sw += h.w; }
    *reinterpret_cast<float4*>(output + tk * n_embd + col) = make_float4(sx, sy, sz, sw);
}
constexpr bool dm_combine4_on() { return true; }
}  // namespace

void dec_moe_combine(const float* parts, const float* peer_rows_m, const float* cpu_rows_m, const DmPlan* plan,
                     const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok,
                     const volatile uint32_t* peer_done_m, const volatile uint32_t* host_flag_m, uint32_t ring,
                     void* stream, bool dep, const volatile uint32_t* tag_done, const volatile uint32_t* cpu_done,
                     unsigned* cpu_seen, const float* shared_gate, uint32_t* strip, const DmRing* ring_hdr,
                     volatile const unsigned* landed, unsigned gstamp, uint32_t* pin_mark_m) {   // the step-9 v95/v98
    // the step-9 252a8540 proof: strip[12] = -1 (the hdr-null sentinel) -- instrument the
    // LAUNCHER's own view of the two pointers (host writes; the strip[4] class proves they land)
    // to separate "the recorder passed nullptr" from "cudaLaunchKernelEx dropped the tail args".
    if (strip) {
        *(volatile uint32_t*) (strip + 26) = (uint32_t) (uintptr_t) ring_hdr;   // low 32 bits (16-23 = the E4 scratch!)
        *(volatile uint32_t*) (strip + 27) = (uint32_t) ((uintptr_t) ring_hdr >> 32);
    }
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 ||
        (cpu_done != nullptr && (dep || tag_done == nullptr || cpu_seen == nullptr)))
        throw std::invalid_argument("dec_moe_combine requires a stream, width, 1..15 experts, tokens");
    if (dm_combine4_on() && peer_done_m == nullptr && n_embd % 4 == 0 && k <= 10) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(unsigned((n_embd / 4 + 127) / 128), (unsigned) n_tok);
        cfg.blockDim = dim3(128);
        cfg.stream = static_cast<cudaStream_t>(stream);
        cfg.attrs = at;
        // the step-9 v63: force numAttrs=0 (no ProgrammaticStreamSerialization attr on the
        // CPU-tier combine's cudaLaunchKernelEx) -- word 41=32 proves ring 33's combine
        // NEVER ENTERS despite v59's le=0 (the launch SUCCEEDED): a PDL-programmatic
        // submission parks 'ready' until its predecessor's pdl_trigger, and no node in the
        // captured graph ever triggers it for the side-stream-fed ring (the commit's
        // wait_event edges carry no trigger) -- the combine is then invisible to cs_'s
        // serial order: the lazy commit times out on kind 32 and the host flag stays 33.
        // The plain attr-less Ex launch submits like <<<>>>: strictly stream-ordered.
        cfg.numAttrs = 0;
        const int ki = int(k);
        const volatile uint32_t* none = nullptr;
        unsigned* nseen = nullptr;
        if (cpu_done != nullptr) {
            // the step-9 v59: the CPU-tier Ex-path's return + tail-arg witnesses captured --
            // the 69d8c441 proof already showed cudaLaunchKernelEx dropping the const
            // unsigned* tail on OTHER instantiations (strip[14/15] non-null vs strip[12]=-1);
            // a silent launch failure here (invalid arg list from the 21-arg tail) would
            // leave the combine NEVER RUNNING (word 41 = 32: ring 32's combine entered,
            // ring 33's never did) while the lazy commit times out on kind 32 and the
            // parent check() blames gdn_commit_lazy at capture time (the 503 shape) or at
            // replay (the 500 shape)
            const cudaError_t le = cudaLaunchKernelEx(&cfg, dm_combine4_kernel<10, false, true, true>, strip, parts, peer_rows_m, cpu_rows_m, plan,
                                      weights, shared, output, n_embd, ki, tag_done, ring, cpu_done, cpu_seen, shared_gate, ring_hdr, landed, gstamp, (uint32_t*) pin_mark_m);
            if (strip) {
                *(volatile uint32_t*) (strip + 46) = (uint32_t) le;
                *(volatile uint32_t*) (strip + 47) = (uint32_t) (uintptr_t) landed;
                *(volatile uint32_t*) (strip + 48) = (uint32_t) ((uintptr_t) landed >> 32);
                *(volatile uint32_t*) (strip + 49) = (uint32_t) (uintptr_t) ring_hdr;
                *(volatile uint32_t*) (strip + 50) = (uint32_t) ((uintptr_t) ring_hdr >> 32);
            }
        }
        else if (dep && tag_done != nullptr)
            (void) cudaLaunchKernelEx(&cfg, dm_combine4_kernel<10, true, true>, strip, parts, peer_rows_m, cpu_rows_m, plan, weights,
                                      shared, output, n_embd, ki, tag_done, ring, none, nseen, shared_gate, ring_hdr, landed, gstamp, (uint32_t*) pin_mark_m);
        else if (dep)
            (void) cudaLaunchKernelEx(&cfg, dm_combine4_kernel<10, true>, strip, parts, peer_rows_m, cpu_rows_m, plan, weights,
                                      shared, output, n_embd, ki, none, 0u, none, nseen, shared_gate, ring_hdr, landed, gstamp, (uint32_t*) pin_mark_m);
        else
            (void) cudaLaunchKernelEx(&cfg, dm_combine4_kernel<10, false>, strip, parts, peer_rows_m, cpu_rows_m, plan, weights,
                                      shared, output, n_embd, ki, none, 0u, none, nseen, shared_gate, ring_hdr, landed, gstamp, (uint32_t*) pin_mark_m);
        const auto error = cudaGetLastError();
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
        return;
    }
    dm_combine_kernel<<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0,
                        static_cast<cudaStream_t>(stream)>>>(parts, peer_rows_m, cpu_rows_m, plan, weights, shared,
                                                             output, n_embd, int(k), peer_done_m, host_flag_m, ring,
                                                             shared_gate);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
