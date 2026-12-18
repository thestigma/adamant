# Deviation map: Adamant rebase v0.7.1 → rebase branch

<!-- hermes_session=local-adec30d97d0cbe8306ad3ff8b7d6f38e15ec9be79dfb89da8a9cf554f3537fb7 created=2026-12-12 purpose="Deviation index for future 0.7.x rebases" -->

For the NEXT incremental rebase (0.7.2, 0.7.3 ...): this is the short map of where this
branch intentionally deviates from upstream Basalt `v0.7.1`, and which families are
EXPECTED conflicts vs which should be re-diffed against upstream hunks.

Full per-hunk evidence: `rebase-run/drift-audit-2026-12-12/DRIFT-AUDIT.md` +
`git log v0.7.1..HEAD` (every cleanup commit cites `DRIFT-AUDIT-2026-12-12`).
Milestone narrative: `rebase-run/MILESTONE-2026-12-12.md`.

## A. Blackwell-only replacements (expected, quarantined — low conflict risk)

- **Exclude-by-CMake** (files stay on disk, never built): `moe_fp4.cu`, `fp4_dense.cu`,
  `mid_chain*.cu`, `expert_fp4.cpp`, `attn_chain_*.cuh`; v0.7.1-only surfaces carved
  following `043b67fa` semantics (`fp4_fused_layout`, `Fp4FusedPtrs`, `kPeerNoFp4Rows`,
  `fp4::warm`, `narrow_bf16_parity`).
- **Single-CC arch gate**: v0.7.1's `add_compile_definitions(BASALT_CUDA_CC=...)` cannot
  express `86;89`; configure one capability at a time, CI builds `89` and `86` separately
  (`86a`/`89a` do not exist — `BASALT_CUDA_ARCH_A` falls back below CC 90).
- **sm_8x source guards** on the `basalt::prefill::i8::` closure (`prefill_i8`,
  `window_gemm`, `kernels_tile`) — a hard qwen4exp dependency.
- **Replacement kernels**: `dense_tc`/`dense_sk` FP16/INT8 tensor-core paths stand in for
  FP8/NVFP4; MMQ retained.
- **`install_root()`** supersedes adamant's `module_dir()` expert-profile lookup;
  `experts.cpp Group::compute` dropped the `if (fp4_l) return compute_fp4(...)` branch
  (v0.7.1 already absorbed `core::progress_beat()`).

## B. Non-Blackwell structural deviations (the real forks — review these first on rebase)

All born from the step-9 wedge/IMA hunt on our regime (WDDM + sm_86 + multi-stream CUDA
graphs + 2-GPU), NOT from the Blackwell replacement. Keep the shapes; re-read the
comments before touching.

1. **verify capture-graph cycle-cut lineage (v46→v116)** — `record_moe.cpp`,
   `record_layer.cpp`: the `lz_fork_`/`lz_join_` fork edges, the `!lz_forked` skip of the
   `ev_join_[l]` wait, the `ev_ring_join_` re-join history, and the **v110 `stop=nullptr`**
   lazy-commit shape (`gdn_commit_lazy(..., nullptr, ring, ...)`) — the single-line
   removal of the cross-window `cseen` spin. DO NOT touch the waits' topology; the
   comments name each bisected variant.
2. **commit-graph host→GPU doorbell (v53)** — `commit.cpp`: `gdn_commit_begin` reads the
   MAPPED host word `h_commit_` (not the device alias `m_commit_`) as the graph's first
   node — the proven host->GPU doorbell idiom closing the cross-window cycle.
3. **hc8_gr scratch reservation contract** — `hc8_gr.cu`: `hc8_gr_reserve()` must run at
   init OUTSIDE any capture (v139, dual UAF from core.15668); capture-time first touch is
   a LOUD `std::exit(1)` (v135c), never an in-capture `cudaMallocAsync`; `part[]` row
   stride `(MAX_HC+1)*TT` + `blockIdx.z` tile slot (v140 — the reader was always right).
4. **wait_abort device-witness protocol** — `wait_abort.cu/hpp`: `wait_abort_code/text/
   release/clear` + the v112/v118/v124 **destroy-then-NULL** handle resets (real
   use-after-destroy fixes) and the v123b `q()` null-guard shape.
5. **PDL-tolerant capture retry state machine (v44)** — `capture.cpp`: a T=1 PDL capture
   failing with 'unjoined work' while `rerr` is EMPTY is a benign WARNING — `retry_plain`
   tolerates it; every other restructure made it fatal historically.
6. **run_end `lz_s_` sync + E1 abort gate** — `execution.cpp`: `cudaStreamSynchronize
   (lz_s_)` (an orphan lazy commit's bound burns the NEXT window's marks otherwise) and
   `wait_abort_code() != 0 → release_gpu_waits(0) → return -1`.
7. **open DEVIATIONs (revisit each rebase)**: the serve_poll watchdog `20 s → 120 s`
   (cold CPU-tier first dispatch rationale — re-validate, revertible); `g_pair = 22` /
   `DEC_*` exp_flag tables where they diverged.

## C. Instrumentation debt REMOVED 2026-12-12 (do not resurrect on merge)

Removed by the drift-audit pass (each in `git log`): the `ev_query/ev_record/ev_chk`
registry, `v117/v125 CHK` brackets, `BASALT_PF_SYNC` hard-sync, per-ring `ring NN
observed` journal, `KV-MAP/KV-UNMAP` journal, `BASALT_GRAPH_DUMP_DIR` dot blocks,
`v113 ev_pre_/ev_post_` vectors, `v123 dm_note` events grid, `v95 g_basalt_graph_stamp`,
`v108 h_cseen` pre-raise (dead since v109), round-9 §6 `cudaPointerGetAttributes`
discriminator, `CUDA::cuda_driver` 88-site CMake sweep (0 `cu*` calls remain), dead
`bf16_dequant_row`, `ENGINE_SILENCE_S` 1800→300 revert, and the `m_strip` 64-word
witness page (see `DRIFT-AUDIT #11`). If an upstream merge re-adds similar probes,
re-check the removal rationale first — two of these families (query-NotReady,
dropped-record) caused live regressions during removal; the fixups in `git log`
document the invariants that must survive.

## D. Rebase recipe (iterative 0.7.x)

1. `git checkout -b rebase/basalt-0.7.N upstream/0.7.N` and replay this branch's
   commit series by family (A → B.1..B.6 → tests/CI), NOT by cherry-pick order.
2. Re-run the gates in order: compile (catches dropped-`+cudaEventRecord` misses),
   then SERVE (catches capture-ordering breaks — `dense_tc_pair` `exit(1)` with
   'previous error during capture' = an in-capture event waited without record, see
   fixup-3), then the battery vs `rebase-run/battery-*/results.jsonl`.
3. Audit unwrap batches 1:1: every `-wrapper_call` needs its `+raw_call` line —
   a deleted RECORD is compile-silent but capture-FATAL (the 12-12 lesson).
4. After removing a parameter, grep ONLY names the symbol: call sites that passed the
   strip arg as a bare `nullptr` (`f(x, nullptr, y)` before, `f(x, y)` after) are
   invisible to a `strip`-string sweep — the residual sweep must ALSO grep the call
   pattern with `nullptr` in the removed slot, or lean on the build gate (the 12-12
   #11 fixup `a37ecc2a`: 3 such sites in `layer.cpp`/`dec_moe_host.cuh` macros).

## E. Open DEVIATION calls — resolution log

The 4 DEVIATION rows the goal-#1 audit left for reviewer judgement
(`drift-audit-2026-12-12/DRIFT-AUDIT.md` rows 43/46/137/155/218), worked on the
post-green-battery pass. Row 224 (`bf16_dequant_row`) went with §C.

| Row | Item | Call | Evidence |
|---|---|---|---|
| 46 | `raise_flag` rewrite | **REVERTED to upstream** (`edd4b61d`) | Body verified byte-identical to `git show v0.7.1` — the plain 4-line `atomic_ref` CAS loop. The rewrite's own comment already recorded the 'stale cached line' diagnosis as wrong and the lane as dead on the solo path; the surviving 'CAS never lowers the word' argument IS upstream's loop (lock cmpxchg is a full x86 barrier regardless of the memory-order tags). |
| 218 | `data/profiles/qwen4exp-48x256.prof` | **KEEP version-tracked** | `shipped_profiles()` only hard-requires `qwen4exp-48x512`, but `qfn_run.cpp:91-97` auto-resolves `install_root()/data/profiles/<arch>-<L>x<E>.prof` and `serve` **fatals** when absent — and the Strix lane bats pass no `--expert-profile`. The green battery therefore *proves* the file is required inside the clone's `install_root()`; moving it box-side would break every lane launch. |
| 43 | serve_poll watchdog `20 s -> 120 s` | **PENDING (measured)** | Re-validated against the pre-cleanup journal (`ring N observed at X ms`, 5,834 samples over 62 cold boots in the 12-11/12-12 smoke log): cold first-window worst single-layer wait 167-403 ms typical, **5,447 ms absolute worst** (a single pre-v110 variant); `ring 48` full-window max 406 ms. So 20 s = 3.7x headroom over the worst wait ever recorded and 120 s = 22x — the '20 s could not cover a cold first CPU-tier dispatch' claim is not supported by the data. Revert is data-supported; the remaining trade-off is wedge-detection latency on the brain lane, so it is a reviewer call. |
| 137/155 | `landed_pin` ordering + forced `cudaHostAllocPortable` | **PENDING (gate cost)** | `set_peer_portable(o.peer_device >= 1 \|\| split_mode)` (`qfn_run.cpp:175`) means the **solo lane resolves to `false`**, so reverting to `peer_portable() ? Portable : 0` *changes* solo-lane alloc flags away from the proven `Portable`. Row 155 requires the #2 battery (48/48 rings + triple 3/3) before flipping; a true two-card run additionally contends with the Ti 8084 brain's card. Keep until that gate is authorised. |

## F. 0.7.1 chapter close-out (Step C, 12-18) — the 0.8.0 port's starting map

- **Anchor:** `rebase/basalt-0.7.1` fast-forwarded `cde235f2 → 09845e16` (Step A pick set + `a63fa084` RB2 wire gate + `09845e16` RB10 clamp) — the FF kept the tree byte-identical to the battery-verified clean branch (12/12 arms, suite `1914/10F/22E/66sk` 32-item reference). Immutable tag **`port-base-071`**; box exe provenance in `rebase-run/bug-index.md` §Step C record.
- **Shipped upstream:** PR [jesdga95/basalt#3072](https://github.com/jesdga95/basalt/pull/3072) — 4 commits **re-resolved on pristine `v0.8.0` (`bb70ebecd4fa`)**: `dcfcbaada` (a.o-null two-launch + null refusals) / `7a42a15eb` (`batch_rec_` `ra.o`) / `a1f31b03e` (RB4 400) / `78887c2e8` (RB10 `explicit_slots()` clamp). Those shas exist ONLY on the PR branch (`pr/basalt-sm86-coherence-v080`); the **line-canonical** shas stay `de11ced7`-family + `345771b0` + `09845e16` here — never merge the v080 re-shas back into the 0.7.1 line.
- **Pre-post audit (12-18, `bug-index.md` §Step B):** two of the eight planned claims were **port-internal**, not upstream defects — `load_stage` NTH/ISSUERS (`7ee19c55`/`6cb860cc`: `cp16`/`QkTile` live only in our `#else` staging branch) and the `fl_.spins` false watchdog (`5a9bd17b`: pristine stamps `wait_t0`+`spins=0` together). Both fixes remain on the line; the PR body/`KNOWN_ISSUES.md` carry the corrected framing. **Lesson: eligibility = the DEFECT's exact line in the pristine tree, not a symbol's presence on the port line.**
- **Line-only (excluded from the PR set):** RB2 tripwire trio (`c54ec373`/`05a0479a`/`a63fa084` — unreproduced bug's trap; log-side fid default, `ADAMANT_RB2_FID=1` on-wire), RB3 `pin_algo` pin (`57641f1e` — `prefill/gemm.cu` + `pin_algo` are re-derivation-only), `ev_join_[l - lb_]` per-layer array (step-9 4-hardening; pristine scalar stays upstream), NTH/ISSUERS + watchdog hunks.
- **0.8.0 re-apply candidates** (PORT-PREP §5.1: verified still unfixed in pristine `v0.8.0`): `de11ced7` a.o-null pattern, `ebd1721f` `batch_rec_` norm, `5a9bd17b` watchdog (only if the 0.8.0 tree grows the buggy variant), `345771b0` sampling 400, `09845e16` clamp — cite PR #3072's fate when picking.
- **Repository topology:** git parent = `jesdga95/basalt` (no nixcat-dev ancestor in this history); **`thestigma/basalt`** (native fork, clone remote `basalt`) hosts forward-facing refs — PR heads, `port-base-071`, future `port/0.8.0`; `thestigma/adamant` (remote `fork`) = read-only historical line (diag branches, `fix-verified-1215b`/`goal2-confirmed-1214`/`rebase-green-12-12` tags, consult-packet/RB3 evidence-pinned blob URLs — keep alive, never move).
- **Deferrals into/after the port:** RB7 QSA `idx_pooled_stride=1536` audit (open-LOW), RB3 opt-in fixed-placement flag (low-priority candidate), `diag-kit/` full versioning (raw-copy snapshot at `rebase-run/diag-kit/`), RB8 vision temp-dir upstream re-route (`thestigma/adamant` internal PR #1 — batched for later, per user 12-18).

