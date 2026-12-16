<!-- hermes_session=local-13511f41906d804e632e22937c1e1e4f17240e07917c9b379967625991868785 created=2026-12-15 purpose="Git-tracked defect registry for the rebase line" -->
# Known issues — Adamant rebase line

> **Canonical registry:** `Research/Inference engines/Adamant/rebase-run/bug-index.md` (RB-series, rebase project).
> This git-tracked file mirrors the same defects as **KI-1..8 = RB-1..8** so the code tree carries the index offline; keep both in sync on status changes (update `rebase-run/bug-index.md` first, mirror here).
> The **loop-port** project (loop-adapter feature on the old tree) keeps a SEPARATE registry at `loop-port-run/bug-index.md` (B-series) — do not mix. Related prior finding: loop-port **B6** (serve layer doesn't propagate request `seed`) is the same determinism family as KI-3/RB3 — cross-reference before root-causing.

Living registry of OPEN and PARTIALLY-FIXED defects found while running the sm_86/sm_89 rebase.
One row per issue, detail section below. Convention (mirrors `loop-port-run/deviations.md`):
the index is durable; full evidence stays in the linked run reports.

| ID | Severity | Status | One-line | Found by |
|----|----------|--------|----------|--------|
| KI-1 | **HIGH** | **FIXED** `ebd1721f`+`5a9bd17b` (12-16) | multi-slot `batch_rec_` capture garbled BOTH slots (missing norm on the pre-sm_90 seg branch) + false 120-s watchdog (stale `fl_.spins`); 3/3 `conc2` rounds coherent | stress S8 (12-15) |
| KI-2 | HIGH | **OPEN — unreproduced (instrumented + live-verified 12-16)** | 240K request: engine logs `done end=stop` but HTTP response never delivered (client hangs; lane stays healthy) — one `fid` correlates yield-done (`:2325` PRIMARY chat exit; `:2584` tail) / adapter-received / collect-returned / http-write-begin-end (`e7146eb5`) | stress S4 (12-15) |
| KI-3 | MEDIUM | **FIXED** `d22b1f81` (12-16) | greedy cold-vs-cached prefill divergence: `GetHeuristic got=1` (no native split-K=1 for `Nx2560`) → per-width `cublasGemmEx` fallback; two-pass selection now pins a forced `split-K=1/NONE` copy — cold1==cached sha `dd4ffa38…` live | stress S6 (12-15) |
| KI-9 | LOW | **OPEN** (12-16, found incidentally) | OpenAI body reports `usage.prompt_tokens_details.cached_tokens: 0` while the engine logs `pp=65/64c` the same second — serve never maps `cache_n` into the usage detail block | rb3-ab (12-16) |
| KI-4 | LOW | **FIXED** `345771b0` (12-16) + `stop` half `not-machinery` | `min_tokens`/`ignore_eos` now a named 400; `stop` was never broken (S12 asked for the word `seven`, model emits digit `7`) | stress S12 (12-15) |
| KI-5 | MEDIUM | **not-reproduced** (12-16) | `--vision off` 2.3x decode penalty does NOT reproduce on `5a9bd17b` with a code vehicle (off 27.7 / external 28.2 / dynamic 26.5, ±6%); historical 62.3 was prose-loop-confounded; UD31 inversion unverified, not disproved | fix-verify session (12-15) |
| KI-6 | LOW | **not-machinery** (12-16) | session `resume` "misquote" = stateless-protocol artifact: the arm sent `[turn2]` without history; one request WITH client history quotes turn-1 verbatim-correct | goal2 session (12-14) |
| KI-7 | LOW | **OPEN** (ticketed) | QSA `idx_pooled_stride=1536` (l=3) — separate audit never a Goal-2 condition | round-7 |
| KI-8 | MEDIUM | **OPEN** (fix finalized + **pushed 12-16**, PR #1 Draft) | `--vision dynamic`/`cpu`/`<N>` lane dies permanently (`FileNotFoundError` on `%TEMP%\basalt-vision-<rand>\*`) after a Windows temp cleaner deletes the scratch dir mid-run | loop-port tree (12-15) |

**Fixed (tracked here for completeness):**
- GDN one-launch `a.o`-null stale-q8_1 coherence — `de11ced7`, verified flag-free (12-15).
- `load_stage` NTH-stride uninitialized smem (>64-token prefill NaN) — `7ee19c55`, verified (12-15).
- `batch_rec_` call-site `ra.o=null` loud refusal → `std::exit(1)` — `504901d1` (12-15). *Note: this fixed only the crash symptom of KI-1; the underlying capture-route corruption remains.*

---

## KI-1 — multi-slot `batch_rec_` graph-capture corruption (HIGH) — FIXED
- **Symptom:** two simultaneous requests on one serve → both slots garbled **from token 0** (`·`-collapse, CJK, `word×209` cycling, stop-ratio 0.0); single-in-flight unaffected. Deterministic `conc2` repro on `fix-verified-1215b`.
- **Defect 1 (`ebd1721f`):** the `batch_rec_` branch (`record_gdn.cpp:101`) called `dec_gdn_rec_seg` and returned WITHOUT the gated RMS-norm + Q8_1 launch the non-batch two-launch pair always performs; on pre-sm_90 the segmented SPLIT kernel writes raw `o` (`v_.y_`) only, so `out_proj()` consumed the stale `v_.xq_` — the goal-2 epilogue-skip class on the CUDA-graph capture route. Fix: one `dec_gdn_rec_norm(ra_in, n, cs)` dependent launch, `#if BASALT_CUDA_CC < 90` (mirrors `gdn_window.cu:1033`'s SegK selection; sm_90+ fuses it).
- **Defect 2 (`5a9bd17b`):** the round-2 `verify: timed out at layer 0; 0 rings published, host flag 0, mix 0/0 nt 1` engine death was a FALSE 120-s watchdog: `run_begin()` resets `fl_.k`/`fl_.waiting` but not `fl_.spins`, so a completed ring left `spins != 0`, the next flight skipped `if (fl_.spins == 0) wait_t0 = now()` and inherited the previous timestamp — firing within the same second. Fix: stamp unconditionally inside the `!fl_.waiting` block (E1b 'once per flight' preserved).
- **Investigation:** Sol-6.2 consult (`rebase-run/consult-rb1-2026-12-16/`, 5 turns; null-`a.o` ruled out first, string-anchor forensics identified the solo-vs-batch log split, one-line timer diff delivered). **Verified:** 3/3 consecutive `conc2` rounds, one server lifetime, both slots coherent, batch-window capture logged at 03:32:49, zero post-fix timeouts (`out/rb2-r{1,2,3}-{a,b}.out`).

## KI-2 — 240K response never delivered (HIGH, unreproduced)
- **Symptom:** engine logs `s8 done pp=240055 … end=stop`, but the client's curl hangs indefinitely (0-byte output); the stall watchdog does not fire (engine `busy=false` exempts it, `protocol.cpp:497`); the lane serves the NEXT request normally (6.7 s).
- **Seen on:** `de11ced7`, once. **Not reproduced** on `504901d1` (identical 240K/32 request delivered in 66.7 s).
- **Suspect area:** serve frontend non-stream path (`serve/handler.py` `_openai` → `openai_collect` → `primed(monitor.capture(...))`).
- **Disposition:** keep armed; on recurrence capture frontend thread state mid-hang before killing.

## KI-3 — cold vs cached prefill divergence at greedy (MEDIUM) — LOCALIZED
- **Symptom:** same prompt, same engine lifetime, `temperature=0` + `seed=1234`: the `cache_n=0` run and the `cache_n=60` run produce different text. Warm↔warm repeats are byte-identical (sha-verified), so it is not a race — it is prefill-path numerics (cached-prefix reuse vs full re-read).
- **Localized 12-16, then instrumented the same day (`42ef2d7c`→`7b5faa26`+DIAG2, live 07:34):** the earlier "which `PIN_PROBE` width rejects?" premise was WRONG — `pin_algo()` never reaches the probe sweep. `GetHeuristic status=0(SUCCESS) got=1 rs[0].state=0 ws0=0` per failing shape (`6144x2560`, `640x2560`; also `10240/12288 got=1`, while `2560/512 got=6..8` — non-monotonic in N): cublasLt returns exactly ONE algorithm for `Nx2560, T=512, ws<=32 MiB` and it is not split-K=1 → `found=false` → `p.ok=false` → the `:291` warning → every width runs plain `cublasGemmEx`, whose per-width heuristics pick different tiles/accumulation order for cold (`512n+rem`) vs cached (`rem`-only) chunk sequences → FP32 sums differ in low bits → near-tie greedy argmax flips. (The transient `ok-before=0` in the first DIAG was an `ok = ok && found` overwrite artifact + `p.tried` caching the first miss per `(type,N,K,ldy)`.)
- **Fix decision pending (Sol consult):** request >1 heuristic (`GetHeuristic` asked for 16 but got 1 — why? layout/ws/`CUBLASLT_MATMUL_PREF` tuning), or relax the `ws <= 32 MiB` cap / split-K filter, or accept the fallback and document the determinism regime. Any change needs the cold-vs-warm `run-fix-batt` A/B + the S6 determinism re-test.
- **Doc correction:** the `de11ced7`-era note "same-knob runs are deterministic (pair vs pair2 sha256)" holds **within** a cache regime, not **across** cold↔warm.
- **Evidence:** `STRESS-1215-results-2026-12-15.md` §2.3; `out/stress-s6*.out`; live warning capture 12-16.

## KI-4 — `stop` / `min_tokens` / `ignore_eos` ignored (LOW) — SPLIT VERDICT
- **`stop` = not-machinery:** the S12 arm (`req/req-stop.json`, `stop:["seven"]`) counted to 10 because the model emits the digit `7` — the literal stop string never appears in the text, so `StopMatcher` not firing + `finish_reason:"stop"` at EOS is correct OpenAI semantics. Re-proved live 12-16 on Strix 8097: `stop:["7"]` → `content:"1\n2\n3\n4\n5\n6\n"` (correct cut). The chat route feeds the same `req` dict into `svc.run` → `stop_strings(sampling)` (`service.py:1677`) as the raw route whose tests already prove hits (`test_raw_api :151-166`).
- **`min_tokens`/`ignore_eos` = real contract gap, FIXED `345771b0`:** zero hits for either key across `serve/`, `engine/process.py`, `docs/` — the engine has no minimum-length or EOS-suppression knob, so the keys were silently dropped (`req-mintok.json`: `min_tokens:64` → 27 tokens). `checked_sampling` now raises a named 400 (mirrors the existing `mirostat: not supported` policy); all OpenAI-family + raw routes pass this single gate. Live-verified: `HTTP=400 {"error":{"type":"invalid_request_error","message":"min_tokens: not supported ..."}}` (`temp/stress-1215/out/rb4-mintok.out`).

## KI-5 — `--vision off` decode penalty (MEDIUM, prior)
- 2,000-token tail plateau: `dynamic` 62.3 t/s vs `off` 26.6 t/s, identical hit/placement — a text-only request does no vision work either way. Full elimination table: ledger §"2,000-token re-measurement". Stress rule: pin `--vision dynamic` on all arms.

## KI-6 — `resume` history self-quote (LOW) — not-machinery
- Turn 2 on a "resumed" session quoted its OWN question as "your first message" (re-confirmed on `504901d1`, stress S9). **Root cause: no server defect.** OpenAI chat is stateless — the server maps `session_id` to KV slots (`process.py:461` `slot_owner`, `pick_slot`/`claim_slot`) but never stores the transcript; the S9 arm sent `messages=[turn2]` alone, and `prompt_tokens: 64` (identical to a fresh single-turn request) proves the model saw exactly one user message — quoting it as "your first" is literally correct.
- **Discriminator (12-16, Strix 8097):** ONE request with the full client history (turn1 → assistant reply → "What was my first message? Quote it exactly", `req/req-rb6-clienthist.json`, `prompt_tokens: 119`, fresh `session_id`) → reasoning names turn-1 and the content quotes it **verbatim**. Multi-turn history works whenever the client sends it — the standard OpenAI contract.
- **Evidence:** `out/stress-s9-resume-t{1,2}.out` (64-token tell), `out/rb6-clienthist.out`. Earlier "separate history-path ticket" framing retired.

## KI-7 — QSA `idx_pooled_stride=1536` (LOW)
- l=3 stride audit; round-7 reconciliation: never a Goal-2 condition. Own ticket, open.

## KI-8 — vision scratch dir deleted by temp cleaner → permanent lane death (MEDIUM)
- **Symptom:** `--vision dynamic`/`cpu`/`<N>` serve dies **permanently** with `FileNotFoundError: …\Temp\basalt-vision-<rand>\*.img` after Storage Sense / Disk Cleanup removes the dir mid-run; every later image request fails for the process's life. 183 leaked empty `basalt-vision-*` dirs observed.
- **Mechanism:** `self.dir` minted once (`_vision_dir`→`mkdtemp`, `serve/engine/vision.py:192`/`:668`); `pathlib.write_bytes` can't create a missing parent. The older tree's `_ensure_dir()` self-heal was dropped in the v0.7.1 refactor (0 hits for `_ensure_dir`/`is_dir()`/`.mkdir(`) → inherited from pristine `v0.7.1` (file byte-identical).
- **Fix:** branch `fix/vision-temp-dir-recreate` (`thestigma/adamant` PR #1, Draft): `86a49480` re-adds `_ensure_dir()` (re-mints through `_vision_dir(self._dir_exe)` to preserve the Low-integrity label; clears `cache`/`cache_bytes`/`videos`) at the two image-encode sites; `b97813c3` (second-pair-of-eyes review found the misses) covers `_encode_video`'s `.vid` write and both `encode()`/`encode_media()` `req-*.sve` combine writes (now under `self.lock` + `_ensure_dir()`). All six `self.dir` write sites verified; residual is_dir→write TOCTOU accepted (non-sticky).
- **Disposition:** pushed 12-16 (approval); finalize + merge once the rebase engine is stable (serve-layer only — no collision with sm_86 kernel work).

---
*Registry maintained by: rebase sessions. Update the Status column on fix; move to the Fixed list with the commit id. Suite health (12-16): `serve/tests` = 1877 ran, **10F+34E, 52 skipped — identical name-sets on `d89bcd4d` (pre-RB4) and `d293f0ee`** — pre-existing Windows-environment failures (tokenizer `ImportError`s, process/signal plumbing), `known-tooling`; `345771b0` adds zero regressions. GitHub Issues on `thestigma/adamant` can mirror these rows if/when issue-tracking is enabled on the fork — this file stays the source of truth (works offline, diffable, agent-readable).*
