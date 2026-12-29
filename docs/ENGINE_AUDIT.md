# Engine Audit: Inkling-2-Mini, Qwen3.5/3.8-27B, Qwen4-35B-A3B & Shared Serving (2026-12-20)

Read-only correctness and design review of the three non-Glimmer LLM engines (`ink_*`, `qw_*`, `q4_*`) and the shared serving/parking layer (`server.cpp`, `llm.h`, `models.json`) for 2× Tesla P100-PCIE-16GB (`sm_60`, 32 GiB VRAM, 15 GiB host RAM). No code changes were applied as part of this audit; items are documented here for future work.

---

## 1. Cross-Cutting Correctness & Serving Issues

### 1.1 32-bit unsigned P2P spin-flag wraparound (High — silent P2P race after ~6–16 h of active generation)
* **Files:**
  * Inkling: `src/ink_kernels.cuh:230,621`, `src/ink_spec.cuh:1048,1118,1867`, `src/ink_prefill.cuh:1197`
  * Qwen3.5/3.8: `src/qw_kernels.cuh:437`
  * Qwen4: `src/q4_engine.cu:123,134-137,329,344-348`
* **Cause:** All three engines compute `seq = (*base) * 1024u + idx + 1u` (where `*base` is monotonically incremented by `k_step_begin` and never reset) and spin on `while (v < seq)`. At `2^22 = 4,194,304` steps (roughly 6–16 hours of active generation on a long-lived daemon), `seq` wraps around `uint32_t` to `1` while the peer flag is `~0xFFFFFCxx`. Because `v < seq` evaluates false immediately, the consumer stops waiting for the peer and reads stale P2P buffers.
  * *(Note: `gl_*` is immune because it checks `!= seq` with `+1` per all-reduce, and `grid_barrier` in `src/ink_kernels.cuh:105` already uses signed modular comparison `(int)(*ctr - target) < 0`.)*
* **Fix:** Replace `while (v < seq)` with signed modular comparison `while ((int)(v - seq) < 0)`, or widen P2P flags and sequence counters to `uint64_t`.

### 1.2 `auto_save_cache()` ↔ `park_live()` strips restore points & bypasses pinned RAM pool (High — affects Qwen4 and any engine with `state_bytes() > 0`)
* **Files:** `src/server.cpp:607-656`, `src/server.cpp:800-830`, `src/server.cpp:864-891`
* **Cause:** `auto_save_cache()` calls `park_slot_to_disk()`, which inserts a disk-only `Parked` entry (`id = 0`, `file = rec-N.bin`, empty `pts`) and drops older strict-prefix records without extracting their endpoint state (`parked_state`) or harvesting `ck_` turn boundaries into `pts`. Later, when switching away, `park_live()` (`src/server.cpp:614`) sees `q.toks == c->toks && q.sk == c->sk` in `pk_` and returns early — so the sequence is never parked into the pinned RAM pool and loses all intermediate restore points.
* **Fix:** In `park_slot_to_disk()`, extract covered records' endpoint states and live `ck_` boundaries into `pts` (matching `park_live()`), and allow `park_live()` to promote and populate `pts` on an existing disk-only (`id == 0`) auto-saved record.

### 1.3 CUDA stream capture leaked on exception (Medium)
* **Files:** `src/ink_engine.cu:1775,1800,2061`, `src/qw_engine.cu:689-701`
* **Cause:** If an exception is thrown between `cudaStreamBeginCapture` and `cudaStreamEndCapture`, the stream remains stuck in capture mode. *(Already fixed with RAII/cleanup guards in `q4_engine.cu` and `gl_engine.cu`.)*
* **Fix:** Add an RAII capture guard or `try`/`catch` calling `cudaStreamEndCapture` on error.

### 1.4 Host RAM pool eviction thrashing on full-context 131k parked caches (Medium)
* **Files:** `models.json`, `src/server.cpp:751-758`
* **Cause:** `inkling-2-mini` and `qwen3.8-27b` still set `--park-mb 4096` (vs `2048` for `qwen4`/`glimmer`) on a 15 GiB host, and their full 131k parked records (`5.18 GiB` for Inkling, `4.66 GiB` for Qwen3.8) exceed the 4 GiB pool cap. When parking an oversized record, `server.cpp:751-758` evicts **every** smaller resident sequence from the pinned RAM pool to SSD before discovering the new record still exceeds `park_cap` and spilling it to disk anyway.
* **Fix:** Skip pool eviction and go straight to `park_checkpoint_file` whenever `park_record_bytes(pos) > park_cap`. Consider standardizing `--park-mb 2048` on 15 GiB RAM.

### 1.5 Minor API validation & lifecycle gaps (Low)
* `unpark_file()` lacks `pos <= 0 || pos > o.max_ctx` bounds checks in `src/ink_engine.cu:942` and `src/qw_engine.cu:1443`.
* `draft_topk()` lacks `pos`/`tok`/`k` validation in `src/qw_engine.cu:1518` and `src/q4_engine.cu:3021`.
* `~Impl()` in `src/ink_engine.cu:2080`, `src/qw_engine.cu:1474`, and `src/q4_engine.cu:561` does not release GPU or pinned host allocations (harmless at process exit, hazard if an engine is ever reloaded in-process).

---

## 2. Engine-Specific Correctness Findings

### 2.1 Qwen3.5 / 3.8-27B (`qw_*`)
1. **Pipelined prefill DMA data race in `ar_recv` (High):**
   * **Files:** `src/qw_engine.cu:1201-1213`, `src/qw_engine.cu:1300-1305`
   * **Cause:** `ar_recv` makes `s.st` wait on `p.ev_copy[h]` (the peer's copy into `s.R[h]`), **never on `s.ev_copy[h]`** (own outbound copy out of `s.P[h]`), and then immediately reuses/overwrites `s.P[h]` on `s.st` while `s.cp` may still be reading `s.P[h]` for the peer.
   * **Fix:** Add `cudaStreamWaitEvent(s.st, s.ev_copy[h], 0)`.
2. **In-forward `prefill(..., snap_pos, snap_slot)` does not save `ck_h[snap_slot]` (High):**
   * **Files:** `src/qw_engine.cu:1300-1312`, `src/qw_engine.cu:1510`
   * **Cause:** Taking a `turn_start` snapshot mid-prefill leaves `s.ck_h[snap_slot]` zero/stale. Restoring or auto-saving from `snap_slot` leaves `s.hlast` stale, corrupting MTP `eh_proj` and subsequent KV at `snap_pos`.
   * **Fix:** Snapshot `hlast` into `s.ck_h[snap_slot]` when capturing `snap_slot` during prefill.
3. **Multi-turn vision cache-hit error (Medium):**
   * **File:** `src/qw_engine.cu:1487-1492`
   * **Cause:** `bool pict = rpos != nullptr;` throws `"picture tokens without picture rows"` on cached text-only follow-up turns after reload when `img_rows == nullptr`. *(Already fixed in `src/q4_engine.cu:2900`.)*
4. **Pageable host buffers in `verify_fwd` (Medium — sync/perf):**
   * **Files:** `src/qw_engine.cu:1028`, `src/qw_engine.cu:1106-1114`
   * **Cause:** `vlog_host`, `vv`, and `vi` are pageable host allocations, causing `cudaMemcpyAsync` to block and serialize GPU 0 before GPU 1's D2H copy is launched.
5. **Minor:**
   * `k_vstage<3>` (`src/qw_vgemvh.cuh:115`) applies Q6_K's `e += 2` exponent shift to stock Q4_0 MTP weights, unnecessarily pushing small activations toward FP16 subnormals.
   * `reset()` misses `v_M = 0; rdelta = 0;`.

### 2.2 Qwen4-35B-A3B (`q4_*`)
1. **Stale `rposA` across cache/disk restores on picture prompts (High):**
   * **Files:** `src/q4_engine.cu:1698`, `src/q4_engine.cu:2436`, `src/q4_prefill.cuh:1010`
   * **Cause:** For partial 4-token pool alignment (`pos0 % 4 != 0`), `k_idx_pool_m` reads `rpos_all + 3 * 4 * b` for preceding tokens in the pool. Because `rposA` is not persisted in checkpoints/parked records, those entries are zero/stale after a restore.
2. **`Q4_F32GEMM=1` debug flag 4× OOB write in `hc_pre_m` (Medium — debug path only):**
   * **File:** `src/q4_engine.cu:2398-2404`
   * **Cause:** `hc_epi` ignores `!f32gemm`, causing `k_gemm`/`k_gemm2` to write `8192` columns into `2048`-wide `s.MIX`.
3. **Pipelined prefill `RB[b]` quarter overflow when `max_batch % 128 != 0` (Medium):**
   * **Files:** `src/q4_engine.cu:2337`, `src/q4_engine.cu:2555`
   * **Cause:** Safe at default `--batch 2560`, but overflows `RB[b]` if a user passes a custom `--batch` that is not a multiple of 128 (e.g., `--batch 1000`).
4. **Stale `snap_valid` across `reset()` / `restore_*()` (Medium):**
   * **Files:** `src/q4_engine.cu:1901`, `src/q4_engine.cu:2707,2722,2804,2853`
   * **Cause:** `snap_valid` is not cleared on reset/restore; if a previous speculative round errored and the next request hits 100% cache, `stbuf` can roll back to a previous conversation's state.
5. **Multi-chunk `h_ple_m` host-to-GPU copy race (Medium):**
   * **Files:** `src/q4_engine.cu:2629`, `src/q4_engine.cu:2906`
   * **Cause:** Chunk `i+1` overwrites `h_ple_m` without waiting for chunk `i`'s async H2D copy to complete (reachable on `<= 2 * batch` prefill tails in `src/server.cpp:294`).
6. **Minor:**
   * `draft_launch()` ignores `o.graphs == false`.
   * `shift_rows` is unguarded on exception in `prefill_layers_pipe`.
   * `VPM`/`VPL`/`VPO` can be null if `idx_nh == 0` with MTP enabled.
7. **Register spill audit (`cuobjdump --dump-resource-usage`):**
   * The four large `k_gq` spills (80–768 B) are **dead unreachable template instantiations** (0% runtime impact).
   * The **real hot spills** are:
     * `k_ar_post<true>`: 8 B spill (`__launch_bounds__(1024)` missing `, 1` on a 1-block grid; fixing this is worth ~0.8 t/s even when `steer == 0`).
     * `k_hc_norm`: 32 B spill.
     * `k_route_w`: 160 B spill in prefill `moe_routed` (fixable by switching to the existing zero-spill `k_route_t`).
     * `k_att_pf<8>`: 40 B spill.

### 2.3 Inkling-2-Mini (`ink_*`)
1. **`park_into()` double-copies drafter SWA rings (Medium — wasted memory/disk traffic):**
   * **File:** `src/ink_engine.cu:892-907`
   * **Cause:** Copies live drafter rings (~34.6 MiB total) into the destination buffer, then immediately overwrites the exact same offset with the checkpointed drafter rings.
2. **`k_mix_multi_v` oversubscribed `grid_barrier` (Medium — formally UB):**
   * **Files:** `src/ink_engine.cu:1555`, `src/ink_spec.cuh:625`
   * **Cause:** Launches 1,728 blocks on a 56-SM P100 (only 224 fit concurrently) while synchronizing via `grid_barrier(ctr, 9)` per `(m, layer)`. This relies on non-guaranteed GigaThread FIFO block launch order to avoid deadlock.
3. **`InkLlm::max_verify()` mismatch (Low):**
   * **Files:** `src/llm.h:61,90-118`
   * **Cause:** Inherits `17` instead of `16`; currently masked only because `SpecPolicy::ND_MAX == 15`.
4. **Minor & spills:**
   * Unused `blocks` variable and dead `M == 3/4` branches in `src/ink_engine.cu:1385-1396`.
   * Runtime `if (MT <= 2)` instead of `if constexpr` in `src/ink_spec.cuh:753`.
   * Register spills in `k_exp_dn_m` (MX8 `Wd[18]`) and `k_exp_gu_m<0,4>` (`PW=2, TG=4`).

---

## 3. Design Review: Throughput vs. Context Window Balance (2× P100)

| Model | Current `models.json` `--ctx` & VRAM | Reclaimable VRAM / Context Unlock | Top Throughput Optimizations (ranked by ROI on `sm_60`) |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** (`109 t/s` short, `87 t/s` @ 500k, `1592 t/s` prefill) | `262,144` (`~15.81 GiB/GPU`; only `~160–230 MiB` headroom during vision encode) | Alias disjoint prefill scratch (`PE/PK/PV/PG/PN` 280 MiB + `G4` 80 MiB + Attn/GDN vs MoE ≈ **`~580 MiB/GPU`**) + lazy `deep=1`/pruned spec graphs (**`~200–300 MiB/GPU`**) → **`~0.8 GiB/GPU` free**: unlocks **384k–512k** on Q4_K_M, or fits **UD-Q4_K_XL @ 256k + MTP + vision**. | 1. **Exact GPU top-K (`k_gl_topk_rows` port, `vocab=248k`):** **+10–15%** sampled decode, **+15–25%** sampled verify.<br>2. **`HFMA2` + `ex2.approx` in `k_idx_score_t<4>` & `k_att_pf<8>`:** **+10–18%** prefill @ 128k–256k (`k_idx_score_t` is O(L²) at 12.5% occupancy).<br>3. **`k_ar_post<true>` `__launch_bounds__(1024, 1)`** (+0.8 t/s free) + `k_hc_norm`/`k_route_t` spills.<br>4. Decode `k_idx_score` `uint4`+`HFMA2` (+5–9% @ 500k). *(Decode `k_att<8>` is <1% ROI due to the 2,051-token sparse cap.)* |
| **Qwen3.8-27B** (`29.3 t/s` plain, `46–74 t/s` MTP, `328 t/s` prefill) | `131,072` (`0.67 GiB` free stock / `1.5 GiB` abliterated; 8-bit KV = `18.5 KB/tok/GPU`) | Replace `~1,226 cudaMalloc`s/GPU with a slab arena + alias prefill scratch → **`~1.1–1.2 GiB/GPU` reclaimed**: unlocks **`~185k–196k`** stock / **`~235k–244k`** abliterated (or safe vision + `--batch 2048` at 131k). | 1. **Tiled `ex2`/HFMA2 shared-KV Flash-Decoding (`k_gl_att_fast` style):** fixes 128k slowdown (**+35–45%** decode @ 128k, **~2×** verify @ 128k; `k_att<6>` currently uses fixed `nsplit=32`, scalar `expf`, and re-reads 2.3 GB KV 5–8× during verify).<br>2. **GPU top-K + CUDA-graphed `verify_fwd`/`mtp_step` + FP16 AR:** **+20–25%** sampled spec decode.<br>3. **Restore points** (port `state_bytes` from `q4`, `149.7 MiB` blob) for agent TTFT.<br>4. **Prefill `k_gdn_scan_w` (from `q4`) + GQA-shared `HFMA2` `k_fattn`:** **+30–60%** prefill @ 32k–128k. |
| **Inkling-2-Mini** (`89.5 t/s` plain, `164–182 t/s` edits, `1088 t/s` prefill) | `131,072` (`~14.43 GiB/GPU` incl. 4 ckpts; FP16 global KV = `20 KB/tok/GPU`) | **8-bit Global KV** (`20 → 10.625 KB/tok/GPU`, −47%) + fixing wasted `b.blocks` 16→8 slots (`+144 MiB/GPU`) → unlocks **`--ctx 262144`** with DSpark + vision (~`14.6 GiB/GPU`) and halves parked cache size (`5.18 → 2.84 GiB`). | 1. **Exact GPU top-K (`vocab=200k`):** **+15–25%** sampled decode, **+30–50%** sampled verify.<br>2. **8-bit Global KV + tiled `ex2`/HFMA2 attention** (also eliminates `k_attn_m<8>` 32,864 B smem 1-block/SM cliff): **2–3.5×** faster long-context decode/verify attention.<br>3. **`draft_topk` + DSpark `probe_nd=7`:** boosts sampled spec acceptance.<br>4. **`NV4P` (`E2M1 = FP16 * 2^-14`) for 20/24 SF4 expert layers** (0 neg/NaN scales): **+25–40%** verify SF4 experts & fixes `k_exp_gu_m` spills.<br>5. **FP16 P2P AR in prefill** (+5–10% prefill; keep FP32 `st.global.v4` for M=1). |

---

## 4. Suggested Execution Order (When Acted On)

1. **Tier 1 — Correctness & stability pass (all engines + `server.cpp`):**
   * 32-bit P2P spin-flag wraparound fix (`ink_*`, `qw_*`, `q4_*`).
   * `auto_save_cache` ↔ `park_live` restore-point preservation + skip pool eviction when `park_record_bytes(pos) > park_cap` (`server.cpp`).
   * Qwen3.8 `ar_recv` DMA wait, `ck_h[snap_slot]` capture, and M-RoPE `rpos` guard; Qwen4 `rposA` restore, `snap_valid` reset, `h_ple_m` sync, `Q4_F32GEMM=1` fix, and `k_ar_post<true>` launch bounds; Inkling `park_into` double-copy removal, `k_mix_multi_v` barrier fix, and stream-capture guards.
2. **Tier 2 — Highest-ROI throughput & VRAM upgrades:**
   * Port Glimmer's exact single-kernel GPU top-K (`k_gl_topk_rows`) to Qwen4, Qwen3.8, and Inkling.
   * Alias Qwen4's disjoint prefill scratch (`+~580 MiB/GPU` headroom for vision safety, 384k–512k Q4_K_M, or 256k UD-Q4_K_XL).
   * Qwen4 prefill `HFMA2` + `ex2.approx` in `k_idx_score_t<4>` / `k_att_pf<8>` and `k_route_t` swap.
3. **Tier 3 — Deep long-context upgrades for legacy engines (as needed):**
   * Port tiled `ex2`/HFMA2 Flash-Decoding and restore points to Qwen3.8.
   * 8-bit Global KV + tiled `ex2`/HFMA2 attention (unlocking 256k ctx) and `NV4P` verify experts on Inkling.
