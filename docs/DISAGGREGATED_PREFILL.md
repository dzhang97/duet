# Disaggregated Prefill for Muse Glimmer 1.5 (RTX 3070 Ti → 2× Tesla P100)

Engineering design and revised binary wire contract (`KV15`) for offloading cold, long-context **Muse Glimmer 1.5 (30B, `NVFP4`)** prefills to a remote **RTX 3070 Ti (8 GB, `sm_86`)** worker while keeping **2× Tesla P100-PCIE-16GB (`sm_60`, 32 GiB HBM2)** dedicated to 1M-context decode, DFlash-2 speculative decoding, and the 100 GiB SSD prefix cache.

---

## 1. Hardware Physics & Performance Expectations

### Why Disaggregated Prefill Fits This Setup
Decode and prefill are bounded by opposite hardware limits:
* **2× Tesla P100 (`sm_60`, 2016):** `1,464 GB/s` combined HBM2 bandwidth (competitive with modern GPUs on decode: `47 t/s` plain, `55–83 t/s` DFlash-2, `171 t/s` wide lookup), **no Tensor Cores**, `~34–37 TFLOPS` combined FP16 `HFMA2` peak (`~20 TFLOPS` sustained under 150 W cap → **`315–345 t/s`** prefill at `~58 GFLOPs/tok`).
* **1× RTX 3070 Ti (`GA104`, `sm_86`, 48 SMs, 192 Tensor Cores, ~1.77 GHz, 8 GB GDDR6X):**

| RTX 3070 Ti Mode (`W4A16`: NVFP4 weights dequantized to FP16 on the fly) | Peak Tensor Compute | Theoretical Ceiling (`58 GFLOPs/tok`) | Realistic Sustained Prefill |
| --- | --- | --- | --- |
| Stock GeForce — FP16/BF16 w/ **FP32 accum** *(NVIDIA 1/2-rate limiter)* | `43.5 TFLOPS` | `750 t/s` | `~550–650 t/s` (~1.8× P100) |
| Stock GeForce — FP16 w/ **FP16 accum** *(requires scaling/periodic FP32 flush)* | `87.0 TFLOPS` | `1,500 t/s` | **`~1,000–1,200 t/s`** (~3× P100) |
| **Unlocked** (`gpu-unlock` / `nvdriver`) — FP16/BF16 w/ **FP32 accum** *(recommended)* | **`87.0 TFLOPS`** | `1,500 t/s` | **`~1,000–1,200 t/s`** (~3× P100) |

* **Why not faster than `~1,000–1,200 t/s`?**
  * `174 TFLOPS` on GA104 requires 2:4 structured sparsity (dense Glimmer 1.5 does not have it).
  * Ampere (`sm_86`) has **no native FP4 or FP8 Tensor Cores** (FP4 TC arrived on Blackwell `sm_120`). `NVFP4` (`E2M1` + per-16-element `UE4M3` micro-scales) cuts VRAM/PCIe weight size ~3.5× (`15.74 GiB` vs `~58 GiB`), but prefill compute runs as **`W4A16`** on the `87 TFLOPS` FP16 Tensor Cores.
  * Unlocking the consumer FP32-accumulate limiter (`gpu-unlock` / `nvdriver`) restores the full `87 TFLOPS` workstation rate **with exact FP32 accumulation** — avoiding FP16 overflow on Glimmer's `K = 19,968` SwiGLU `ffn_down` projections while preserving exact numerical parity with `duet`.

### 8 GB VRAM & Zero-RAM Desktop Constraint: Depth-First Streaming Required
The 52 transformer layers of `Muse-Glimmer-1.5-30B-NVFP4.gguf` total **`14.15 GB` (`13.18 GiB`)** (`~272 MB` / `260 MiB` per layer; `token_embd` is `1.34 GiB` sparse-read on CPU; `lm_head` is unused in v1) — nearly **2× larger than the 3070 Ti's 8 GB VRAM**, and too large to hold permanently in desktop RAM. Standard partial CPU/GPU offload (e.g. `llama.cpp` putting ~22 layers on GPU + ~30 on CPU) will be **slower** than 2× P100 (`~80–150 t/s`).

To keep **both idle VRAM (`0 MiB`) and idle RAM (`~0 MiB`)** free on the desktop while still hitting `~1,000–1,200 t/s`, the 3070 Ti worker **must use depth-first (layer-by-layer) streaming** with double-buffered async I/O (`O_DIRECT` / `POSIX_FADV_DONTNEED` or `FILE_FLAG_NO_BUFFERING` on Windows so reading the GGUF never evicts desktop/game page cache):
* **Depth-first (layer-by-layer) execution (mandatory for SSD streaming):**
  * Hold **2 layers (`~520 MiB`)** in a pinned host staging buffer and **2 layers (`~520 MiB`)** in VRAM: while the 3070 Ti computes all `P = N - 2048` prompt tokens through layer `l` (in `M = 2048` micro-batches), an async I/O thread reads layer `l + 1` (`272 MB`) from disk directly into the alternate pinned buffer and DMAs it to VRAM.
  * Keep the hidden-state buffer `[P, 6656]` FP16 in transient host RAM (`13.3 KB/tok`: `~400 MiB` @ 32k, `~800 MiB` @ 64k, `~1.3 GiB` @ 100k), freed immediately after `DRAIN_DONE`. Total active host RAM: **`~1–2 GiB`** (and **`~0 MiB` when idle**).
  * **Why depth-first is critical for SATA SSD:** It reads the `14.15 GB` weights from disk **only ONCE per prompt**, whereas token-chunked execution would re-read `14.15 GB` for every `2048`-token chunk (`28 s` per 2k tokens = `72 t/s`, 5× slower than P100!).
* **Disk-read overlap math (NVMe SSD `~3.5 GB/s` target; PCIe 4.0 NVMe `~5–7 GB/s`):**
  * **NVMe SSD (`~3.5 GB/s` sequential):** `272 MB / 3,500 MB/s =` **`0.078 s/layer`** (`4.0 s` total for all 52 layers; `~2.8 s` on PCIe 4.0 NVMe at `5 GB/s`).
  * **3070 Ti compute per layer (`1,000 t/s` across 52 layers):** `P / 52,000` seconds/layer.
  * Because disk read overlaps GPU compute: $T_{\text{layer}} = \max(0.078\text{ s},\; P / 52{,}000)$.
  * **Result:** Once **`P ≥ ~4,050` tokens (`N ≥ ~6,100`)**, **cold NVMe SSD streaming is 100% hidden behind 3070 Ti compute (`0%` performance penalty vs keeping the 14 GB model in RAM!)**. *(On a slower SATA III SSD at `500 MB/s`, the read floor is `28.3 s` / `0.544 s/layer`, hidden only for `N ≥ ~30k`.)*

### RTX 3070 Ti VRAM Footprint (Only `~1.5–1.9 GiB` Active, `0 MiB` Idle)

Because only **2 layers of weights** (`~260 MiB/layer` in `NVFP4`: `483.9M params × 4.5 bpw`) and **1 layer of KV** are resident at a time — while `token_embd` (`1.34 GiB`) stays in host RAM (CPU gather of `[M, 6656]` takes ~1 ms) and `lm_head` is never loaded in v1 — total VRAM usage on the 8 GB 3070 Ti is very small:

| Component (`M = 2048`, Depth-First) | VRAM Usage | Notes |
| --- | --- | --- |
| CUDA context + cuBLAS handle & workspace | `~350 MiB` | Released when idle (`0 MiB` idle) |
| 2× `NVFP4` layers (active + async prefetch) | `~520 MiB` | `2 × 260 MiB` (`483.9M params/layer`) |
| FP16 dequant weight scratch (cuBLAS path) | `~255–510 MiB` | `1–2 × (19968 × 6656 × 2 B)`; `~0 MiB` with fused dequant GEMM |
| `M = 2048` activations & FFN scratch | `~300 MiB` | `resid`, `norm_x`, `Q/K/V/gate`, `ffn_gate/up` (`+300 MiB` at `M = 4096`) |
| 1 active layer KV buffer | `~4–256 MiB` | `4.2 MiB` for SWA layer; `100 MiB` @ 100k / `256 MiB` @ 256k for Global layer |
| **Total Active Prefill Footprint** | **`~1.5–1.9 GiB`** | **`~1.3–1.6 GiB`** with fused NVFP4→FP16 GEMM |

---

### Desktop / Gaming Coexistence & Admission Control

Since the RTX 3070 Ti lives in an interactive desktop PC that is also used for gaming:
1. **Zero-VRAM & Zero-RAM idle policy:** While idle, the worker holds **`0 MiB` of GPU VRAM** (releasing CUDA buffers/context after a short grace period, e.g. `15–30 s`) and **`~0 MiB` of resident model RAM** (streaming layers on demand with `O_DIRECT` / `POSIX_FADV_DONTNEED` or `FILE_FLAG_NO_BUFFERING`, allocating only `~1–2 GiB` transient RAM during a job and freeing it immediately on completion). So games and desktop apps keep all 8 GB VRAM and full system RAM.
2. **Pre-admission VRAM & gaming guard (runs before any GPU allocation on `PREFILL_REQ`):**
   * Query NVML (`nvmlDeviceGetMemoryInfo`, without even creating a CUDA context if currently idle!).
   * Reject immediately (`< 10 ms`) with `ABORT` (`reason = 7: VRAM_INSUFFICIENT`) unless:
     $$\text{free\_vram} \ge \text{required\_vram}(M, N) + \text{safety\_margin}$$
     (default threshold: **`≥ 2.5 GiB` free** for `M = 2048` up to `128k` ctx, **`≥ 3.0 GiB` free** for `> 128k` ctx; configurable via `--min-free-mb`).
   * **Yield to active games (`--yield-to-graphics`, on by default):** Also check `nvmlDeviceGetGraphicsRunningProcesses` (or non-desktop graphics PIDs / GPU utilization > `30%`). Even if a lighter game uses only 3 GB VRAM (`5 GB` free), the worker rejects with `ABORT` (`reason = 8: WORKER_BUSY_GAMING`) so background LLM prefills never cause frame-time spikes or stutters during gaming.
3. **Mid-prefill OOM safety:** If any CUDA allocation fails mid-job (e.g., a game launches right after admission), immediately release all GPU allocations and emit `ABORT` (`reason = 7: VRAM_INSUFFICIENT`).

### Network Bandwidth Check (1 Gbps Ethernet Is Plenty)
Muse Glimmer 1.5's 3:1 SWA/Global architecture (only **13 global layers**, **2 KV heads**, **`head_dim = 128`**) makes wire KV tiny:
* **13 Global layers in `FP16` (`dtype = 0`):** `13 × 2 (K,V) × 2 heads × 128 × 2 B =` **`13,312 B/tok`** → **`~8,600 t/s`** over 1 Gbps (`~115 MB/s` usable TCP).
* **13 Global layers in `GL_Q8_PLANAR` (`dtype = 4`):** `13 × 2 heads × 272 B =` **`7,072 B/tok`** → **`~16,200 t/s`** over 1 Gbps.
* Even over 1 Gbps Ethernet, pipelined KV egress has **8×–16× bandwidth headroom** over a `1,000 t/s` 3070 Ti worker.

---

## 2. Recommended v1 Split: The `2048`-Token P100 Tail Trick

### Why DFlash-2 & SWA Matter During Prefill
Muse Glimmer 1.5 has:
1. **39 target SWA layers** (`window = 2048`, `2` KV heads, FP16 → `81.8 MB` for 2048 tokens) — **cannot be omitted**, or 39/52 layers have zero context on decode token 0.
2. **5 DFlash-2 speculative drafter SWA layers** (`window = 2048`, `8` KV heads, FP16 → `41.9 MB` for 2048 tokens), conditioned on **5 intermediate target hidden states** (`dflash.target_layers`: `5 × 6656 → fc.weight → 6656`) captured during the target forward pass (which cannot be reconstructed from target KV afterward).
3. **Final-token logits** (token `N - 1`, `202,048` vocab or `6656`-dim final hidden state) needed to sample the first output token.

### How the `2048`-Token P100 Tail Eliminates All Three From the Wire
Because **all 39 target SWA layers and all 5 DFlash-2 layers have a strict `2048`-token sliding window** (zero global layers):
1. **RTX 3070 Ti prefills `prompt[0 .. N - 2048)`** and streams **only the 13 global layers' KV** over TCP.
2. **2× Tesla P100s prefill the final `2048` tokens `prompt[N - 2048 .. N)` locally** (`~6.1 s`, one single prefill chunk), attending over the ingested `[0, N - 2048)` global KV.

This single split means:
* **Zero SWA layers transferred** (`81.8 MB` saved; P100 populates all 39 SWA rings natively).
* **Zero DFlash-2 weights or taps on the 3070 Ti** (`41.9 MB` saved; P100 runs `df_inject` natively on the trailing 2048 tokens).
* **Zero `lm_head` / final-hidden transfer** (P100 produces exact token `N - 1` logits locally).
* The wire protocol stays **global-layers-only** for v1 (optional v2 flags below allow full-remote `N` transfer later to save ~4.5 s on `2k–16k` prompts).

---

## 3. Cutover & Routing Policy (When to Offload vs Run Locally)

Assuming `~1,000 t/s` on unlocked 3070 Ti vs `~330 t/s` on 2× P100:

### Cold Prefill (`cached = 0`)

| Prompt Length (`N`) | Local 2× P100 | 3070 Ti (Cold NVMe `3.5 GB/s`, `0` idle RAM) + `2k` P100 Tail | 3070 Ti Full *(v2)* | Speedup (`v1` NVMe) |
| --- | --- | --- | --- | --- |
| **4k** | `12.4 s` | `~10.6 s` *(4.0 s NVMe floor + 6.1 s tail)* | `~6.0 s` | `1.2×` *(marginal)* |
| **6k** | `18.5 s` | **`~10.6 s`** *(compute hides NVMe 100%!)* | `~6.0 s` | **1.7×** |
| **8k** | `25 s` | **`~12.7 s`** *(0% NVMe penalty)* | `~9.5 s` | **2.0×** |
| **16k** | `52 s` | **`~21 s`** *(0% NVMe penalty)* | `~18 s` | **2.5×** |
| **32k** | `104 s` | **`~37 s`** *(0% NVMe penalty)* | `~33 s` | **2.8×** |
| **64k** | `3.6 min` (`215 s`) | **`1.2 min` (`71 s`)** *(0% NVMe penalty)* | `1.1 min` (`66 s`) | **3.0×** |
| **128k** | `7.7 min` (`460 s`) | **`2.4 min` (`142 s`)** *(0% NVMe penalty)* | `2.3 min` (`137 s`) | **3.2×** |

* **Practical cold cutover (v1 `2k`-tail, zero-RAM NVMe target):** **`N ≥ 6,144` tokens** (`~1.7×` at 6k, `2.0×` at 8k, `2.5×` at 16k, `3.0×+` at 64k+; can lower to `4,096` on PCIe 4.0 NVMe `≥ 5 GB/s`).

### Partially Cached Prompt (`C` tokens cached on P100, `Δ = N - C` new tokens)
Because the 3070 Ti starts cold from token `0` (no copy of P100's 100 GiB SSD prefix cache), offload to 3070 Ti **only** when cold remote prefill beats incremental local P100 prefill:

$$\frac{\Delta}{330} > 6.8 + \max\!\left(4.0,\; \frac{N - 2048}{1000}\right)$$
* **Default NVMe routing rule:** Offload when **`Δ ≥ 4,096`** and **`Δ > 0.33 * N + 1,600`** (and `N ≥ 6,144`).
* **High cache hit (`> 60%` cached):** Always keep local on P100 (normal multi-turn chat).
* **Vision turns (`<|patch|>` tokens present):** Keep local on P100 in v1 (avoids transferring `mmproj` or `[n_patches, 6656]` embeddings).
* **Fast fail-open fallback on the Decode side (`duet-server`):**
  * **TCP connect timeout:** **`200 ms`** (if the desktop is asleep, powered off, or the worker daemon isn't running, P100 starts local prefill in `≤ 0.2 s`).
  * **`SESSION_INIT` admission timeout:** **`500 ms`** (worker responds with `SESSION_INIT` or `ABORT` in `< 10 ms` via NVML without blocking on CUDA init).
  * **Mid-stream stall watchdog:** **`5 s`** (if no `KV_SLICE` / `LAYER_DONE` / `PING` arrives, abort remote session and switch to local P100 prefill).
  * **Cooldown backoff:** After a connect failure, `VRAM_INSUFFICIENT`, or `WORKER_BUSY_GAMING` rejection, skip remote prefill attempts for **`30 s`** (avoiding repeated probe latency on consecutive turns while the user is gaming), then re-probe cleanly on the next qualifying prompt.
  * **Clean state recovery:** On *any* rejection, disconnect, CRC mismatch, or mid-stream `ABORT`, `duet-server` discards any partially ingested slices, resets the KV position to the local cached prefix `C`, and completes the prefill seamlessly on the 2× P100s with zero client-visible error.

---

## 4. Exact Model & KV Parity Specification (3070 Ti Worker Must Match `duet`)

Both nodes **must load the exact same `Muse-Glimmer-1.5-30B-NVFP4.gguf`** weights (mixing `Q4_K_M` with `NVFP4` shifts KV distributions and degrades both KLD and DFlash-2 acceptance).

Key architectural details from [gl_engine.cu](../src/gl_engine.cu) and [gl_kernels.cuh](../src/gl_kernels.cuh) that the 3070 Ti worker must replicate identically:
* **Dimensions:** `n_layer = 52`, `D = 6656`, `F = 19968`, `nqh = 32`, `nkv = 2`, `hd = 128`, `vocab = 202048`.
* **Layer pattern (`is_swa`):** 39 SWA layers interleaved 3:1 with 13 Global NoPE layers:
  * Global layers (`is_swa == 0`): **`l ∈ {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51}`**
  * `global_layer_mask` (`uint64_t`): **`0x0008888888888888ULL`** (bits `3, 7, ..., 51` set; always cross-check against `muse-glimmer.attention.sliding_window_pattern` from GGUF metadata).
* **Norms & activations:**
  * Embedding RMSNorm (`embd_norm`) with `eps = 1e-5` (`muse-glimmer.attention.layer_norm_rms_epsilon`).
  * Pre-norm (`attn_norm`, `ffn_norm`, `eps = 1e-5`) + **post-norm** (`attn_post_norm`, `ffn_post_norm`, `post_norm_eps = 1e-8`).
  * **QK-norm (`q_norm`, `k_norm`, `eps = 1e-5`):** **Global K stored in KV is *post-`k_norm`*** (and **NoPE** — no RoPE on global layers!).
  * **SWA layers (`window = 2048`):** Apply `q_norm` / `k_norm` (`eps = 1e-5`), then **NORM (interleaved pairs `2i, 2i+1`) RoPE** with `rope_base = 500000.0` (`muse-glimmer.rope.freq_base`).
  * **Attention output gate:** `O = (attn_out * sigmoid(gate)) @ W_o`.
  * **FFN:** SwiGLU (`SiLU(gate) * up @ W_down`).
* **P100 Tensor-Parallel Head Split:**
  * **KV Head `0`** lives on **P100 GPU 0** (`g[0].glob_kq/ks/vq/vs`).
  * **KV Head `1`** lives on **P100 GPU 1** (`g[1].glob_kq/ks/vq/vs`).
* **Exact `duet` Global KV Quantization (`GL_Q8_PLANAR`, per 32-dim group, `4` groups per `hd = 128`):**
  ```cpp
  // For each token pos, head h in {0, 1}, group g in {0..3} (dims 32*g .. 32*g+31):
  float amax = max_{i in group} fabsf(val[i]);
  float sc   = amax > 0.f ? amax / 127.f : 0.f;
  float isc  = sc > 0.f ? 1.f / sc : 0.f;
  int8_t q[i] = clamp(lrintf(val[i] * isc), -127, 127);
  __half scale[g] = __float2half_rn(sc);
  // Per-token, per-head, per-layer bytes = 128 (K_q) + 8 (K_s) + 128 (V_q) + 8 (V_s) = 272 bytes.
  ```

---

## 5. KV Wire Contract (`KV15` v1 — Revised for `duet`)

Minimal binary framing protocol over a persistent TCP connection between the **Decode/Router node (2× P100, `duet-server`)** and the **Prefill worker (RTX 3070 Ti)**.

### Design Goals
* **Pipelined egress:** Emit each completed global-layer KV slice immediately without waiting for full prompt completion.
* **Zero-copy-friendly headers:** Fixed **48-byte** little-endian header (`<`), 8-byte aligned, followed immediately by `payload_len` bytes.
* **Bounded-RAM backpressure:** Explicit `ACK_CREDITS` flow control so the 3070 Ti never overruns the P100 host's 16 GB RAM staging ring; explicit `DRAIN_DONE` barrier before P100 starts its `2048`-token tail prefill and decode.

### Message Types (`msg_type : uint8`)

| Value | Name | Direction | Purpose |
| :--- | :--- | :--- | :--- |
| `0x01` | `SESSION_INIT` | Prefill → Decode | Worker accepts job, confirms `model_fingerprint`, topology (`52` layers, `0x0008888888888888`), `prefill_tokens` |
| `0x02` | `KV_SLICE` | Prefill → Decode | One contiguous KV slice for a single `layer_idx` and `[token_start, token_end)` |
| `0x03` | `LAYER_DONE` | Prefill → Decode | Marks all slices for `layer_idx` emitted (telemetry / ordering hint; `payload_len = 0`) |
| `0x04` | `DRAIN_DONE` | Prefill → Decode | Final prefill barrier (`flags \|= 0x04`); `payload_len = 0` in v1 (`2k`-tail mode), or `6656 × FP16` final hidden state in v2 |
| `0x05` | `ACK_CREDITS` | Decode → Prefill | Flow-control ACK (`seq_no = acked_seq`, `credit_delta = newly freed staging bytes`; `payload_len = 0`) |
| `0x06` | `ABORT` | Either | Cancel session (`flags` carries reason code; `payload_len = 0` or UTF-8 error message) |
| `0x07` | `PING` / `PONG` | Either | Keepalive / RTT check (`flags` bit0: `0 = PING`, `1 = PONG`; `payload_len = 0`) |
| `0x08` | `PREFILL_REQ` | Decode → Prefill | Job trigger carrying `model_fingerprint`, `prefill_tokens` (`N - 2048` in v1), `initial_credits`, and `int32_t token_ids[prefill_tokens]` |

### Wire Frame Header (48 bytes, Little-Endian)

```text
Offset  Size  Type      Field           Notes
0       4     uint32    magic           0x4B563135 ("KV15")
4       1     uint8     version         0x01
5       1     uint8     msg_type        See table above (0x01..0x08)
6       2     uint16    flags           bit0: is_global_attn (1=global, 0=SWA)
                                        bit1: compressed (0=none; reserved)
                                        bit2: final_slice_in_session (set on DRAIN_DONE)
                                        bit3: is_dflash (0=target, 1=DFlash-2; v2 only)
                                        bit4: has_final_hidden (v2 DRAIN_DONE payload)
8       8     uint64    session_id      Unique prefill job ID (chosen by Decode in PREFILL_REQ)
16      4     uint32    seq_no          Monotonic per-session frame counter (for ACK_CREDITS: acked_seq)
20      2     uint16    layer_idx       0..51 for target (0..4 when flags bit3=1)
22      1     uint8     dtype           0=FP16 (recommended v1), 1=BF16, 4=GL_Q8_PLANAR
23      1     uint8     kv_layout       0=HEAD_SPLIT_K_THEN_V (GPU0 head0, then GPU1 head1)
                                        1=TOKEN_MAJOR_K_THEN_V ([T, nkv, hd] K then [T, nkv, hd] V)
24      4     uint32    token_start     Inclusive start token index in prompt
28      4     uint32    token_end       Exclusive end token index in prompt
32      4     uint32    payload_len     Byte length immediately following header
36      4     uint32    crc32c          Castagnoli CRC32C over header (crc32c=0) + payload, or 0 if disabled
40      8     uint64    credit_delta    For ACK_CREDITS & PREFILL_REQ: staging bytes granted; else 0
```

### Fixed Payload Layouts (All 8-Byte Aligned)

1. **`PREFILL_REQ` (`0x08`, Decode → Prefill, `payload_len = 24 + 4 * prefill_tokens`):**
   ```text
   Offset  Size  Type       Field
   0       8     uint64     model_fingerprint  Deterministic FNV-1a 64-bit of little-endian uint64(file_size) + first min(file_size, 65536) GGUF bytes (mtime-independent; must match worker)
   8       4     uint32     total_tokens       Full prompt length N
   12      4     uint32     prefill_tokens     Tokens worker must prefill (N - 2048 in v1; N in v2)
   16      4     uint32     preferred_dtype    0=FP16 or 4=GL_Q8_PLANAR
   20      4     uint32     req_flags          bit0: global_only (1 in v1), bit1: include_dflash (v2)
   24      4*P   int32[]    token_ids          Exact tokenized prompt[0 .. prefill_tokens)
   ```
   *(Header `credit_delta` carries Decode's initial staging ring budget, e.g., `64 MiB`.)*

2. **`SESSION_INIT` (`0x01`, Prefill → Decode, `payload_len = 32` — fixes 18B misalignment):**
   ```text
   Offset  Size  Type       Field
   0       8     uint64     global_layer_mask  0x0008888888888888ULL for Muse Glimmer 1.5
   8       8     uint64     model_fingerprint  Worker's loaded GGUF fingerprint (Decode aborts on mismatch)
   16      4     uint32     total_tokens       Echoed full prompt length N
   20      4     uint32     prefill_tokens     Echoed tokens to be streamed
   24      4     uint32     max_inflight_bytes Worker's cap (min of worker limit and Decode's initial credit_delta)
   28      2     uint16     num_layers         52
   30      2     uint16     swa_window         2048
   ```

3. **`KV_SLICE` (`0x02`, Prefill → Decode):**
   Let `T = token_end - token_start` (e.g., `T = 2048` or `4096` tokens per slice).
   * **Recommended v1: `dtype = 0 (FP16)`, `kv_layout = 0 (HEAD_SPLIT_K_THEN_V)`:**
     * Layout: `[K_head0 (T × 128 × 2 B)] [V_head0 (T × 128 × 2 B)] [K_head1 (T × 128 × 2 B)] [V_head1 (T × 128 × 2 B)]`
     * Total bytes: `T × 1024` bytes (`2.0 MiB` per `T = 2048` slice).
     * **Why `HEAD_SPLIT_K_THEN_V` + `FP16`:** Decode directly DMAs the first half (`head 0`) to P100 GPU 0 and the second half (`head 1`) to P100 GPU 1 in parallel, and runs `gl_engine`'s existing `int8 + half[4]` quantize kernel on-GPU — guaranteeing bit-identical KV quantization with zero host transpose.
   * **Optional compact mode: `dtype = 4 (GL_Q8_PLANAR)`, `kv_layout = 0`:**
     * Layout per head `h ∈ {0, 1}`: `[K_q: int8[T × 128]] [K_s: half[T × 4]] [V_q: int8[T × 128]] [V_s: half[T × 4]]` (`T × 272 B/head`, `T × 544 B` total → `1.06 MiB` per `T = 2048` slice).
     * Allows **zero-kernel direct H2D `cudaMemcpyAsync`** straight into `g[0].glob_kq/ks/vq/vs` and `g[1].glob_kq/ks/vq/vs`!

4. **`ACK_CREDITS` (`0x05`, Decode → Prefill, `payload_len = 0`):**
   * `seq_no` = last ingested `KV_SLICE` sequence number (or `DRAIN_DONE` seq for the final commit ACK).
   * `credit_delta` = staging bytes freed after H2D copy completes (returning credit to the worker's window).

5. **`ABORT` (`0x06`, Either):**
   * `flags` reason codes: `1 = CLIENT_DISCONNECTED`, `2 = MODEL_MISMATCH`, `3 = CRC_ERROR`, `4 = WORKER_OOM_OR_ERROR`, `5 = TIMEOUT`, `6 = SHUTTING_DOWN`, `7 = VRAM_INSUFFICIENT`, `8 = WORKER_BUSY_GAMING`.

### Pipelining, Flow Control & Socket Hygiene
* **Windowed send:** Prefill tracks `inflight_bytes`. Before sending a `KV_SLICE` of `payload_len` bytes, it requires `inflight_bytes + payload_len <= peer_credits`. Recommended Decode staging ring: **`64 MiB` pinned host memory** (`32 MiB` per GPU — tiny on 16 GB host RAM, enough to keep a 1 Gbps link 100% saturated even during brief P100 stalls).
* **Out-of-order / multi-stream safe:** Decode writes each slice directly to GPU VRAM offsets derived from `(layer_idx, token_start, token_end)`, never relying on arrival order.
* **Tail drain:** After flushing the last `KV_SLICE` of layer 51, Prefill sends `DRAIN_DONE` (`flags |= 0x04`). Decode synchronizes both P100 ingest streams, replies with final `ACK_CREDITS`, and immediately runs local P100 prefill on `prompt[prefill_tokens .. N)`.
* **TCP hygiene:** Set `TCP_NODELAY` on the socket, `SO_RCVBUF`/`SO_SNDBUF` ≥ `4 MiB`, `TCP_KEEPALIVE` + `TCP_USER_TIMEOUT = 15s`, and coalesce each 48-byte header + payload with `writev()` to avoid Nagle/fragmentation stalls.

---

## 6. Recommended Implementation Order

1. **Phase 1 — Standalone RTX 3070 Ti Layer-Streaming NVFP4 Prefill Engine (`gl_prefill_worker`):**
   * Implement double-buffered layer-by-layer NVFP4 → FP16 `W4A16` prefill on `sm_86` (cuBLAS/CUTLASS `FP32`-accum for unlocked GA104, optional `FP16`-accum tile-flush fallback).
   * **Gate 1 (Accuracy):** Dump global KV for a 2,600-token prompt, load into `gl` on P100, verify **`mean_KLD < 0.001`** vs local P100 prefill (`gl acc`).
   * **Gate 2 (Speed):** Benchmark 16k and 64k cold prefills on the 3070 Ti and confirm sustained **`≥ 850–1,000 t/s`**.
2. **Phase 2 — Shared `kv15_codec.h` + Loopback / LAN Replay Harness:**
   * Header-only C++20 `KV15` encoder/decoder + hardware `CRC32C` (`_mm_crc32_u64`), shared between `duet` and the 3070 Ti worker.
   * Synthetic Python/C++ replay test exercising `ACK_CREDITS` backpressure, out-of-order `KV_SLICE` ingestion, `ABORT` cleanup, and CRC failure rejection.
3. **Phase 3 — `duet-server` & `GlEngine` Integration (`--prefill-worker HOST:PORT`, implemented on decode side):**
   * Shared codec: [src/kv15_codec.h](../src/kv15_codec.h) + [src/remote_prefill.h](../src/remote_prefill.h) + loopback test suite [tools/kv15_test.cpp](../tools/kv15_test.cpp) (`12/12` passing).
   * `GlEngine::ingest_global_kv(...)` / `sync_kv_ingest()` / `global_layer_mask()` in [gl_engine.cu](../src/gl_engine.cu) + `k_gl_quant_kv16_to_glob` in [gl_kernels.cuh](../src/gl_kernels.cuh) (zero extra VRAM; supports `FP16`, `BF16`, `GL_Q8_PLANAR`, and both `kv_layout` modes).
   * `duet-server` flags in [server.cpp](../src/server.cpp):
     ```sh
     --prefill-worker HOST:PORT    # enable remote KV15 prefill delegation
     --prefill-min-tokens 6144     # cold NVMe cutover (default 6144)
     --prefill-min-delta 4096      # minimum uncached tokens (default 4096)
     --prefill-tail 2048           # local P100 tail tokens (>= swa_window)
     --prefill-dtype fp16|bf16|q8  # preferred wire KV dtype (default fp16)
     --prefill-cooldown-s 30       # backoff after unreachable / gaming / VRAM reject
     --prefill-no-crc              # disable CRC32C once link is validated
     ```
   * Terminal logs print delegation start/fallback events plus the wall-time effective prefill rate on every request (`prefilled N in X ms, Y t/s [delegated: remote P in R ms + local tail T in L ms]` or `[local; remote fallback: REASON]`), and `GET /status` exposes `phase: "remote_prefill" | "remote_prefill_tail"` and `prefill_delegated`.
   * Cross-machine parity tool: `./build/gl kvcheck MODEL.gguf IDS.txt KV_DUMP.bin [TAIL=2048]`.

---

## 7. RTX 3070 Ti Prefill Worker (`gl-prefill-worker`) Status, Benchmarks & Future Optimizations

### Build & Run
* Worker implementation: [src/gl_prefill_worker.cu](../src/gl_prefill_worker.cu) + Ampere `sm_86` kernels in [src/gl_worker_kernels.cuh](../src/gl_worker_kernels.cuh), sharing [src/kv15_codec.h](../src/kv15_codec.h) with the 2× P100 decode host.
* Build standalone (`sm_86` only, zero warnings):
  ```sh
  cmake -B build -DDUET_WORKER_ONLY=ON \
    -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 && cmake --build build -j
  ```
* Start daemon via helper script [scripts/start_prefill_worker.sh](../scripts/start_prefill_worker.sh):
  ```sh
  ./scripts/start_prefill_worker.sh --listen 0.0.0.0:19000 --idle-release-s 20
  # or pass --build on first run to compile automatically
  ```
* Live loopback / LAN client verification (using the real `duet::RemotePrefillClient`):
  ```sh
  ./build/kv15_test --connect HOST:19000 --model Muse-Glimmer-1.5-30B-NVFP4.gguf --tokens 6144 --dtype fp16 --credits-mb 8
  ```

### Verified Results on Stock RTX 3070 Ti (8 GB, `sm_86`, PCIe 3.0 x16, `1.73 GB/s` Cold `O_DIRECT` NVMe)
* **Hardware Baseline (`--bench-hw`):**
  * NVMe `O_DIRECT` sequential read: **`1.73 GB/s`** (`~8.2 s` floor for 16 GiB model; 100% hidden behind compute at `≥16k`).
  * PCIe pinned bandwidth: **`13.05 GB/s` H2D / `13.17 GB/s` D2H**.
  * cuBLAS FP16 GEMM (`M=2048, K=6656, N=19968`): `CUBLAS_COMPUTE_32F` = **`46.12 TFLOPS`** (stock 1/2-rate limiter), `CUBLAS_COMPUTE_16F` pure = **`80.49 TFLOPS`**, fused `FP16-tiled` (`auto` default on stock GA104) = **`79.3–79.4 TFLOPS`**.
* **Numerical Parity (`--parity-test`, `P=2600` past SWA-2048 wrap):**
  * Raw NVFP4 GPU dequant vs CPU FP32 reference: `max_rel_err ≤ 1.15e-7`.
  * `k_fa_sm86_tc` (`cp.async` Tensor Core FA2) vs FP32 reference: `cos = 1.000000`, `rel_L2 = 3.97e-4`.
  * Layer-3 Global K/V (all `[0..2600)` & post-wrap `[2048..2600)`):
    * `fp32`: `cos = 1.000000`, `rel_L2 = 4.20e-4` (K) / `5.60e-4` (V), `0` NaNs.
    * `fp16-tiled`: `cos = 0.999997`, `rel_L2 = 2.47e-3` (K) / `3.45e-3` (V), `0` NaNs; 52-layer cross-check at Layer 51 vs `fp32`: `cos = 0.999897`, `0` NaNs.
* **Cold `O_DIRECT` NVMe Prefill Benchmarks (`--gemm-mode auto` → `fp16-tiled`):**

  | Tokens (`P`) | Wall Time | Sustained `t/s` | `embed` | `io_wait` | Peak VRAM (`< 2.0 GiB`) | Peak RSS | Post-Job RSS |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | **6,144 (`6k`)** | 8.87 s | 692.5 t/s *(NVMe floor)* | 80 ms | 7,369 ms | 1,782 MiB (`1.74 GiB`) | 1,273 MiB | 1,122 MiB |
  | **16,384 (`16k`)** | 14.94 s | **1,096.5 t/s** | 87 ms | 841 ms | 1,790 MiB (`1.75 GiB`) | 1,457 MiB | 1,122 MiB |
  | **32,768 (`32k`)** | 30.36 s | **1,079.3 t/s** | 102 ms | 495 ms | 1,806 MiB (`1.76 GiB`) | 1,665 MiB | 1,122 MiB |
  | **65,536 (`64k`)** | 66.86 s | **980.2 t/s** | 150 ms | 306 ms | 1,838 MiB (`1.79 GiB`) | 2,081 MiB | 1,130 MiB |
  | **131,072 (`128k`)** | 159.46 s | **822.0 t/s** | 200 ms | 167 ms | 1,902 MiB (`1.86 GiB`) | 2,950 MiB | 1,164 MiB |

  * Reference `16k` in `--gemm-mode fp32` (stock 46 TFLOPS): `25.99 s` (`630.4 t/s`), peak VRAM `1,514 MiB`.
  * Post-idle CUDA release (`cudaDeviceReset()`): **`self_VRAM = 0.0 MiB`**, RSS `~440–479 MiB` (CUDA/cuBLAS shared libs only; zero resident model weights).
  * Desktop safety & loopback TCP: `ABORT(7=VRAM_INSUFFICIENT)` in `6.58 ms`, `ABORT(8=WORKER_BUSY_GAMING)` in `0.23 ms` (both checked via NVML before creating any CUDA context), live `RemotePrefillClient` `FP16` (`52.00 MiB`) & `GL_Q8_PLANAR` (`27.62 MiB`) back-to-back verified with `8 MiB` `ACK_CREDITS` window.

### Further Improvement Opportunities

The current `16k` GEMM-only roofline at `79.4 TFLOPS` is `~10.2 s` (`~1,600 t/s`) vs `14.94 s` (`1,096.5 t/s`) measured, and at `128k` quadratic global attention accounts for `~40 s` (~25% of wall time). Remaining precision-maintaining and hardware-level opportunities:

1. **FlashAttention-2 `ldmatrix` + `BQ=8` in `k_fa_sm86_tc` (highest impact at `64k–128k`, 100% precision-maintaining):**
   * Currently `k_fa_sm86_tc` uses scalar 16-bit shared-memory loads (`pack_h2`) for `P @ V` (64 loads/step) and `BQ=4` query tokens/CTA (reloading global K/V every 4 query tokens).
   * Switching to PTX `ldmatrix.sync.aligned.x4{.trans}.m8n8.b16` with XOR-swizzled shared memory and `BQ=8` halves global K/V traffic and cuts shared load instructions by `4–8×` (est. `+60–100 t/s` at `64k` and `+100–150 t/s` at `128k`).
2. **Stacked projection GEMM fusion (`+50–75 t/s`, bit-exact):**
   * Dequant `[W_q; W_gate; W_k; W_v]` contiguously (`N=8704`) and `[W_fg; W_fu]` contiguously (`N=39936`) to collapse 6 cuBLAS GEMMs per micro-batch into 2 wider GEMMs (eliminating tiny `N=256` K/V GEMMs and reading `d_norm_x_` once instead of 4×/2×).
3. **128-bit `uint4` vectorization in norms & SwiGLU (`+30–45 t/s`, bit-exact):**
   * Vectorize `k_rmsnorm_f16_to_f16`, `k_silu_mul_f16_to_scaled_f16`, `k_post_resid_update_2tile_f16`, and `k_scale_rows_f16` from scalar `__half` to 8-element `uint4` loads/stores.
4. **3-slot pinned NVMe ring buffer (`+20–40 t/s` at `16k`, `0 MiB` extra VRAM):**
   * Adding a 3rd pinned host layer buffer (`+260 MiB` RAM) decouples NVMe latency jitter from `h2d_done_` synchronization (`io_wait = 841 ms` at `16k`).
5. **Fused W4A16 NVFP4 Tensor Core GEMM (Marlin-style):**
   * Dequant NVFP4→FP16 directly in registers inside `mma.sync`, freeing `761 MiB` of `d_w_f16_` VRAM (dropping peak VRAM to `~1.1 GiB` even at `128k`) and saving `~3–5%` GEMM bandwidth overhead.
6. **Optional driver unlock (`nvdriver` / `gpu-unlock` on GA104):**
   * Unlocks full-rate FP32-accum `mma.sync.m16n8k16.f32.f16.f16.f32` (`46.1 → ~87 TFLOPS`), simultaneously delivering:
     * **6× lower numerical error** (auto-switches from `fp16-tiled` to pure `CUBLAS_COMPUTE_32F`, `L3 rel_L2: 2.47e-3 → 4.20e-4`, eliminating row-scaling and 2-tile `ffn_down` splits), and
     * **2× faster FlashAttention-2 Tensor Cores** (since `k_fa_sm86_tc` uses FP32-accum MMA).
   * Combined with items 1–4, projects **`~1,300–1,400 t/s` at `16k–32k`** and **`~1,200+ t/s` at `64k`** with pure FP32 accumulation (vs **`~1,200–1,250 t/s` at `16k–32k`** on the stock driver).
7. **Short-prompt (`6k`) I/O floor:**
   * At `6k` (`692.5 t/s`, `8.87 s`), cold `1.73 GB/s` NVMe imposes an `~8.2 s` physical floor (`~750 t/s` ceiling). Moving the GGUF to a faster PCIe 4.0 NVMe (`5–7 GB/s`) or disabling `O_DIRECT` (`--no-o-direct`) when host RAM can warm-cache the 16 GiB file lifts `6k` past `1,000 t/s`.

---

## 8. Verified Cross-Machine End-to-End Results (RTX 3070 Ti `192.168.0.69:19000` → 2× Tesla P100)

Measured live with `duet-server --ctx 1048576 --dflash ... --prefill-worker 192.168.0.69:19000` (configured as default for `muse-glimmer-1.5` in [models.json](../models.json)):

* **Cross-machine parity (`15,345`-token needle at token ~1,200, strictly inside remote global KV):**
  * **FP16 wire vs local 2× P100:** exact bit-for-bit output match (`verification_token=DISAGG-3070TI-OK shard_0065 checksum=941827`).
  * **`GL_Q8_PLANAR` wire vs local 2× P100:** exact bit-for-bit output match.
  * **Follow-up cache hit after delegated prefill:** `cached 15364 / 15380`, `prefilled 16 in 120 ms` (local), exact recall (`941827`).
  * **Long-context needle retrieval:** `4/4` exact across `11.3k`, `29.4k`, `58.7k`, and `117.0k` tokens.

| Prompt Length | Local 2× P100 | Delegated 3070 Ti (`fp16`) + `2k` P100 Tail | Speedup | Time Saved |
| ---: | ---: | ---: | ---: | ---: |
| **11,307 tok** | `34.5 s` (`324.0 t/s`) | **`15.3 s`** (**`740.4 t/s`**: `8.67 s` rem + `6.35 s` tail) | **2.26×** | **−19.2 s** |
| **15,345 tok** | `47.6 s` (`322.3 t/s`) | **`19.0 s`** (**`807.4 t/s`**: `12.50 s` rem + `6.51 s` tail) | **2.50×** | **−28.6 s** |
| **29,444 tok** | `97.0 s` (`302.3 t/s`) | **`32.5 s`** (**`905.1 t/s`**: `25.34 s` rem + `7.11 s` tail) | **2.98×** | **−64.5 s** |
| **58,702 tok** | `225.4 s` (`259.9 t/s`) | **`65.1 s`** (**`901.5 t/s`**: `56.65 s` rem + `8.32 s` tail) | **3.46×** | **−160.3 s** |
| **117,042 tok** | *(~`500+ s`)* | **`147.3 s`** (**`794.5 t/s`**: `136.37 s` rem + `10.71 s` tail) | **~3.5×** | **~−6 min** |

* **`fp16` vs `q8` (`GL_Q8_PLANAR`) wire dtype:** Identical wall time over LAN (`29.4k`: `32.53 s` `fp16` vs `32.73 s` `q8`; `15.3k`: `19.01 s` `fp16` vs `19.12 s` `q8`). Default stays `fp16` for zero cross-node quantization drift with zero latency penalty.
