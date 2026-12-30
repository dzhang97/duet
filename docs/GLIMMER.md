# Muse Glimmer 1.5 (30B): architecture, quantization choice, and duet support (2026-12-19)

## Quantization choice (2× Tesla P100, 32 GB VRAM, 16 GB RAM)

Meta's **Muse Glimmer 1.5** (`facebook/Muse-Glimmer-1.5-30B`, ~30B dense multimodal model, `general.architecture = muse-glimmer`) ships an official INT4/NVFP4 quantization alongside Unsloth's GGUF suite (`unsloth/Muse-Glimmer-1.5-30B-GGUF`). For 2× P100 with 256k context, vision, and speculative decoding:

| Variant | Target size | + DFlash-2 drafter | Fits 256k + DFlash-2 + Vision on 2× 16 GB? | Notes |
| --- | --- | --- | --- | --- |
| **Unsloth `Muse-Glimmer-1.5-30B-NVFP4.gguf`** + `dflash-...-NVFP4.gguf` (**chosen**) | **16.5 GiB** (15.74 GiB on GPU) | **+2.54 GiB** | **Yes (1M native ctx: `1.37 / 1.57 GiB` free; 256k: `3.96 / 4.16 GiB` free)** | **Exact native 4.5 bpw NVFP4 (`GGML_TYPE_NVFP4`: 16-weight E2M1 sub-blocks with UE4M3 micro-scales + per-tensor F32 scale)** matching Meta's official FP4 training/quant recipe; 0.5 bpw smaller than Q4_K_M while keeping 16-wide fine-grained micro-scales; pairs cleanly with Unsloth's NVFP4 DFlash-2 drafter and Q8_0 `mmproj`. |
| Unsloth `Q4_K_M` / `UD-Q4_K_XL` | ~18.5–19.5 GiB | +2.8–3.2 GiB | Tight (~2.0 GiB free / GPU) | Larger than NVFP4, 32-weight super-blocks instead of native 16-weight FP4 micro-scales, slower memory-bound decode. |
| Official INT4 safetensors / `Q6_K` / `Q8_0` | 17–32 GiB | +3–5 GiB | Tight / No | INT4 safetensors lacks GGUF metadata/tokenizer bundling and P100 lacks native INT4/FP4 tensor cores; Q6_K/Q8_0 exceed 32 GB VRAM with 256k KV + DFlash-2. |

Selected files under `~/lcpp/models/Muse-Glimmer-1.5-30B/` (from `unsloth/Muse-Glimmer-1.5-30B-GGUF`):
* `Muse-Glimmer-1.5-30B-NVFP4.gguf` (16.5 GiB, 52 layers, NVFP4 weights + Q8_0 embeddings / LM head where stored)
* `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (2.54 GiB, 5-layer DFlash-2 speculative drafter + selector lattice)
* `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.37 GiB, MetaClip2 / Pixtral-style 44-layer vision tower, streamed layer-by-layer from host RAM)

## Architecture

* **Target model (`muse-glimmer`):** 52 dense layers, `D = 6656`, `F = 19968`, vocab `202,048` (`gpt2` BPE, `muse-glimmer` pre-tokenizer).
  * **39 Sliding-Window Attention (SWA) layers** (`window = 2048`, NORM RoPE `theta = 10000`, `32` Q heads, `2` KV heads, `head_dim = 128`, sigmoid output gate `attn_output_gate`) interleaved 3:1 with **13 Global NoPE layers** (no RoPE, `32` Q heads, `2` KV heads, `head_dim = 128`, sigmoid output gate).
  * Pre-norm + **post-norm** (`attn_post_norm`, `ffn_post_norm`, `post_norm_eps = 1e-6`), QK-norm (`q_norm`, `k_norm`), embedding RMSNorm (`embd_norm`), SwiGLU FFN (`SiLU(gate) * up`), output logit softcap (`final_logit_softcapping`).
  * **Chat format (`src/glimmer_chat.cpp`):** `<|message|><|role|>...<|/message|>` with `<|thought|>...<|/thought|>`, `<|text|>...<|/text|>`, reasoning effort (`none`, `low`, `medium`, `high`, `xhigh` / `extra_high` / `extra-high` / `extra high` / `max`), ATEM XML `<|tool_call|>` / `<|tool_response|>` round-trips, and `<|patch|>` image placeholders. Omits the `Current date: YYYY-MM-DD.` system line by default so midnight rollovers and multi-day SSD cache restores do not invalidate prompt prefixes (set `DUET_GLIMMER_DATE=auto` or `YYYY-MM-DD` to re-enable).
* **DFlash-2 drafter (`dflash-*.gguf`):** 5 non-causal block-attention layers (`B = 16` block size = 1 anchor + 15 draft positions, `SWA = 2048`, `32` Q heads, `8` KV heads, `head_dim = 128`, NEOX RoPE `theta = 10000`, dynamic group-16 kernel-2 causal convolutions around both attention and FFN), tapping 5 target hidden states concatenated into `fc` (`K = 33280 -> 6656`), sharing the target's token embedding (without `embd_norm`) and LM head, followed by a rank-256 top-16 **Selector Lattice** (`15 × 16 × 16` transition scores).
* **Vision tower (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`):** 44-layer ViT (`D = 1536`, `24` heads, `patch = 16`, `2×2` pixel-shuffle merger -> `6656`), up to `1024` tokens per image (`32×32` merged grid = `1024×1024` px), 2D RoPE + 4-window sparse attention (`window = 24×24` patches) interleaved with full global ViT layers. Weights stay memory-mapped in the GGUF and stream one layer at a time to one GPU (~12 MB permanent host RAM, 0 VRAM between images).

## Performance (2× Tesla P100-PCIE-16GB, GPUs ≤ 70 °C)

Upstream `llama.cpp` cannot currently run Muse Glimmer 1.5 + DFlash-2 on 2× P100 GPUs (`--split-mode tensor` hits `GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0)` on DFlash-2; `--split-mode layer` hits `CUDA error: too many resources requested for launch` in `ggml_cuda_op_rms_norm_fused` on `sm_60`). All GPU measurements below are `duet` (`gl` / `duet-server`) at **`--ctx 1048576 --batch 2048`** (plain `gl bench` at `32k`/`64k` ctx):

| Benchmark | duet (2× P100) | Notes |
| --- | --- | --- |
| Cold load (1M / 256k ctx + DFlash-2 + Vision + graphs) | **35.6–42.0 s** | 1M (`1048576`): `1.36 / 1.56 GiB` free (GPU 0 / GPU 1), live-verified with 1024-token image; 256k: `3.96 / 4.16 GiB` free |
| Prefill 512 / 4k / 32k (`gl bench`) | **339.6 / 345.6 / 307.8 t/s** | 2048-token chunks, `NV4P` HFMA2 GEMM (`k_gl_hgemm<64>`) + `BK=32` tiled `ex2`/HFMA2 FlashAttention + two-half pipelined P2P overlap (`+58%` at 32k; 19.2k server prefill in `60.9 s` = `315.6 t/s`) |
| Plain decode @ 512 / 4k / 32k (`gl bench-ctx`, 1M ctx, 150 W) | **47.1 / 46.4 / 44.9 t/s** | `21.23 / 21.56 / 22.27 ms/tok` (CUDA graph, `NV4P` HFMA2 GEMV + `BK=32` tiled `ex2`/HFMA2 Flash-Decoding) |
| Plain decode @ 150k / 256k / 512k / 1M (`gl bench-ctx`, 150 W) | **41.4 / 38.5 / 33.3 / 25.8 t/s** | `24.15 / 25.96 / 30.06 / 38.80 ms/tok` (**4.0× faster at 1M** vs per-key `expf`; `168` splits for `pos ≥ 64k`) |
| DFlash-2 chat coding (`gl spec`, `nd=11`) | **71.4–72.8 t/s** | `87.9–89.6 ms/round`, mean `6.40 tok/round`, `65.9%` acc (`27/41`), `32/32` exact greedy (`plain = 46.0 t/s`) |
| Server: C++ coding (greedy, DFlash-2, 1M ctx) | **71.3 t/s** | Adaptive `SpecPolicy`, `322/550` drafts accepted (`70.2–83.0 t/s` on short reasoning) |
| Server: coding (sampled `T=1.0, top_p=0.95, top_k=64`) | **46.3–58.4 t/s** | Coupled Gumbel-Max DFlash-2 tree verify (`+6.6–9.4 pp` acceptance vs SpecInfer, 100% seed-invariant) + GPU top-K (`k_gl_topk_rows`) |
| Server: agentic prose / reasoning (sampled `T=1.0, extra_high`) | **47.2–48.1 t/s** | Adaptive `TreeSpecPolicy` + Coupled Gumbel-Max (`47.2%` vs `40.6%` SpecInfer acceptance) |
| Server: tool calling (sampled `T=1.0, extra_high`, ATEM XML) | **83.1 t/s** | Exact ATEM tool-call parsing (`90/119` accepted, `+80%` vs `46.3 t/s`) |
| Server: 19.4k-token long context (sampled `T=1.0, top_p=0.95`) | **55.5 t/s** | 16-head shared-KV Flash-Decoding + tree verify (`171/280` accepted, `+30%` vs `42.8 t/s`), exact needle retrieval |
| Server: verbatim code edit (wide prompt-lookup `M = 64`, greedy & `T=1.0`) | **170.8–171.0 t/s** | `64`-token `HFMA2` prefill-tile verify (`+21%` vs `141.2–141.7 t/s` at `M = 16`, up to `186.6 t/s` per full 64-tok round; short edits stay at `M = 16`, `127–132 t/s`) |
| Vision encode (1024×1024 -> 1024 tokens) | **8.3–11.1 s** (0 ms cached) | Streamed Q8_0 ViT; follow-up turns reuse image KV (`cached 1193, 0 encoded in 0 ms`) |
| Daemon model switch (`glimmer` → `qwen4` → `glimmer`) | **0.3 s save / 37.0 s reload** | Restored `2385` tokens `from disk` (`rec-1.bin` + `.meta`) |

## Accuracy vs `llama.cpp` reference

Verified against `llama.cpp` (`llama.cpp-glimmer`, CPU fp32 reference on the identical `Muse-Glimmer-1.5-30B-NVFP4.gguf`):

| Check | Result |
| --- | --- |
| Tokenizer (`tok_test` vs `llama.cpp` on `QWEN4.md`) | **11,771 / 11,771 (100% exact)** |
| Long-context logits (`gl acc`, 2,600 tokens past SWA-2048 wrap, 128 scored rows) | **`mean_KLD = 0.000321`**, `p99_KLD = 0.002026`, `max_KLD = 0.002193`, **`top1 = 98.44% (126/128)`**, **`PPL_duet = 20.3922` vs `PPL_ref = 20.3614`** |
| Verify vs sequential decode (`gl vcheck`, `m = 16` / `m = 64`) | **`max_KLD = 3.28e-5` (`16/16`) / `7.10e-5` (`64/64`)** |
| Coupled Gumbel-Max distribution & seed invariance | **`max_err = 0.00102`** (200k draws), **100% identical outputs (`2314/2314` chars)** across 3 different drafters at `T=1.0, seed=42` |
| Tree verify + non-prefix KV compaction (`gl tcheck`, `pos = 256` & `2200`) | **`max_KLD = 1.53e-4–1.75e-4`**, **`16/16` top-1**, non-prefix `commit_tree({0,2,6,11,14,15})` **`16/16` exact follow-up match** |
| Checkpoint + park + restore past SWA wrap (`gl ckcheck`, `pos = 2200`) | **`32/32` exact greedy match** |
| DFlash-2 parity vs CPU `llama-server --spec-type draft-dflash2` | **`65.9%` (`6.40 tok/round`)**, **`32/32` exact greedy match** |
| Vision OCR & understanding (`cat_with_sd_cpp_42.png`, `matmul.png`) | Exact OCR (`"stable Diffusion CPP"`, all matrix labels `B^T Column-major`, `A Row-major`, `C^T = AB^T`, `ne00..ne11`) |
| 17.6k–19.4k-token needle-in-a-haystack (`--ctx 1048576`) | Exact retrieval (`GLIMMER-256K-OK`, `8275 / shard_275`), `42.8 t/s` sampled decode |

## Engine & Pascal (`sm_60`) optimization notes (`src/gl_*`)

* **Tensor split & KV layout:** Attention split by head (`16` Q heads, `1` KV head per GPU; DFlash-2: `16` Q, `4` KV per GPU), FFN split across `F = 19968` (`9984`/GPU), LM head split across vocab (`101,024`/GPU). The 39 SWA layers (and 5 DFlash-2 SWA layers) use fixed `4096`-slot FP16 rings (`~124 MB/GPU` total regardless of `--ctx`); only the 13 global NoPE layers scale with `--ctx` and use **8-bit per-32-dim quantized KV** (`int8` + `4` FP16 scales per `128` dims = `272 B/tok/layer` = `3,536 B/tok/GPU` -> **`0.86 GiB/GPU` at 256k**, **`3.45 GiB/GPU` at native 1M (`1048576`)**).
* **Bit-exact `NV4P` E2M1 (`IEEE_FP16 * 2^-14`) + branchless `UE4M3 / 32`:** On `sm_60`, all 16 `E2M1` values `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` are bit-for-bit identical to IEEE-754 FP16 scaled by `2^-14` (`0x0000..0x0E00`, sign at `0x8000`). Repacking weight nibbles at load into pairs `(2i, 2i+1)` at `(i, i+4)` of each `uint32_t` (`GL_NV4R`) lets `nv4p_h0..h3(q)` decode a `half2` in **3 integer ALU ops** (zero smem, zero LUT, zero shuffles), paired with branchless `ue4m3_to_h2_32` (`UE4M3 / 32`, exact for all 256 bytes) and power-of-two input scaling `X_h2 = x * (8192 / x_scale)` so every `HFMA2` partial sum stays strictly normal with zero underflow/overflow.
* **`M = 1` decode (`gl_kernels.cuh`):**
  * **Bank-conflict-free full-`sX` `NV4P` `HFMA2` GEMVs** (`k_gl_gemv_nv4p`, `k_gl_qkvg_nv4p`, `k_gl_gate_up_silu_nv4p`, `k_gl_lmhead_nv4p`): stage the entire input vector once in transposed shared memory (`1` barrier per persistent block), reaching **`438–506 GB/s`** on `sm_60` (up to 84% of P100's physical HBM2 roof).
  * **16-head shared-KV tiled `ex2`/HFMA2 Flash-Decoding (`k_gl_att_fast_m1`, `k_gl_att_fast`):** `BK = 32` keys, `PRMT` zero-`I2F` `int8 → half2` unpack, transposed `sk[64][33]` for zero-shuffle `Q·K^T` (`LDS.128` on `sQ`), tile-level 1-instruction `ex2.approx.ftz.f32` softmax (32× fewer rescales & exp calls), and `HFMA2` `P·V`. `M = 1` uses 128 threads/block (4 Q heads/warp, 3 blocks/SM = `168` splits in 1 wave for `pos ≥ 64k`); `M = 2..16` verify uses 256 threads/block (`BM = 2`, 32× KV reuse) — cutting 13-layer Global attention **4.9×–6.0×** (`150k`: `15.3 → 3.2 ms`, `512k`: `48.7 → 8.5 ms`, `1M`: `105.9 → 17.7 ms`).
  * **Register-cached FP16 P2P all-reduce + fused norms + `half2` pack (`k_gl_ar_post_norm`):** halves all 104 PCIe all-reduce transfers (`13.3 KB` FP16 instead of `26.6 KB` FP32), caches `float2 v[8]` in registers (zero global re-reads of `sub`, `my_h`, `resid`, or `next_out`), and packs `next_h2` in-place for the next `NV4P` GEMV, captured in 4 CUDA graphs (`dec_graph` per split bucket `{32, 56, 112, 168}`).
* **Exact single-kernel GPU top-K sampling (`k_gl_topk_rows`):** Replaces `808 KB × m` PCIe full-vocab logit transfers and CPU `std::nth_element(202048)` with a single `<<<M, 512>>>` 2048-bin shared-memory histogram + exact partition sum (`exp((v - max)/T)`) per GPU (`~1 KB/row` over PCIe), supporting both explicit `top_k <= 256` and `top_k == 0` with `top_p < 1.0` / `min_p > 0` (100% lossless with single-row fallback in rare tails).
* **`M = 2..16` verify, wide `M = 17..64` lookup verify, & Coupled Gumbel-Max (`gl_prefill.cuh`, `gl_engine.cu`, `spec.h`, `server.cpp`):** Shared-X `NV4P` HFMA2 GEMM (`k_gl_gvm_nv4_prmt`, `k_gl_gvm_qkvg_nv4_prmt`, `k_gl_gvm_gu_nv4`) + 16-head `BM = 2` shared-KV Flash-Decoding (`k_gl_att_fast<IS_SWA, 2>` with optional `d_tree_depth`/`d_tree_mask`) + `BK = 32` `HFMA2`/`ex2` DFlash-2 attention (`k_df_att`) + in-place tree KV compaction (`k_gl_tree_compact`) + **lossless Coupled Gumbel-Max DFlash-2 tree & prompt-lookup verification (`DraftTree`, `TreeSpecPolicy`, `DUET_GUMBEL=0` to A/B)** + **wide `M = 17..64` linear prompt-lookup verification** routed through `k_gl_hgemm<64>` / `k_gl_fa_prefill` (`lookup_long_policy`, `max_back = 32768`, `DUET_WIDE_LOOKUP=0` to cap at 16) + **CUDA graphs for `df_draft_lattice`, `verify(m, bucket)`, and `verify_tree(m, bucket)`**.
* **Drafter A/B (`DBlaze-P8` vs Unsloth `NVFP4`):** `gl_engine.cu` supports loading third-party `Q8_0`/`Q4_K_M`/`Q6_K` DFlash-2 drafters (such as `nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8`, optional RTN FP4 repack via `DUET_DFLASH_NV4=1`). On 2× P100 against `Muse-Glimmer-1.5-30B-NVFP4.gguf`, native `DBlaze-P8` (`q4_k_m` / `q8_0`) had higher acceptance (`64.1% / 65.0%` vs `59.5%` greedy; `49.6% / 50.5%` vs `47.2%` sampled), but was slower end-to-end (`58.4 / 55.9` vs `66.0 t/s` greedy; `45.2 / 44.5` vs `47.2 t/s` sampled) because non-NVFP4 linear weights fall back to scalar FP32 GEMM (`+13.5 ms/round`), while RTN FP4 repacking (`DUET_DFLASH_NV4=1`) degraded `DBlaze-P8` acceptance to `54.0%`. **Unsloth's native `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` remains the default.**
* **Prefill (`M > 16`):** Double-buffered `64×128` `uint4` HFMA2 GEMM (`k_gl_hgemm<64>`) with `NV4P` dequant + `BK = 32` `HFMA2`/`ex2` shared-KV FlashAttention (`k_gl_fa_prefill`) + fused FP16 all-reduce/post-norm/resid/pre-norm (`k_gl_ar_post_resid_norm_f16`) with **two-half pipelined P2P overlap** on `cpy_st` for `M ≥ 128`.

## Speculative Decoding & Drafter Learnings (2026-12-27)

Empirical findings from evaluating ideas from `b-line` / `Muse-Glimmer-1.5` Arc Pro B70 benchmarks on 2× Tesla P100 (`--ctx 1048576`):

1. **Wide prompt-lookup verification (`M = 17..64`) needs a `BM = 64` tile cost floor in `SpecPolicy`:**
   * Linear verify at `M = 16` takes `~106 ms` (`151 t/s` ceiling); routing `M = 17..64` through the `64×128` prefill `HFMA2` GEMM + `lm_head` (`64 × 101k × 6656`) takes a near-constant `~300–343 ms` (`~14–15 × t_plain`, `186–198 t/s` ceiling at `M = 64`).
   * Because any `M ∈ [17, 47]` pays the full 64-row tile cost for fewer than 48 tokens, `SpecPolicy::round_time` models `tp * (13.8 + 0.025 * (nd - 15))` for `wide_gemm && nd > 15` alongside a long-match prior (`lookup_long_policy`: `match_len ≥ 12`, `prior_r = 60, prior_f = 1`). Result: short/frequent code edits stay on fast `M = 16` (`127–132 t/s`) with zero regression, while long verbatim edits jump straight to `nd = 63` (`141.2 → 170.8 t/s` greedy, `141.7 → 171.0 t/s` at `T=1.0`, **`+21%`**).
   * `gl vcheck` confirmed `M = 64` linear verify matches sequential decode (`max_KLD = 7.10e-5`, `64/64` top-1). Disable with `DUET_WIDE_LOOKUP=0`.

2. **Coupled Gumbel-Max beats SpecInfer rejection sampling at `T = 1.0` and guarantees seed invariance:**
   * Replacing SpecInfer rejection with deterministic shared Gumbel noise `g(key, step, v) = -log(-log U)` (`argmax(log p(v) + g)` for the target, best-first tree expansion ordered by `log q(v) + g` with `tau = 1.25`) raised sampled (`T=1.0, top_p=0.95, top_k=64`) DFlash-2 acceptance by **`+9.4 pp` on code (`32.8% → 42.2%`, `44.5 → 46.3 t/s`)** and **`+6.6 pp` on chat (`40.6% → 47.2%`, `46.4 → 47.2 t/s`)**.
   * Exact target distribution verified on CPU (`max_err = 0.00102` over 200k draws), and live server runs at `seed = 42` produced **bit-exact identical outputs (`2314/2314` chars)** across 3 completely different drafters (stock `NVFP4`, `DBlaze-P8-q4_k_m`, `DBlaze-P8-q8_0`). Keeping the exact output token index (`R.n`) synchronized across prefill, plain decode, tree verify, and lookup verify is essential for drafter-independent invariance. Disable with `DUET_GUMBEL=0`.

3. **Why `DBlaze-P8` (`Q4_K_M` / `Q8_0`) lost wall-clock `t/s` to Unsloth's stock `NVFP4` drafter on 2× P100:**

   | Drafter (`--ctx 1048576`) | `code_greedy` acc / t/s | `chat_t1` acc / t/s | `edit_greedy` t/s | Free VRAM (GPU0 / GPU1) |
   | --- | --- | --- | --- | --- |
   | **Unsloth `dflash-...-NVFP4.gguf` (default)** | `59.5%` / **`66.0 t/s`** | `47.2%` / **`47.2 t/s`** | **`127.4 t/s`** | `1.46 / 1.66 GiB` |
   | `DBlaze-P8-q4_k_m` (native `GL_Q4R`/`GL_Q8R`) | `64.1%` / `58.4 t/s` | `49.6%` / `45.2 t/s` | `110.0 t/s` | `1.53 / 1.72 GiB` |
   | `DBlaze-P8-q8_0` (native `GL_Q8R`) | `65.0%` / `55.9 t/s` | `50.5%` / `44.5 t/s` | `110.0 t/s` | `0.91 / 1.10 GiB` |
   | `DBlaze-P8` (`DUET_DFLASH_NV4=1`, RTN FP4 repack) | `54.0%` / `59.1 t/s` | `41.9%` / `42.5 t/s` | `122.1 t/s` | `1.56 / 1.75 GiB` |

   * **Kernel bottleneck:** Non-NVFP4 drafter matrices (`Q4_K`, `Q6_K`, `Q8_0`) fall back to scalar FP32 `k_gl_gvm` (`+13.5 ms/round` in `df_draft_lattice` and slower `df_inject`) instead of `NV4P` `HFMA2`, outweighing `DBlaze-P8`'s `+3–5 pp` acceptance gain.
   * **RTN FP4 loss:** On-the-fly round-to-nearest FP4 repacking (`DUET_DFLASH_NV4=1`, now opt-in / off by default) removes the kernel penalty but degrades `DBlaze-P8` acceptance by `11 pp` (`65.0% → 54.0%`), below Unsloth's calibrated `NVFP4` drafter.
   * **Target mismatch:** `DBlaze-P8` was distilled against Meta's INT4 QAT-g256 target rather than Unsloth's NVFP4 target, capping its acceptance headroom here. Unsloth's stock `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` remains the default, and the `DBlaze-P8` GGUF files were removed to save 4.4 GiB of disk.

4. **Zero-reload reasoning effort:** A separate `muse-glimmer-1.5-fast` model entry is unnecessary because `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`) is already a per-request parameter with zero model reload.

## Related Design Docs

* [DISAGGREGATED_PREFILL.md](DISAGGREGATED_PREFILL.md) — Architecture, hardware math, cutover policy, and revised `KV15` wire contract for offloading cold long prefills to a remote RTX 3070 Ti (`sm_86`) worker.

## Run

Standalone server (`--dflash` is auto-discovered next to the model if omitted):

```sh
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64
./build/duet-server \
    --model ../models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-NVFP4.gguf \
    --dflash ../models/Muse-Glimmer-1.5-30B/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
    --vision ../models/Muse-Glimmer-1.5-30B/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
    --ctx 1048576 --batch 2048 --checkpoints 4 --park-mb 2048 --park-min 1024 --port 8080
```

Via `duet-daemon`: configured as the default model in `models.json` (`muse-glimmer-1.5`, aliases `glimmer`, `muse-glimmer`, `muse`, `--ctx 1048576`).

CLI verification & benchmark tool (`gl`):

```sh
./build/gl bench   MODEL.gguf 512 128 262144 2048
./build/gl spec    MODEL.gguf DFLASH.gguf ids.txt 37 64 11
./build/gl vcheck  MODEL.gguf ids.txt 256 16
./build/gl ckcheck MODEL.gguf ids.txt 2200
./build/gl acc     MODEL.gguf ids.txt ref.bin
./build/gl gen     MODEL.gguf DFLASH.gguf "Write a red-black tree in C++:" 256 11
```
