# Media Pipeline (`sd.cpp`) — Completed Optimizations & Further Improvements

Target hardware: **2× Tesla P100-PCIE-16GB** (`sm_60`, 32 GiB total VRAM, 150 W power cap, PCIe 3.0 x16 P2P through the
host bridge, 15 GiB host RAM). No Tensor Cores, no `dp4a` (`sm_61+`), no NVLink, no NCCL installed; native 2×-rate
FP16 `HFMA2` (`__hfma2`, 18.7 TFLOPS peak per card at stock clocks, ~13–15 TFLOPS sustained under 150 W).

---

## 1. Current State (Implemented & Verified)

All 7 image and video models in [models.json](../models.json) run with simultaneous 2× P100 Tensor Parallelism
(`--split-mode diffusion=tp`), Direct-P2P BF16 AllReduce, cached per-subgraph `ggml_ext` fusion plans, Pascal `sm_60`
`half2` tiled FlashAttention (`2.0×` faster `flash_attn_tile`), unlocked `sm_60` `swiglu_f16`, FP16 MLP GEMMs on
MiniMax-H3, and `EasyCache` on 20-step Wan2.2:

| Model | Workload | Before (`s/it`) | After (`s/it`) | Speedup | Parity / Warm Total |
| --- | --- | --- | --- | --- | --- |
| `minimax-h3-image` | 1024×1024, 6 steps | 6.20 (base) / 4.60 (S1) | **2.51** | **2.47×** (1.83× TP+deq) | **17.2 s warm total** (was 63.1 s; 24.3 dB vs 1-GPU) |
| `krea-2-turbo` | 1024×1024, 8 steps | 10.22 (S1) | **5.64** | **1.81×** TP | 31.4 dB |
| `z-image-turbo` | 1024×1024, 8 steps | 5.11 (S1) | **2.98** | **1.72×** TP | 33.4 dB |
| `qwen-image-2.1-turbo` | 1024×1024, 8 steps | 5.90 (S1) | **3.75** | **1.57×** TP | 36.7 dB |
| `ltx-2.5` | 864×480, 25f, 8 steps | 5.41 (base) / 5.02 (S1) | **3.57** | **1.52×** (1.41× TP) | 30.7 dB vs base |
| `minimax-h3` (video) | 864×480, 22f, 6 steps | 9.85 (S1) | **5.49** | **1.79×** TP | **48.1 s warm total** (was 93.1 s; 33.0 dB vs 1-GPU) |
| `minimax-h3-comfy` (Q4_K_M TP + VLM) | 864×480, 73f (3 s), 6 steps | 322.3 s (1-GPU Q6_K) | **214.1 s total** | **1.51×** (−108.2 s) | Peak `12.8 / 15.1 GiB` alongside `qwen3.5-9b-vlm` |
| `wan2.2-ti2v-5b` | 832×480, 33f, 20 steps, CFG 5 | 7.27 (154.8 s) / 68 s VAE | **4.66** (55.7 s EasyCache) / **50.0 s VAE** | **2.78×** samp / **1.36×** VAE | 25.3 dB samp |

---

## 2. High-Impact Remaining Improvements (Ranked)

### Priority 1 — Split Text Encoders Across Both GPUs (**DONE for MiniMax-H3 Image & Video**; remaining for `ltx-2.5`)

**Completed (MiniMax-H3 Image & Video):**
- Enabled `--backend te=cuda0&cuda1,diffusion=cuda0&cuda1,vae=cuda0 --split-mode te=layer,diffusion=tp` on standalone
  `minimax-h3-image` and `minimax-h3` (`sd.cpp`'s `layer_split_partition.cpp` cleanly splits `Qwen3-VL-32B Q2_K_M`
  5.63 / 5.73 GB across `CUDA0` / `CUDA1`), keeping TE + DiT + VAE 100% resident across requests:
  - `minimax-h3-image`: warm end-to-end dropped **63.1 s → 17.16 s (3.7× faster)** (`0.62 s` TE + `15.09 s` sampling + `1.19 s` VAE; VRAM `13.9 / 13.7 GiB`). Co-resident stage-cycled variant split out as `minimax-h3-image-comfy`.
  - `minimax-h3` (video `Q6_K`, 864×480, 22 f): warm end-to-end dropped **93.13 s → 48.05 s (−45.1 s saved/clip)** (`1.97 s` TE + `33.96 s` sampling + `9.47 s` VAE; VRAM `15.3 / 13.3 GiB`).
- **Remaining:** `ltx-2.5` (`Gemma4-12B Q8_0` = 12.5 GB + 15 GB DiT = 13.7 GB/GPU if `te=layer`, leaving ~2.3 GB/GPU
  headroom; standalone `ltx-2.5` is currently stage-cycled so it stays co-resident with `qwen3.5-9b-vlm`).

---

### Priority 2 — Accelerate Video VAE Decoding (`conv3d.cu` Pascal `half2` HFMA2 **DONE**; Dual-GPU Temporal Tiling remaining)

**Completed (`conv3d.cu` Pascal `half2` HFMA2):**
- Replaced scalar FP32 FMAs in `sd.cpp/ggml/src/ggml-cuda/conv3d.cu`
  (`conv3d_implicit_gemm_f16<..., false>`) with native 2×-rate `half2` `__hfma2` + vectorized `int4` (`LDS.128`) loads
  of `b_s` + FP32 flush per `BK=64` tile (zero stack spills).
- Verified `--conv-direct vae=off` (`im2col` + cuBLAS) is >3× slower on Wan2.2 (>3 min vs 68 s), confirming implicit
  GEMM `conv3d.cu` is the right path.
- **Measured:** `wan2.2-ti2v-5b` (832×480, 33 f) VAE decode dropped **68 s → 49.95 s (1.36× faster)**. MiniMax-H3
  video VAE (`minimax_h3_vae.hpp`) is dominated by `DecoderAttention` (`SolAttention`) + `1×1×1` pointwise convs
  (`use_blas`), and its warm decode dropped from **18.5 s → 9.47 s** once kept resident via `te=layer`.
- **Remaining:** Dual-GPU temporal-tile VAE decode (splitting independent temporal tiles across `cuda0` and `cuda1` to
  nearly halve remaining VAE time on `wan2.2-ti2v-5b`, `minimax-h3`, and `ltx-2.5`).

---

### Priority 3 — Quantized FP16 GEMM Path on Pascal `sm_60` (**DONE: Vectorized `half2` K-Quant Dequant + Small-M Fused QGEMM**)

**Completed & Key Finding:**
- Built a double-buffered `64×128` / `32×128` fused quantized `half2` GEMM
  (`sd.cpp/ggml/src/ggml-cuda/mmq-f16-pascal.cu`) for `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`
  and benchmarked it against dequant + cuBLAS `maxwell_hgemm_128x128_tn`:
  - On large diffusion `M = 4096..10200`, a fused `64×128` kernel repeats quantized dequantization `64–160×` per weight
    matrix (`3.14` vs `2.62 s/it`), whereas dequantize-once + cuBLAS SASS `128×128` (`8×8` outputs/thread) wins handily.
  - Therefore: `mmq-f16-pascal.cu` is gated to `32 <= ne11 <= 256` (small/medium-M text encoder / cross-attention
    projections, toggleable via `GGML_CUDA_PASCAL_FUSED_QGEMM=0`), while large diffusion `M` is accelerated by new
    100%-occupancy, zero-spill vectorized Pascal `half2` dequantizers
    (`dequantize_block_q4_K_f16_fast`, `q5_K_f16_fast`, `q6_K_f16_fast` in
    `sd.cpp/ggml/src/ggml-cuda/convert.cu`: 16 super-blocks/CTA, `__byte_perm` +
    `__hfma2`, coalesced `uint4[2]` 32-byte stores).
- **Measured:** `minimax-h3-image` denoising dropped **2.62 → 2.51 s/it (+4.4%)**, pushing warm 1024×1024 generation
  to **17.16 s total**. Further gains on large `M` would require matching cuBLAS's hand-scheduled `128×128` FP16 SASS
  pipeline (high effort, marginal upside since cuBLAS already saturates ~150 W P100 power limits).

---

### Priority 4 — LTX-2.5 AllReduce Fusion & Persistent Graph Reuse in `GGMLRunner`

**Bottleneck (`nsys` verified on `ltx25_tp2.sqlite`):**
LTX-2.5 runs **938 AllReduces per step** (vs 204 on MiniMax-H3-Image) and rebuilds its entire ~20,000-node graph and
`1,876` `ggml_ext_plan`s on **every single denoising step** (~300 ms/step of pure CPU overhead):
- 480 of the 938 AllReduces are tiny 6 KB / 100 B `GGML_OP_SUM_ROWS` reductions for distributed full-hidden QK `RMSNorm`
  (separate `q_norm` and `k_norm` across 5 attention modules × 48 layers).
- `GGMLRunner::compute` (`sd.cpp/src/core/ggml_runner.cpp:300`) calls
  `reset_compute_ctx()` and `new_graph_custom()` every step, assigning a brand-new `cgraph->uid`, which forces
  `ggml_backend_meta_graph_compute` to tear down and recreate all subgraphs and `ext_plan`s every step.
- Post-allocation fusion in `sd.cpp/ggml/src/ggml-backend-meta.cpp` skips
  `kernel->desc.optimize` (`ggml_ext_graph_delay`) because tensors are already allocated; running `optimize` before
  `ggml_gallocr` on `META` graphs would unlock additional delayed fusions (`rms_norm_mul_rope_apply_fused`,
  `sd_rms_affine`).

**What to do:**
1. **Batch Q + K `sum_rows` into a single AllReduce:** Concat `[sum_sq_q, sum_sq_k]` (or fuse `q_norm`/`k_norm`
   reduction) when `q` and `k` share sequence length (self-attention), cutting 480 ARs → ~288 ARs/step and halving
   cross-GPU sync latency on LTX-2.5 and Wan2.2.
2. **Pre-alloc `ggml_ext` fusion on `META`:** Forward `ggml_backend_meta_graph_optimize` to simple-device fusion
   matchers (or run `desc.optimize` on the unsplit graph before `galloc` for fusion patterns that preserve split states).
3. **Graph caching across denoising steps:** Reuse the allocated `cgraph` + `meta` subgraph plans across steps 2..N
   whenever input shapes match (just updating input tensor buffers via `set_tensor_async`), eliminating ~250–350 ms/step
   of CPU rebuild + `ext_plan_free` sync overhead on LTX-2.5.
- **Expected gain:** `ltx-2.5` `3.57 s/it → ~2.9–3.1 s/it` (+15–20%).

---

### Priority 5 — Dual-GPU CFG Data Parallelism (`cfg_scale > 1.0`) for `wan2.2-ti2v-5b`

**Bottleneck:** `wan2.2-ti2v-5b` runs at `cfg_scale = 5.0` (evaluating both positive and negative conditioning every step),
and its small 5B layer widths (`hidden=3072`) make TP AllReduce overhead proportionally higher (`1.56×` scaling vs
`1.81×` on 13B Krea-2).

**What to do:**
- Add a `--split-mode diffusion=cfg` (or automatic CFG data-parallel) path in `sd.cpp`'s `predictor.cpp` when
  `cfg_scale > 1.0` and 2 GPUs are available: replicate the 5.1 GB `Wan2.2-TI2V-5B-Q8_0.gguf` weights on both GPUs
  (only 5.1 GB each, leaves 10+ GB free on each P100!), run the conditional pass on `cuda0` and the unconditional pass
  on `cuda1` simultaneously on separate worker threads, and combine `uncond + cfg * (cond - uncond)` once at the end of
  each step.
- **Zero AllReduces per step** (30 layers × 4 ARs = 120 ARs/step completely eliminated!).
- **Expected gain:** `wan2.2-ti2v-5b` diffusion scaling jumps from **1.56× → ~1.92×** (`4.66 → ~3.75 s/it`; with
  `EasyCache`, 20-step sampling drops from `55.7 s → ~45 s`). Also accelerates any other model when invoked with
  `cfg_scale > 1.0`.

---

### Priority 6 — Smarter Quantization for 8-Bit Models (`krea-2-turbo`, `qwen-image-2.1-turbo`, `z-image-turbo`, `wan2.2`)

**Observation:** Several media models currently use `Q8_0` weights (e.g. `Krea-2-Turbo-Q8_0.gguf` = 13 GB,
`qwen-image-2.1-turbo-Q8_0.gguf` = 7.2 GB, `z_image_turbo-Q8_0.gguf` = 6.2 GB, `Wan2.2-TI2V-5B-Q8_0.gguf` = 5.1 GB).
- Moving `krea-2-turbo` (the slowest image model at 5.64 s/it) from `Q8_0` to `Q4_K_M` or `UD-Q4_K_XL` halves weight
  load time (`24 s → ~12 s`) and reduces dequant memory traffic by ~40% (though GEMM compute stays FP16-bound, so
  denoising gain is modest ~10–15% until Priority 3's fused dequant GEMM lands).
- **Caution (verified earlier):** Do **not** quantize `gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf` down to Q4_K (loses prompt
  following completely). Keep text encoders at their validated quants.

---

### Priority 7 — Smaller Polish Items

1. **TP-aware `qwen_image_2_1_prefix_cache`:** Currently `qwen-image-2.1-turbo` uses
   `--model-args qwen_image_2_1_prefix_cache=false` because `qwen_image_2_1.hpp:203` reshapes head-split K/V
   `[128, prefix_len, 32, 1]` into `[4096, prefix_len]` (failing when `prefix_len` is odd). For text-to-image
   (`prefix_len ≈ 15` vs 4,096 image tokens), this costs `< 0.5%`, **but if you later add `mmproj-Qwen3VL-8B` for
   image editing** (where `prefix_len` includes reference image tokens), keeping `persist` in `[128, prefix_len, heads]`
   layout (avoiding the reshape) will re-enable prefix caching cleanly in TP mode.
2. **Adaptive Step-Caching Tuning (`EasyCache` / `TaylorSeer` / `Spectrum`):**
   - `wan2.2-ti2v-5b` currently uses default `EasyCache` (`threshold=0.20`, skips 10/20 steps, PSNR 25.3 dB). Testing
     `--cache-option threshold=0.15` vs `0.25` or `taylorseer` / `spectrum` on 65-frame (4 s) clips could dial in the
     exact quality/speed sweet spot.
   - Turbo/distilled 6–8 step models (`minimax-h3-image`, `ltx-2.5`, `krea-2-turbo`, etc.) have too few steps for step
     caching without visible degradation — keep caching off for them.
3. **Code cleanup in `sd.cpp`:** Remove the diagnostic `GGML_LOG_ERROR` print before
   `GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN)` in
   `sd.cpp/ggml/src/ggml-backend-meta.cpp:575` once settled, and
   consider splitting out the `sd.cpp` changes onto a clean local git branch so upstream `sd.cpp` pulls stay easy to
   rebase.

---

## 3. What *Won't* Help Much on Dual Pascal P100s (Hardware Ceilings)

- **`INT8` / `dp4a` / `W4A8` kernels:** Tesla P100 (`sm_60`) lacks the `dp4a` instruction (added in `sm_61` GP102/GP104).
  FP16 `HFMA2` (`__hfma2`) is Pascal's fastest math pipe by a wide margin.
- **CUDA Graphs (`GGML_CUDA_GRAPHS=ON`):** `nsys` showed kernel launch overhead is only ~1.1% (~55 ms/step on LTX-2.5,
  ~38 ms/step on MiniMax-H3-Image) and `ggml-cuda` explicitly disables CUDA graphs for `< sm_70` (`ggml-cuda.cu:5765`).
- **NCCL:** Without NVLink, NCCL over PCIe 3.0 x16 through the host bridge achieves essentially the same ~10–11 GB/s
  bidirectional throughput as our Direct-P2P BF16 `cudaMemcpyPeerAsync` pipeline (`allreduce.cu`), which already takes
  only ~6–8% of step time on image models.
- **Power cap (150 W):** Under heavy `maxwell_hgemm` FP16 loads, P100s sit near the 150 W board cap (~1.1–1.2 GHz boost
  vs 1.33 GHz nominal). Only relevant if power/thermals are raised externally.

---

## 4. Related LLM Roadmap

For further improvements to the LLM engines (`muse-glimmer-1.5`, `qwen4-35b-a3b`, `qwen3.8-27b`, `inkling-2-mini`), see:
- [docs/ENGINE_AUDIT.md](ENGINE_AUDIT.md) — correctness audit + throughput/context roadmap for Inkling, Qwen3.8, and Qwen4.
- [docs/GLIMMER.md](GLIMMER.md) — Muse Glimmer 1.5 architecture, benchmarks, and tuning notes.
