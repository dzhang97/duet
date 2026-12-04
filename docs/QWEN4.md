# Qwen4: status and what duet needs (2026-12-03)

## Released models

* **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, Apache-2.0, released 2026-12-03, plus `-FP8`): the only model in Qwen's
  Qwen4 collection. GGUFs: `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M 36.0 GB, Q6_K 51.0 GB, Q8_0 59.4 GB, BF16 111 GB),
  separate MTP files (`mtp-...-Q4_K_M` 1.29 GB / `Q8_0` 2.02 GB / `BF16` 3.76 GB), `mmproj-Qwen4-35B-A3B-BF16.gguf`
  0.9 GB.
* **No Qwen4 dense 27B** yet. The model card says the open series is "on its way". Hugging Face repos named
  "Qwen4-27B" are community uploads (`InterpreticAI/Qwen4-27B-Uncensored-v3` predates the release, 2026-11-09;
  `gxunda/Qwen4-27B-Upcycle-PLE` is an experiment).

## Architecture (Qwen4-35B-A3B)

The architecture previewed in Qwen3.8-Flash-Next; the GGUF architecture name is still `qwen4exp`.

* 40 layers, hidden 2048: 10 x (3 x (Gated DeltaNet -> MoE) + 1 x (Qwen Sparse Attention -> MoE)).
* Gated DeltaNet: 16 QK / 32 V heads of 128, conv 4, inner 4096 (the Qwen3.5 / 3.8 recurrent layer, other sizes).
* Sparse attention layers: 16 Q / 2 KV heads of 256, sigmoid output gate, partial rotary 64 dims, interleaved M-RoPE
  sections 11 / 11 / 10, theta 1e7; plus an indexer (MQA, 4 query heads, 1 key head of 128) that selects up to 2048
  tokens (512 blocks of 4) per query, `attention.compress_ratios` 4 on the attention layers.
* MoE: 256 experts, 8 routed + 1 shared (with a sigmoid gate), expert / shared intermediate 512.
* Hyper-connections ("gated residual"): 4 residual branches, low-rank 256 (`hc_*` tensors per sublayer, `output_hc_*`).
* N-gram embeddings (per-layer input at layer 1, `ple.*` keys): 16 hashed heads over bigrams / trigrams, ~10M rows
  each, 128 wide; `per_layer_token_embd.weight` is 20.5 GB even at Q4_K_M. A lookup (a few rows per token), with a
  short conv and key / value / query norms.
* MTP: 1 layer (hybrid attention). Vision: the Qwen3-VL tower geometry duet already encodes (27 layers, 1152 wide,
  patch 16, 2x2 merge), output 2048. Tokenizer: GPT-2 BPE, pre-tokenizer `qwen4`; reasoning effort `xhigh` / `high`
  / `low` / `off`.
* Without the n-gram table the Q4_K_M weights are ~21.5 GB (experts 19.5 GB): they fit the two P100s with KV room.

## Support today

* **duet: none.** `qw_engine.cu` accepts only `qwen35`. Missing: MoE FFN over GGUF K-quants (the Inkling MoE
  kernels are for .strata SF4 / MX8 experts), hyper-connections, the sparse-attention indexer, the n-gram table
  (larger than the 15 GB of RAM: SSD-backed like the parked caches), the `qwen4` pre-tokenizer and chat template.
* **llama.cpp**: all three local trees (`llama.cpp-p100` 2026-11-06, `-merge`, upstream) implement `qwen4exp` and
  know every key of the released GGUF (`hyper_connection.*`, `attention.indexer.*`, `compress_ratios`, `ple.*`).
  Not run yet.
* **Scream-P100** implements `qwen4exp` (Qwen3.8-Flash-Next at 50-67 t/s on these cards). Not tried on Qwen4.

## Reference semantics (llama.cpp `src/models/qwen4exp.cpp`, upstream 2026-11-23)

* Hyper-connections: the residual is 4 streams `[2048, 4]`, all starting as the token embedding. Before each sublayer
  (`build_hc_mix`): RMS norm per stream times a `[2048, 4]` gamma (folded to 1 + w) -> flatten to 8192 ->
  `hc_*_down_inject` (8192 -> 256 + 4) / 4 -> SiLU on the 256 -> `hc_*_up` (256 -> 8192) = gate; the sublayer input is
  the mean over streams of `normed * sigmoid(gate)`; the 4 extra rows are the injection logits. After the sublayer
  (`build_hc_combine`): stream s += 2 * sigmoid(inject_s) * out. No output norm: a final mixer (`output_hc_*`, no
  injection) feeds the LM head. All `hc_*` matrices are BF16 (~4.2M per mixer, 81 mixers).
* Token mixers: Gated DeltaNet as Qwen3.5 except the output gate is sigmoid (not SiLU), `attn_qkv_gate` packs
  `[q | k | v | z]` (q, k, v contiguous blocks, 8192 conv channels + 4096 z), `ssm_beta_alpha` packs beta then alpha.
  Attention as Qwen3.5 (q + gate interleaved per head in `attn_q`, q / k RMS norms, IMRoPE, sigmoid gate) with separate
  `attn_k` / `attn_v`; the indexer only narrows which keys are attended (dense below 2048 visible tokens).
* MoE: softmax router over 256, top 8, weights renormalised; SiLU-gated experts (gate / up Q4_K, down Q6_K); shared
  expert (512) scaled by sigmoid(`ffn_gate_inp_shexp . x`).
* PLE at layer 1: per token, the window (token, t-1, t-2) with EOS / sequence start cutting it; for n = 2, 3:
  `mixed = xor_j (tok_j * mult_j)` (uint64), 8 heads each: `row = mixed % vocab_h + offset_h`; gather 16 rows of 128
  -> `ple_key` (2048 -> 8192), `ple_value` (2048 -> 2048); gate per stream = sigmoid(signed sqrt(<rms(key), rms(h)>
  / sqrt(2048))); gated = value * gate; out = SiLU(depthwise causal conv over rms(gated), kernel 4, dilation 3, history
  9 positions x 8192 channels kept as recurrent state); h += gated + out.
* MTP: `[rms(embed(next)) repeated per stream ; rms(h) per stream] -> eh_proj` (4096 -> 2048 per stream), one HC
  attention + MoE block, its own head mixer, shared LM head; the next draft step reads its 4-stream residual.

## Plan

1. Baseline: Q4_K_M + MTP in llama.cpp (decode / prefill / MTP speeds to beat) and reference logits for the KLD gate.
2. Engine `q4` in duet (Qwen3.5 kernels reused where unchanged), in order: Q4_K GEMV + fp16 GEMM paths; MoE with
   each expert's intermediate split 256 / 256 over the GPUs (balanced; partial sums join the existing all-reduce);
   hyper-connection mixers (replicated vs split: measure); dense attention; PLE with the table memory-mapped and
   rows fetched in parallel (prefetched for the next prefill chunk); checkpoints / parking with the PLE conv
   history. Gate: KLD vs llama.cpp on short and 32k prompts, as for Qwen3.8.
3. Then the indexer (contexts above 2048 tokens), MTP drafting, vision (the existing tower, output 2048), the `qwen4`
   pre-tokenizer and chat template (reasoning `xhigh` / `high` / `low` / `off`).
4. Qwen4 dense 27B: likely the same blocks without MoE; check when released.

Expert offload to system RAM (asked 2026-12-03): not useful here. The whole model minus the n-gram table is ~21.5 GB
and fits the GPUs; the KV / indexer cache is ~12 KB per token at 8 bits, so the native 1M context fits (~6 GB per GPU).
RAM (15 GB) is smaller than the experts (19.5 GB), so evicted experts would come back from the SSD (~3 ms each, 320
expert uses per token); weights are read-only, so "moving" instead of copying would only save RAM, not VRAM. Worth it
only for MoE models larger than 32 GB, with more RAM.
