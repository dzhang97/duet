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

## Plan (proposed, not started)

1. Baseline: Q4_K_M + MTP in llama.cpp-p100 (and Scream), decode / prefill / MTP numbers to beat.
2. duet: MoE FFN (K-quant experts, both GPUs) + hyper-connections with dense attention (exact while the context is
   under the indexer budget), then the n-gram table from SSD, then the indexer (long contexts), then MTP and vision.
