# duet — a bespoke inference engine for 2× Tesla P100

duet runs **Inkling-2-Mini** (SQ-20 `.strata` pack) on two 16 GB P100s (sm_60, PCIe through the host bridge) with every
operation tensor-parallel across both cards. It is written from scratch for this machine: fp32 math on Pascal,
weights decoded on the fly (BF16 trunk, SF4/NVFP4 and MX8 experts exactly as stored), CUDA graphs for decode,
batched GEMM prefill, and an OpenAI-compatible server with prefix reuse.

## Results (this machine, GPUs ≤ 70 °C)

| | duet | Strata (p100-sm60-opt) | notes |
|---|---|---|---|
| decode, 512 ctx | **76 t/s** | 62.6 t/s | plain decode (one token per forward) |
| decode, 32k ctx | **66.8 t/s** | 52.0 t/s | |
| speculative, predictable text (P=512) | **154 t/s** adaptive, 165 t/s fixed 7 drafts | 131 t/s (DSpark), 186 t/s (DSpark + lookup) | 8 tokens / round, output identical to greedy |
| speculative, hard chat (C++ prompt) | 74–76 t/s (falls back to plain) | 72.6 t/s | ~2.4 tokens / round: drafting does not pay yet |
| prefill, 512-token prompt | **878 t/s** | 878 t/s | one 512-token chunk |
| prefill, 2k–8k prompt | **829–888 t/s** | — | 2048-token chunks (fp32 MoE; higher with fp16 MoE) |
| prefill, 32k prompt | 778 t/s | 790 t/s | attention-bound at long context |
| accuracy vs stock Strata fp16 (P=512, prefill + 255 decodes) | KLD 0.00065, top-1 98–99 % | KLD 0.0015–0.0018 | same quantized weights |
| accuracy vs stock Strata (P=32k) | KLD 0.0026 (prefill path), 0.0007 (token-by-token) | ~0.002 above stock | |

Accuracy is measured with `duet acc` against reference logits from stock Strata in batch mode (fp16 KV). Prefill runs
the SF4 expert GEMMs in fp16 (HFMA2 partial sums per 16-wide scale block, fp32 accumulation); that measured KLD-neutral
(0.00065 vs 0.00068 fp32 at 512, 0.00264 vs 0.00260 at 32k) and gives +17% prefill. Decode and verification are fp32.
`DUET_FP16_TRUNK=1` also runs the bf16 trunk GEMMs in fp16 (+5% prefill, KLD 0.0011 at 512: off by default).

## Design

* **Split.** Attention by head (12 of 24 query heads, 4 of 8 KV heads per GPU), every routed expert inside its
  intermediate dimension (576 of 1152 per GPU, so per-token load is always balanced), unembedding by vocabulary rows.
  Norms, the depth mix, loop controllers, router and short convs are replicated. Two all-reduces per layer visit.
* **Decode.** One CUDA graph per GPU per token; token and position come from device memory. P2P all-reduce kernels
  with ping-pong buffers fuse the post-attention/MLP short conv and residual. The depth mix is one kernel with an
  in-kernel grid barrier; attention fuses Q/K/V prep, cache append and split-K decode; router and top-8 are fused;
  experts decode SF4 through shared-memory byte tables (exact fp32).
* **Prefill.** Batched forward of up to 2048 tokens: 64×128 SGEMM tiles with on-load BF16 decode (grouped launches
  for the many small projections, split-K for skinny ones), grouped MoE GEMMs over per-expert token lists with
  shared-memory LUT decode and per-block scales applied once per k-step, flash attention with the relative-position
  bias computed in-tile, and all-reduces sent by the copy engines in column groups while the next group computes.
* **Speculative decoding.** The pack's DSpark drafter (3 block-attention layers + a 7-step recurrent Markov head) runs
  replicated on both GPUs. Its context (per-layer K/V from the target's hidden states at visits 5, 23, 41 and the final
  norm) is ingested for every target token, in decode, prefill and verification. A draft round forwards the 8-slot block,
  screens the vocabulary half on each GPU with an int8 copy of the unembedding, and walks the Markov head over the
  candidates, exchanging each step's winner with the peer. Verification is a forward of up to 16 tokens in one CUDA graph
  per length (multi-row GEMV, multi-query split-K attention, token-grouped expert kernels, P2P all-reduce) that writes
  KV for every row but stages conv-history inputs until the accepted count is committed, so a partial accept leaves
  exactly the state of that many decode steps (checked against sequential decode: KLD ~1e-9). Prompt-lookup drafts
  (n-gram continuation from the context) are verified the same way. An adaptive policy tracks acceptance and the
  measured cost of each draft length and falls back to plain decoding when drafting does not pay. Sampling is lossless:
  a draft is accepted with its probability under the filtered target distribution, otherwise the token is resampled
  without it.
* **State.** 48 layer visits: 40 sliding-window (ring of window + max batch slots, so a chunk never overwrites keys its
  own queries need) and 8 global. Checkpoints copy the conv histories and the sliding window (≈87 MB/GPU) and restore
  bit-exactly.

## Build

```
cmake -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc
cmake --build build -j4
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64
```

## Run

Server (OpenAI-compatible; the tokenizer and chat format are read from the Inkling GGUF):

```
./build/duet-server --pack /path/Inkling-2-Mini-SQ-20.strata --tokenizer /path/Inkling-2-Mini-UD-Q4_K_XL.gguf \
    --port 8080 --ctx 32768 [--batch 2048] [--checkpoints 4] [--temp 0.6 --top-p 0.95] [--no-spec]
```

* `POST /v1/chat/completions` — `messages`, `tools`, `stream`, `stream_options.include_usage`, `max_tokens` /
  `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `reasoning_effort`
  (`none`…`max` or 0–0.99). Responses carry `reasoning_content`, `tool_calls`, `usage.prompt_tokens_details.cached_tokens`
  and llama.cpp-style `timings` (with `draft_n` / `draft_n_accepted`). Speculative decoding is on by default.
* `POST /v1/completions` — raw prompt (special-token strings are recognised).
* `GET /v1/models`, `GET /health`.

**Prefix reuse.** The engine keeps one live sequence. A prompt that extends it (the usual multi-turn chat or agent
loop) prefills only the new tokens. Otherwise the longest checkpoint (one is taken at the end of every prompt) that is
a prefix of both the new prompt and the live sequence is restored and only the remainder is prefilled; an identical
prompt reuses the stored logits. Example: a tool-call follow-up reused 249 of 283 prompt tokens; a turn whose client
dropped `reasoning_content` restored the previous prompt's checkpoint.

CLI tools:

```
duet acc   --pack P --ids corpus.ids.bin --ref ref512.bin [--prefill]   # KLD / top-1 / PPL vs reference logits
duet bench --pack P --ids corpus.ids.bin --prompt 512 --gen 256 [--prefill] [--batch N]
duet gen   --pack P --ids IDS --prompt N --gen N --out FILE             # greedy stream
duet spec  --pack P (--ids IDS --prompt N | --tok GGUF --chat TEXT) --gen N [--nd K] [--lookup]   # speculative vs plain
duet vcheck --pack P --ids IDS --prompt N --gen M                       # verify(M) vs sequential decode + timings
duet pfcheck / ckcheck                                                  # prefill-vs-decode, checkpoint restore tests
duet tokenize GGUF --text "..." | --roundtrip IDS N                     # tokenizer tests
```

## Limitations / next

* One live sequence (requests are served one at a time). Checkpoints live on the GPUs and stay valid while the live
  sequence shares their prefix; a host-memory store with global-attention KV would let unrelated conversations
  share a cached system prompt.
* Short prompt suffixes pay ~100 ms of launch overhead in the prefill path (eager launches).
* Speculation pays on predictable text; on hard text (acceptance ~0.6) a verify of n tokens costs about 13 ms + 3.4 ms
  per extra token, dominated by the extra distinct experts it reads, so the policy mostly decodes plainly. Lookup drafts
  are capped at 7 tokens (Strata verifies up to 16).
* 32k prefill is bound by flash attention (1 block / SM from its shared-memory tiles).
* Qwen3.8-27B (Gated DeltaNet + gated attention, GGUF Q6_K) is not supported yet.
* Images are not supported.
