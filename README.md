# duet — a bespoke inference engine for 2× Tesla P100

duet runs **Inkling-2-Mini** (SQ-20 `.strata` pack) on two 16 GB P100s (sm_60, PCIe through the host bridge) with every
operation tensor-parallel across both cards. It is written from scratch for this machine: fp32 math on Pascal,
weights decoded on the fly (BF16 trunk, SF4/NVFP4 and MX8 experts exactly as stored), CUDA graphs for decode,
batched GEMM prefill, and an OpenAI-compatible server with prefix reuse.

## Results (this machine, GPUs ≤ 70 °C)

| | duet | Strata (p100-sm60-opt) | notes |
|---|---|---|---|
| decode, 512 ctx | **89.5 t/s** | 62.6 t/s | plain decode (one token per forward) |
| decode, 32k ctx | **77.4 t/s** | 52.0 t/s | |
| speculative (DSpark), predictable text (corpus, P=512, 128 tokens) | **176 t/s** | 131 t/s on `real512` | 8 tokens / round, output identical to greedy; prompts differ |
| speculative, code edit that echoes its input (server, `rename`) | **148–163 t/s** greedy, 142–145 t/s at T=0.6 | 186 t/s on `real512` + lookup | prompt lookup verifies up to 16 tokens / round; plain decode is 90 |
| speculative, ordinary chat (server) | 84–85 t/s greedy, 78–81 t/s sampled | 72.6 t/s (C++ chat) | drafting rarely pays; `--no-spec` gives 91 / 82 |
| prefill, 512-token prompt | **877–882 t/s** | 878 t/s | one 512-token chunk |
| prefill, 2k–8k prompt | **829–888 t/s** | — | 2048-token chunks |
| prefill, 32k prompt | **814 t/s** (942 t/s with `DUET_FP16_ATTN=1`) | 790 t/s | |
| accuracy vs stock Strata fp16 (P=512, prefill + 255 decodes) | KLD 0.00065, top-1 98–99 % | KLD 0.0015–0.0018 | same quantized weights |
| accuracy vs stock Strata (P=32k) | KLD 0.0025 (prefill path), 0.0007 (token-by-token) | ~0.002 above stock | |

Accuracy is measured with `duet acc` against reference logits from stock Strata in batch mode (fp16 KV). Prefill runs
the SF4 expert GEMMs in fp16 (HFMA2 partial sums per 16-wide scale block, fp32 accumulation); that measured KLD-neutral
(0.00065 vs 0.00068 fp32 at 512, 0.00264 vs 0.00260 at 32k) and gives +17% prefill. Decode and verification are fp32.
`DUET_FP16_TRUNK=1` also runs the bf16 trunk GEMMs in fp16 (+5% prefill, KLD 0.0011 at 512: off by default).
`DUET_FP16_ATTN=1` runs prefill flash attention with HFMA2 partial sums (fp32 softmax and accumulation): 2× the fp32
kernel, 32k prefill 814 → 942 t/s, but the 32k p99 KLD rises from 0.011 to 0.026–0.033, so it is off by default.

## Design

* **Split.** Attention by head (12 of 24 query heads, 4 of 8 KV heads per GPU), every routed expert inside its
  intermediate dimension (576 of 1152 per GPU, so per-token load is always balanced), unembedding by vocabulary rows.
  Norms, the depth mix, loop controllers, router and short convs are replicated. Two all-reduces per layer visit.
* **Decode.** One CUDA graph per GPU per token; token and position come from device memory. Each all-reduce (P2P,
  ping-pong buffers, per-slice flags) runs in the same 9-block kernel as the depth mix that consumes it, with the
  post-attention/MLP short conv and residual fused in between (the depth mix needs an in-kernel grid barrier anyway).
  The loop controllers' messages depend only on the previous pass, so the messages of all 12 core layers and the message
  halves of the controller gates are computed once per pass; per visit a controller is two kernels (gate, then output
  rows with the input norm done by the last block). Attention fuses Q/K/V prep, cache append and split-K decode; the
  router computes logits with every load in flight and picks the top 8 by rank (128 threads; identical selection and
  weights to a warp argmax loop, which was 5 µs of latency per visit); experts read 16-byte weight chunks and decode SF4 nibbles by warp shuffle (lane j holds e2m1(j & 15); `shfl.idx` uses
  only the low five bits of the source lane, so no masking and no shared-memory bank conflicts), exact fp32.
* **Prefill.** Batched forward of up to 2048 tokens: 64×128 SGEMM tiles with on-load BF16 decode (grouped launches
  for the many small projections, split-K for skinny ones), grouped MoE GEMMs over per-expert token lists with
  shared-memory LUT decode and per-block scales applied once per k-step, flash attention (8 warps × 4 queries per
  32-query block; relative-position bias computed in-tile, only for tiles within its 1024-position extent), and all-reduces sent by the copy engines in column groups while the next group computes.
* **Speculative decoding.** The pack's DSpark drafter (3 block-attention layers + a 7-step recurrent Markov head) runs
  replicated on both GPUs. Its context (per-layer K/V from the target's hidden states at visits 5, 23, 41 and the final
  norm) is ingested for every target token, in decode, prefill and verification. A draft round forwards the 8-slot block,
  screens the vocabulary half on each GPU with an int8 copy of the unembedding, and walks the Markov head over the
  candidates, exchanging each step's winner with the peer. Verification is a forward of up to 16 tokens in one CUDA graph
  per length (multi-row GEMV — a row-per-lane kernel streaming 128-byte lines at 9–16 tokens —, multi-query split-K
  attention in tiles of 2 or 4 tokens, token-grouped expert kernels — experts selected by a single token use the decode
  kernel, a row-per-lane down projection —, routing + grouping in one kernel for up to 4 tokens, P2P all-reduce) that writes
  KV for every row but stages conv-history inputs until the accepted count is committed, so a partial accept leaves
  exactly the state of that many decode steps (checked against sequential decode: KLD ~1e-9). Prompt-lookup drafts
  (n-gram continuation from the context, up to 15 tokens) are verified the same way. An adaptive policy keeps decayed
  per-position acceptance statistics (a survival model: lookup drafts tend to be right until an edit point) and the
  measured cost of each draft length, separately for DSpark under greedy and sampled decoding and for short and long
  lookup matches, and falls back to plain decoding when drafting does not pay (probing with exponential backoff). Sampling is lossless:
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
* Speculation pays on predictable or copied text; on ordinary chat (DSpark acceptance ~0.45 greedy, ~0.1 sampled) a
  verify costs about 16.5 ms + 3–4 ms per extra token (vs 11.2 ms per plain token), so the policy mostly decodes plainly
  and loses 3–7 % to probing; `--no-spec` avoids that. The token-grouped gate/up expert kernel of the verify path is
  the largest remaining verify cost (all attempted rewrites were slower).
* Decode is latency-bound: the weight reads (~2.35 GB per GPU per token) take about 40 % of a step. Fusing the attention
  merge into the attention kernel (last-block merge) and the router into the gate/up kernel (spin on a flag) both
  measured slower; prefetching the next projection's weights into L2 during the small kernels does not pay with the
  P100's 4 MB L2 (the prefetched lines are evicted by the GEMV's other rows before use). The SF4 gate/up kernel runs at
  ~36 µs per visit against ~29 µs for its loads alone; layouts that cut its shared-memory traffic gained under 5 %.
* The verification path still issues ~2x the kernels of decode per visit (separate all-reduce and mix kernels,
  per-visit message mixes); a 1-token verify costs 16.5 ms against 11.2 ms for a decode step.
* 512-token prefill is bound by the fp16 expert GEMMs (~7 TFLOPS); 32k prefill by flash attention (fp32, 2.7 TFLOPS).
* Qwen3.8-27B (Gated DeltaNet + gated attention, GGUF Q6_K) is not supported yet.
* Images are not supported.
