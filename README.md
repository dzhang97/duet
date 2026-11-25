# duet — a bespoke inference engine for 2× Tesla P100

duet runs **Inkling-2-Mini** (SQ-20 `.strata` pack) on two 16 GB P100s (sm_60, PCIe through the host bridge) with every
operation tensor-parallel across both cards. It is written from scratch for this machine: fp32 math on Pascal,
weights decoded on the fly (BF16 trunk, SF4/NVFP4 and MX8 experts exactly as stored), CUDA graphs for decode,
batched GEMM prefill, and an OpenAI-compatible server with prefix reuse.

## Results (this machine, GPUs ≤ 70 °C)

| | duet | Strata (p100-sm60-opt) | notes |
|---|---|---|---|
| decode, 512 ctx | **76 t/s** | 62.6 t/s | Strata with DSpark speculative drafting: 131–186 t/s |
| decode, 32k ctx | **65.5 t/s** | 52.0 t/s | |
| prefill, 512-token prompt | 752 t/s | 878 t/s | one 512-token chunk |
| prefill, 2k–8k prompt | **829–888 t/s** | — | 2048-token chunks |
| prefill, 32k prompt | 690 t/s | 790 t/s | attention-bound at long context |
| accuracy vs stock Strata fp16 (P=512) | KLD 0.0007, top-1 98–99 % | KLD 0.0015–0.0018 | same quantized weights |
| accuracy vs stock Strata (P=32k) | KLD 0.00072, top-1 100 % | | |

Accuracy is measured with `duet acc` against reference logits from stock Strata in batch mode (fp16 KV).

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
    --port 8080 --ctx 32768 [--batch 2048] [--checkpoints 4] [--temp 0.6 --top-p 0.95]
```

* `POST /v1/chat/completions` — `messages`, `tools`, `stream`, `stream_options.include_usage`, `max_tokens` /
  `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `reasoning_effort`
  (`none`…`max` or 0–0.99). Responses carry `reasoning_content`, `tool_calls`, `usage.prompt_tokens_details.cached_tokens`
  and llama.cpp-style `timings`.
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
duet pfcheck / ckcheck                                                  # prefill-vs-decode, checkpoint restore tests
duet tokenize GGUF --text "..." | --roundtrip IDS N                     # tokenizer tests
```

## Limitations / next

* One live sequence (requests are served one at a time). Checkpoints live on the GPUs and stay valid while the live
  sequence shares their prefix; a host-memory store with global-attention KV would let unrelated conversations
  share a cached system prompt.
* Short prompt suffixes pay ~100 ms of launch overhead in the prefill path (eager launches).
* No speculative decoding yet (the pack's DSpark drafter is not used).
* Qwen3.8-27B (Gated DeltaNet + gated attention, GGUF Q6_K) is not supported yet.
* Images are not supported.
