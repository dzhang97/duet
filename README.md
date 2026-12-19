# duet — a bespoke inference engine for 2× Tesla P100

duet runs **Inkling-2-Mini** (SQ-20 `.strata` pack) and **Qwen3.5 / 3.8 dense hybrids** (GGUF arch `qwen35`, e.g.
Qwen3.8-27B Q6_K; see [Qwen](#qwen35--38-gguf)) on two 16 GB P100s (sm_60, PCIe through the host bridge) with every
operation tensor-parallel across both cards. It is written from scratch for this machine: fp32 math on Pascal,
weights decoded on the fly (BF16 trunk, SF4/NVFP4 and MX8 experts exactly as stored), CUDA graphs for decode,
batched GEMM prefill, and an OpenAI-compatible server with prefix reuse.

## Results (this machine, GPUs ≤ 70 °C)

| | duet | Strata (p100-sm60-opt) | notes |
|---|---|---|---|
| decode, 512 ctx | **89.5 t/s** | 62.6 t/s | plain decode (one token per forward) |
| decode, 32k ctx | **77.4 t/s** | 52.0 t/s | |
| speculative (DSpark), predictable text (corpus, P=512, 128 tokens) | **179 t/s** | 131 t/s on `real512` | 8 tokens / round, output identical to greedy; prompts differ |
| speculative, code edit that echoes its input (server, `rename`) | **164–182 t/s** greedy, 143–151 t/s at T=0.6 | 186 t/s on `real512` + lookup | prompt lookup verifies up to 16 tokens / round; plain decode is 90 |
| speculative, ordinary chat (server) | 87–90 t/s greedy, 79–82 t/s sampled | 72.6 t/s (C++ chat) | drafting rarely pays; `--no-spec` gives 91 / 82 |
| prefill, 512-token prompt | **961 t/s** | 878 t/s | one 512-token chunk |
| prefill, 2k–8k prompt | **1029–1088 t/s** | — | 2048-token chunks |
| prefill, 32k prompt | **855 t/s** (942 t/s with `DUET_FP16_ATTN=1`, measured before the MoE GEMM change) | 790 t/s | |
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
  for the many small projections, split-K for skinny ones), grouped MoE GEMMs over per-expert token lists (fp16 for SF4
  experts: 32-k shared-memory stages, activations stored once and broadcast by HFMA2 operand selectors) with
  shared-memory LUT decode and per-block scales applied once per k-step, flash attention (8 warps × 4 queries per
  32-query block; relative-position bias computed in-tile, only for tiles within its 1024-position extent), and all-reduces sent by the copy engines in column groups while the next group computes.
* **Speculative decoding.** The pack's DSpark drafter (3 block-attention layers + a 7-step recurrent Markov head) runs
  replicated on both GPUs. Its context (per-layer K/V from the target's hidden states at visits 5, 23, 41 and the final
  norm) is ingested for every target token, in decode, prefill and verification. A draft round forwards the 8-slot block,
  screens the vocabulary half on each GPU with an int8 copy of the unembedding, and walks the Markov head over the
  candidates, exchanging each step's winner with the peer. Verification is a forward of up to 16 tokens in one CUDA graph
  per length, structured like decode: each all-reduce runs in the same kernel as the following depth mix (rows exchanged
  per column slice; a row waits for the peer's slices of the 3 rows before it, which the causal short conv reads), the
  controller messages and their gate halves are computed once per pass, a controller is two kernels per visit (gate,
  then all tokens' output rows with the input norms done by the last block). GEMVs keep the decode kernel's layout up to
  4 tokens (2–4 rows per warp so each activation load serves several rows), then a multi-row kernel staging x in shared
  memory, and a row-per-lane kernel streaming 128-byte lines at 9–16 tokens. Attention is multi-query split-K in tiles of
  2 or 4 tokens; experts are token-grouped (experts selected by a single token use the decode kernel, a row-per-lane down
  projection); routing + top-8 + grouping run in one 512-thread kernel for up to 4 tokens. The forward writes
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
./build/duet-server --model /path/Inkling-2-Mini-SQ-20.strata --tokenizer /path/Inkling-2-Mini-UD-Q4_K_XL.gguf \
    --port 8080 --ctx 32768 [--host 0.0.0.0] [--batch 2048] [--checkpoints 4] [--park-mb 4096] [--park-min 1024] \
    [--points-mb 1024] [--temp 0.6 --top-p 0.95] [--presence-penalty 0] [--frequency-penalty 0] \
    [--reasoning-budget N] [--no-loop-guard] [--no-spec]
```

* `POST /v1/chat/completions` — `messages`, `tools`, `stream`, `stream_options.include_usage`, `max_tokens` /
  `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty` (OpenAI
  semantics over the generated tokens, -2..2), `seed`, `stop`, `reasoning_effort`
  (`none`…`max` or 0–0.99). Responses carry `reasoning_content`, `tool_calls`, `usage.prompt_tokens_details.cached_tokens`
  and llama.cpp-style `timings` (with `draft_n` / `draft_n_accepted`). Speculative decoding is on by default.
* `POST /v1/responses` — OpenAI Responses API: `instructions`, `input` (text, messages with `input_text` /
  `output_text` parts, `function_call`, `function_call_output` and `reasoning` items), function `tools`,
  `reasoning.effort`, `max_output_tokens`, `temperature`, `top_p`, `stream` (Responses SSE events: output items,
  `output_text`, `reasoning_summary_text` and `function_call_arguments` deltas, `response.completed` / `.incomplete`),
  `previous_response_id` (the last 256 stored responses, in memory; `store: false` skips storing) and
  `include: ["reasoning.encrypted_content"]` (the reasoning text, so echoed reasoning items keep the cached prefix).
  Hosted tools (web search, file search, ...) and image input are not supported.
* `POST /v1/completions` — raw prompt: a string (special-token strings are recognised) or an array of token ids.
* `"steer": S` on any of these (Qwen4 with `--steer FILE`; default `--steer-scale`, 0 unless set) — runtime
  abliteration, see [Steering](#steering-qwen4).
* `GET /v1/models` (reports `context_length` / `max_model_len` = `--ctx`, so clients size their window from it), `GET /health`.

Sampling defaults come from the GGUF's `general.sampling.*` keys (Qwen4: temperature 1.0, top_p 0.95, top_k 20) unless
set on the command line; a request's own values override them, and the request log line shows the settings whenever a
request changed them.

**Reasoning loops.** On long agent conversations Qwen4 sometimes stops making progress inside `<think>`: it announces
the answer or the tool call ("Making the call.", "I'm providing the answer now.") and repeats that, never emitting
`</think>`. One Hermes request generated 65,040 tokens like this until the 256k context was full. The engine is not the
cause (its next-token distributions match llama.cpp's at 70k, 119k and 168k positions: KLD 0.004-0.034), and the
presence penalty does not prevent it. The server therefore watches the reasoning (from 2048 tokens on, every 64): when
at least 20 % of its last 6000 characters are lines that already occurred twice in it, or 35 % of the 16-token spans in
its last 2048 tokens occur for the third time or more, it appends Qwen's thinking-budget sentence ("Considering the
limited time by the user, I have to give the solution based on the thinking directly now.") and `</think>`, and the
model writes its answer (`reasoning ended after N tokens (it had turned into a loop)` in the log). Only third
occurrences count, so revising a draft once does not trigger it. On 25 samples of the looping prompts it caught all
5 loops and none of the 20 others (ordinary reasoning: at most 0.08 / 0.18 on the two measures; a long deliberation
that kept making progress: 0.14 / 0.18). `--no-loop-guard` turns this off; `--reasoning-budget N` ends any reasoning
the same way after N tokens.

**Prefix reuse.** The engine keeps one live sequence. A prompt that extends it (the usual multi-turn chat or agent
loop) prefills only the new tokens. Otherwise the longest checkpoint (one is taken at the end of every prompt) that is
a prefix of both the new prompt and the live sequence is restored and only the remainder is prefilled; an identical
prompt reuses the stored logits. Example: a tool-call follow-up reused 249 of 283 prompt tokens; a turn whose client
dropped `reasoning_content` restored the previous prompt's checkpoint.

**Parked sequences.** When a request does not continue the live sequence (an agent's title or summary call between two
turns), the live sequence's latest prompt-end checkpoint of at least `--park-min` tokens is copied, together with its
global-attention KV, into a pinned host pool of `--park-mb` MiB (least recently used records are dropped when full).
A later prompt that starts with a parked sequence restores it (~20 KB per token per GPU plus ~90 MB per GPU of
sliding-window state over PCIe: ~0.1 s for 10k tokens) and prefills only the remainder; the restore is bit-exact
(`duet parkcheck`). Example: agent turns of 9.2k tokens interleaved with side requests reuse 9.1k–9.3k tokens each
(0.3 s instead of 10 s of prefill); parking adds ~80 ms to the side request that triggers it. A sequence too large
for the pool (more than ~95k tokens with the default 4 GiB) is not parked.

**Restore points (Qwen4).** Agents rewrite the end of a conversation as well as extend it: Hermes appends "You just
executed tool calls but returned an empty response..." to the last tool result and drops it again on the next turn,
and after each answer it sends skill / memory review requests that branch off the conversation. With one
conversation the GPU checkpoints absorb this (the per-request checkpoint sits at the start of the last message, where
such edits happen). When another conversation takes the engine, the parked record also keeps the other checkpoints
of the displaced sequence as restore points: the recurrent state only (~66 MB, host memory, `--points-mb`, default
1024, least recently used dropped), the KV being the record's prefix. A record that a newer one of the same
conversation covers becomes a restore point of the newer one instead of being deleted. A prompt that shares only part
of a record resumes from the last restore point at or before the divergence (`restore point` in the log; output
identical to resuming from the live checkpoint). Example from the live log before this: a 199k-token Hermes
conversation interleaved with a second chat fell back to its 22k-token system block three times (175k tokens
re-prefilled, ~140 s each); the replay test now prefills 13-1125 tokens on those turns. Restore points are not kept
across restarts (the records are).

CLI tools:

```
duet acc   --pack P --ids corpus.ids.bin --ref ref512.bin [--prefill]   # KLD / top-1 / PPL vs reference logits
duet bench --pack P --ids corpus.ids.bin --prompt 512 --gen 256 [--prefill] [--batch N]
duet gen   --pack P --ids IDS --prompt N --gen N --out FILE             # greedy stream
duet spec  --pack P (--ids IDS --prompt N | --tok GGUF --chat TEXT) --gen N [--nd K] [--lookup]   # speculative vs plain
duet vcheck --pack P --ids IDS --prompt N --gen M                       # verify(M) vs sequential decode + timings
duet pfcheck / ckcheck / parkcheck                                      # prefill-vs-decode, checkpoint, parked restore tests
duet tokenize GGUF --text "..." | --roundtrip IDS N                     # tokenizer tests
```

## Qwen3.5 / 3.8 (GGUF)

`--model X.gguf` with `general.architecture = qwen35` loads the Qwen engine (`src/qw_*`); tokenizer, chat template and
sampling defaults (`general.sampling.*`) come from the same file:

```
./build/duet-server --model /path/Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf --port 8080 --ctx 131072
```

* Split: Gated DeltaNet layers by key head (value head h uses key head h % 16, so each GPU owns 8 key heads and the 24
  value heads that read them, with their conv channels, z / alpha / beta rows and out-proj columns); gated attention by
  query / KV head; FFN by rows / columns; LM head by vocab rows. Two P2P all-reduces per layer.
* Weights: Q6_K repacked at load into 16 weights per 3 words; decode GEMVs read fields as the mantissa of 2^23 (one
  `lop3` + one `fadd` per weight, exact fp32 products), persistent multi-segment kernels (~450 GB/s steady state).
* Prefill: fp16 GEMM (int8 sub-scales folded into the fp16 weights, HFMA2 partials flushed to fp32 every 64 k,
  ~9.5 TFLOPS), DeltaNet scan with the 128x128 state per head in registers, flash attention, chunk halves pipelined
  so the all-reduce copies overlap compute. The conv / scan kernels can write a checkpoint at any position inside the
  forward: the server keeps one at the start of the final turn, so the next agent turn reuses everything before it.
* KV cache: 8 bits (bytes q + 128 with an fp16 scale per 32 dims, quantised as K / V are written; decode attention
  dequantises in registers, flash attention into its fp16 tiles), so 128k context fits both Qwen3.8-27B files (stock:
  0.67 GiB free per GPU). The 1 GB token embedding stays in pinned host memory (each lookup copies the 4 KB row over
  PCIe; no measurable cost). vs fp16 KV, mean KLD to llama.cpp (fp16 KV): 768 tokens 0.000022 -> 0.000048, 32k
  0.000054 -> 0.000068 (PPL 1.4355 -> 1.4362, top-1 100 %). For comparison, llama.cpp fits 128k on these
  cards only with a q4_0 KV cache (`-ctk q4_0 -ctv q4_0` in `~/start.sh`, ~4.5 bits); fp16 KV for 128k would be
  4.25 GiB per GPU (17 attention layers incl. MTP x 4 KV heads x 256 x 2 bytes x 2), which does not fit beside the
  11.1 GiB of weights and the prefill buffers.
* Q8_0 / Q4_0: decode reads bytes / nibbles as float mantissas (`prmt` / `lop3`), prefill decodes them to fp16 scaled by a
  per-tensor power of two.
* vs llama.cpp-p100 logits (same GGUF): abliterated Q6_K mean KLD 0.000031 (prefill) / 0.000033 (decode), top-1 99.6 %;
  stock Q6_K (with Q8_0 tensors) 0.000022, top-1 99.2 %; stock decode 27.9 t/s, prefill 512 301 t/s.

* MTP speculation (the GGUF's `blk.64` nextn layer): drafts chain the MTP layer's own hidden state (argmax drafts);
  the MTP KV cache is caught up for every committed token (prefill, decode, commit). Verify forwards (up to 8 tokens)
  use fp16 GEMVs (`qw_vgemvh.cuh`): weights decoded to exact half2 integers (Q6_K sub-scales folded in), x staged once
  per call as per-token power-of-two-normalised half2, warp per row pair / lane per 32-weight chunk, 16-HFMA2 chains
  flushed to fp32 per chunk. Verify vs decode logits KLD <= 1.5e-6 (`qw vcheck`; `QW_VERIFY_F32=1` gives the exact fp32
  kernels). Verify of 1 / 2 / 4 / 5 / 8 tokens: 38 / 40 / 47 / 55 / 64 ms against 36 ms per plain token; ~2 ms per draft.
  Rejected drafts' DeltaNet state is rebuilt by replaying the accepted tokens.
* Sampled requests draft llama.cpp-style: each draft is drawn from the MTP logits' top 20 (GPU chunk top-k) under the
  request's temperature / top-p / min-p, drafting stops when the top draft probability is below 0.2
  (`DUET_DRAFT_TOPK`, `DUET_DRAFT_PMIN`; `DUET_DRAFT_TOPK=0`: argmax drafts), and acceptance is min(1, p / q) with the
  residual max(0, p - q) on rejection, so the output keeps the target distribution exactly. Greedy requests keep
  argmax drafts.

| Qwen3.8-27B Q6_K | duet | llama.cpp-p100 (tensor split) |
|---|---|---|
| decode (no speculation) | 29.3 t/s | 28.0 t/s |
| prefill 512 / 2048 | 316 / 328 t/s | 312 / 390 t/s |

Server with MTP, stock Q6_K, chat requests without thinking (`qstory`: prose greedy / story at T = 1.0, top-k 20 /
code greedy); llama.cpp with `start.sh` flags (draft-mtp, 4 drafts, p-min 0.2, sampled drafts):

| | duet | llama.cpp-p100 |
|---|---|---|
| prose, greedy | 50.5 t/s | 43.4 t/s |
| story, T = 1.0 | 39–40 t/s | 35–39 t/s |
| code, greedy | 74 t/s | 66 t/s |
| 5 prompts x 400 tokens, T = 1.0 (`qsamp`), no thinking / thinking | 46.0 / 47.0 t/s | 43.7 / 43.7 t/s |

Tests: `qw acc` (KLD vs `llref`, which dumps llama.cpp logits), `qw ckcheck` / `snapcheck` (checkpoint, parking and
in-forward snapshot round trips reproduce greedy decode exactly), `tok_test` (tokenizer vs llama.cpp test vectors),
`chat_test` (rendered prompt).

## Steering (Qwen4)

`--steer FILE` loads a refusal-direction edit in the format OpenUncensored publishes for Qwen4-35B-A3B (`edit.safetensors`:
per writer matrix `NAME.B` [2048, k] (k ≤ 4) and a strength `NAME.s`; HF `model.layers.N...` or GGUF `blk.N...` names).
Instead of rewriting weights (W' = W − s B Bᵀ W on every matrix that writes a sublayer's output), duet projects the
sublayer's output, `out −= S·s B (Bᵀ out)`, in fp32 before the hyper-connection combine - the same map, one
projection for all four residual streams - so the stock Q4_K_M file serves both behaviours and the scale `S` is chosen
per request (`"steer"`: 0 = stock, 1 = the published edit, anything between or beyond). The published file
(`models/Qwen4-35B-A3B/steer-OpenUncensored-edit.safetensors`, 1.3 MB) edits layers 8-33, rank 2, s = 1.5: at
`steer` 1 the refusal component is reversed (×−0.5), at 0.67 exactly removed.

* No file, or a file at scale 0: bit-identical logits to the stock engine (the fused decode kernel has an instance
  without the steering code), 109 t/s either way; scale 1 costs ~3 % of decode (106 t/s) and nothing measurable in
  prefill. Decode, verify (speculation) and prefill steer identically (prefill vs decode KLD 0.010, as unsteered 0.011;
  verify vs decode ~1e-10 up to 4 rows). Layer 8's output matches a CPU reference of the projection to 5e-8.
* Cost on neutral text (2.7k tokens of these docs, 99 positions): KLD 0.10 vs stock, top-1 85 %, PPL 8.61 -> 9.45.
  For scale: this model's rounding spread (llama.cpp split modes against each other) is 0.03-0.16, but the PPL rise is
  a real cost; capability at each scale is not measured yet.
* Refusals (greedy, thinking off): a profane roast and car hot-wiring are refused at 0 and answered at 1; lock picking
  is answered at both.
* Every cache is keyed by the setting (file hash and scale): live sequence, checkpoints, parked records in memory and
  on disk (`DUETREC2` meta; older records load as unsteered). An answer under one setting is served only from that
  setting's cache, never across (checked: 0 -> 1 -> 0 -> 1 -> 0.5 with a 1.9k-token system prompt, each repeat
  identical and fully cached). `/v1/models` reports `"steer": {"default": S}` when a file is loaded. `q4` tool:
  `Q4_STEER=FILE Q4_STEER_SCALE=S`.
* In the daemon the variant `qwen4-35b-a3b-abliterated` (alias `qwen4-abliterated`) is the same worker with `steer` 1:
  switching between it and `qwen4-35b-a3b` needs no reload.

## Daemon (several models, one endpoint)

`duet-daemon --config models.json` (or `~/start_daemon.sh [MODEL]`) serves every model in `models.json` on one port. The
request's `"model"` picks the model (names or aliases; unknown names go to the loaded model); `/v1/models` lists all
of them with their context lengths. Each model runs in a `duet-server` worker process on an internal port; only one
LLM fits the GPUs, so a request for another model stops the running worker and starts the other (~1 min, the load is
disk-bound).

* Prompt caches survive switches and restarts, and are not limited by RAM: with `--cache-dir DIR` (the daemon passes
  `cache/<model>/`; `~/start_duet.sh` uses the same directories) parked conversations live in the pinned pool
  (`--park-mb`, default 4096) and, when it is full, the least recently used ones move to `DIR/rec-N.bin` files
  (`--park-disk-gb`, default 100, then the oldest files are deleted). A record too large for the pool (a 128k-token
  Qwen conversation is ~4.7 GB) is streamed straight between the GPUs and its file through a 32 MB pinned buffer
  (`park_io.h`). Each record file gets a `rec-N.bin.meta` (identity, tokens, logits) as soon as its data is written,
  so records already on disk survive a crash or `kill -9`; only records still in the pool alone are lost. On
  SIGTERM / SIGINT / SIGHUP (Ctrl-C, `kill`, the tmux pane closing) or `POST /admin/save` every checkpoint is parked
  and the pool records are written (fdatasync'd) too. Shutdown does not wait for the running request: generation
  ends there, and a prefill stops at its next chunk (prefill runs in engine-chunk pieces, bit-identical to one call)
  and parks what it computed, so the same prompt later continues from there (Inkling, 52.9k-token prompt stopped at
  24.6k: resumed with identical output). On start the `.meta` files are read and records are restored from disk only
  when a prompt uses one (bit-exact, `from disk` in the log); the data file's mtime keeps the least-recently-used
  order across restarts. Records are tied to the model file (path, size, mtime) and context size; others, and data
  files without a `.meta` (an interrupted write), are deleted.
* Shared system prompts: the first prefill of a prompt with a long system block (system message + tool declarations,
  >= `--park-min` tokens) stops there once and parks that state, so a new conversation with the same system block
  (an agent's next session) restores it instead of prefilling it (Qwen, 5.8k-token Hermes-style prompt: 20.9 s ->
  0.7 s; Inkling 6.3 s -> 1.1 s).
* Scheduling: one request at a time, the loaded model's queue always first. Requests for another model wait until
  that queue is empty and the loaded model has been idle `switch_idle` seconds (default 20, so an agent's pause between
  tool calls does not cause a swap); then the oldest waiting request picks the next model. Force a switch by typing
  `load MODEL` in the daemon's terminal (`unload` frees the GPUs, `status`, `models`) or with
  `POST /v1/daemon/load {"model": ...}`; it happens after the running request, ahead of the queue.
  `GET /v1/daemon/status` shows the loaded model and the queue per model.
* The worker gets SIGTERM if the daemon dies (even `kill -9`), so it still saves its cache; a daemon started meanwhile
  waits for that worker to exit before loading. Stopping the daemon saves the loaded model's cache.
* Variants: an entry `{"name": ..., "variant_of": MODEL, "request": {...}}` is another name for a chat model's worker
  (no reload when switching between them) whose requests get the `"request"` fields they do not set themselves;
  `/v1/models` lists it after its model with `variant_of` and `request`.

## Pictures

All three models (Inkling-2-Mini, Qwen3.8, Qwen4) read pictures (PNG, JPEG, WebP via the system libwebp, BMP, GIF) in chat messages (OpenAI `image_url` parts, Responses `input_image`, as base64 `data:` URLs;
the server fetches no remote URLs) in user and tool messages:

```sh
./build/duet-server ... --vision ../models/Inkling-2-Mini/Inkling-2-Mini-Vision.strata          # Inkling
./build/duet-server ... --vision ../models/Qwen3.8-27B/mmproj-Qwen3.8-27B-BF16.gguf             # both Qwen files
```

* Towers (`vision.cu`): Inkling's (23 layers, 20 px patches, CLS, LayerScale, axial 2D rotary, 2x2 merge -> 2304) and
  Qwen3-VL's (mmproj `qwen3vl_merger`: 27 layers, 16 px patches, 2D rotary, 2x2 merge -> 5120). Weights stay in pinned
  host memory as fp16 and stream to one GPU a layer at a time behind the compute, so a tower holds no VRAM between
  pictures (scratch ~0.4 GB for a 1024-token picture, allocated per picture on the GPU with more free memory). Linear
  layers: cuBLAS fp16 x fp16 -> fp32; norms, rotary, softmax, residuals and the attention products fp32.
  vs a CPU fp32 reference of the same tower: row cosine >= 0.9999 (`vision_test`).
* Preparation: Qwen as the HF processor / llama.cpp mtmd (smart resize to multiples of 32 px, Pillow bicubic, no
  padding); Inkling as its processor (RGBA on the 8x8 checkerboard, 40 px cells, -1 padding). `--vision-max-tokens`
  (default 1024) scales larger pictures down.
* Prompt: each placeholder becomes the picture's tokens; a picture's row replaces the token embedding (Inkling: the
  normed embedding). Qwen gets the M-RoPE positions (temporal, row, column; interleaved sections 11 / 11 / 10) for the
  picture and text after it continues from its largest position + 1 (decode, MTP drafts and verify use the offset).
* Cache: picture tokens are keyed by a hash of the picture (and its token grid), so the prompt cache, parking, the SSD
  tier and shared prefixes work as for text, across conversations; encoded rows are also kept (LRU, 1 GiB), and a
  picture is only encoded when its tokens must be prefilled.
* Hermes agent: set `model.supports_vision: true` in `~/.hermes/config.yaml` (a custom endpoint is otherwise "unknown"
  and Hermes describes pictures through its auxiliary vision model instead). It then sends attachments and native
  `vision_analyze` / screenshot results as `image_url` data URLs in user and tool messages, re-sent byte-identical on
  later turns (`vision.replay_recent_images`), which the picture-keyed cache reuses.
* Measured: Qwen, 640x488 photo (300 tokens): encode 0.29 s; greedy answers identical to llama.cpp (same mmproj; a
  transcription identical, a 160-token description identical for its first 413 characters). 1024 tokens: 1.48 s (Qwen),
  1.14 s (Inkling). Inkling read the same page's headline, price and sub-headline correctly; follow-up turns reuse the
  cache (1817 of 1843 tokens).

## Media (images, video, speech)

The daemon also serves OpenAI's media endpoints, each backed by a worker of its own (built from source next to duet).
Every weight file, its source repository, size, licence notes and conversions: [docs/WEIGHTS.md](docs/WEIGHTS.md).

| Endpoint | Models (`models.json`) | Worker | Where |
| --- | --- | --- | --- |
| `POST /v1/images/generations`, `/edits` | `minimax-h3-image` (default), `krea-2-turbo`, `z-image-turbo`, `qwen-image-2.1-turbo` | stable-diffusion.cpp `sd-server` | GPUs |
| `POST /v1/videos`, `GET /v1/videos/{id}`, `/content` | `ltx-2.5` (default: LTX-2.5 distilled, video + audio), `minimax-h3` (HyperFlow H3 Flash, video + audio), `wan2.2-ti2v-5b` | `sd-server` (its async jobs) | GPUs |
| `POST /v1/audio/transcriptions` | `qwen3-asr-0.6b` (default), `qwen3-asr-1.7b` | llama.cpp `llama-server` | CPU (resident) / GPUs |
| `POST /v1/audio/speech`, `/v1/audio/voices` | `pocket-tts` (default, 27 voices), `qwen3-tts` (9 named speakers), `qwen3-tts-clone` (registered voices) | pockettts.cpp / qwentts.cpp `tts-server` | CPU (resident) / GPUs |
| `POST /v1/embeddings` | `qwen3-vl-embedding-2b` (text and images, 2048 dimensions) | llama.cpp `llama-server --embeddings` | CPU (resident) |

* A request naming a model of the endpoint's kind gets it; any other name (`whisper-1`, `tts-1`, `gpt-image-1`, ...)
  gets the kind's default (`"defaults"` in `models.json`). GPU models take turns with the LLMs exactly like LLMs do
  (the loaded model's queue first, `switch_idle`, `load MODEL` in the terminal): the LLM worker stops (saving its
  cache) and the media worker gets both GPUs. Resident models (`"resident": true`, the CPU speech and embedding
  models) run all the time next to whatever holds the GPUs, so voice turns and embeddings never swap models.
* Testing from the daemon's terminal (each runs in the background, through the same queue as API clients; files
  land in `cache/out/`, the path is printed):

  ```
  image [MODEL] [size=WxH] PROMPT                        e.g.  image qwen-image size=1536x1024 a poster that says DUET
  video [MODEL] [seconds=N] [size=WxH] PROMPT            e.g.  video seconds=2 waves on a beach at dusk   (-> .mp4)
  say [MODEL] [voice=NAME] [format=mp3|opus|wav] TEXT    e.g.  say qwen3-tts voice=ryan Hello there
  transcribe [MODEL] FILE                                e.g.  transcribe /path/voice.ogg
  ```
* Audio formats: speech comes back as `mp3` (shine encoder) or `opus` (Ogg, libopus), encoded by the daemon from the
  worker's WAV; `wav` / `pcm` (streamed) pass through. Uploads in Ogg Opus (voice notes) are decoded to 16 kHz WAV for
  the speech worker; `response_format` `text`, `verbose_json`, `srt` and `vtt` are made from its JSON.
* Generation settings beyond OpenAI's fields, for images (`/generations`, `/edits`) and videos alike, as JSON values
  or form fields: `negative_prompt`, `seed` (-1 random), `steps`, `cfg_scale`, `sampler` (`euler`, `euler_a`, ...),
  `scheduler`, `strength` (edits / image-to-video), and `sd_cpp_extra_args`: an object (or its JSON text) in
  sd-server's own per-request schema for everything else (`hires`, `vae_tiling_params`, `cache_mode`, `clip_skip`,
  `sample_params.custom_sigmas` / `eta` / `flow_shift`, skip-layer guidance, `moe_boundary`, ...). Named fields win over
  the same keys in `sd_cpp_extra_args`. sd-server's OpenAI image routes read only OpenAI's fields, so for images the
  daemon moves the settings into the `<sd_cpp_extra_args>{...}</sd_cpp_extra_args>` object sd-server reads from the
  prompt (merged into one the client wrote there); for videos they go over the model's `"defaults"` in the job.
  Load-time settings (weights, GPU placement, `--linear-scale`) stay in `models.json`. The turbo / distilled models run
  at `--cfg-scale 1.0`, where a negative prompt has no effect; a scale above 1 doubles the steps' cost.
* Edits (`/v1/images/edits`, `image[]` plus optional `mask`) need a model marked `"edits": true` in `models.json`: only
  `minimax-h3-image` (its Qwen3-VL-32B encoder carries the vision tower; `/v1/models` lists `"edits": true|false` on
  every image model, so clients can pick edit-capable models from it); refer to the inputs as `<Picture 1>`,
  `<Picture 2>`, ... in the prompt (768x768 in ~2 min with the model switch). A request naming another image model gets a 400 (Z-Image-Turbo is
  text-to-image only and its worker aborts on a reference image; Qwen-Image 2.1 can edit but needs its encoder's
  vision tower, `mmproj-Qwen3VL-8B-Instruct-F16.gguf` from Qwen/Qwen3-VL-8B-Instruct-GGUF via `--llm_vision`, not
  downloaded; Krea-2 edits need a community editing LoRA as well); one naming no image model goes to `minimax-h3-image`.
* Masked edits (`/v1/images/edits` with a `mask`) repaint the first image where the mask says and keep the rest, on
  any image model (inpainting: the image and mask go to sd-server's own job API as `init_image` / `mask_image`; its
  OpenAI route takes images as references only and refuses a mask). Either mask convention: with transparency it is
  OpenAI's (fully transparent = edit), without it black and white (white = edit). Output keeps the image's size
  (rounded down to a multiple of 32) unless `size` is given; `strength` defaults to 1 (masked area regenerated).
* Embeddings: OpenAI's request (`input`: a string or a list, `dimensions`, `encoding_format` `float` / `base64`)
  returns unit-length vectors. Qwen3-VL-Embedding reads each input inside a chat prompt whose system turn is a task
  instruction (the model's `"prompt"` template in `models.json`, with `{instruction}` and `{input}`); set it per
  request with `"instruction"` (default `Represent the user's input.`). Qwen reports 1-5 % better retrieval with a
  task-specific one on the query side, e.g. `"Retrieve passages that answer the question."`, with documents embedded
  under the default. An input may also be `{"text": ..., "image": <data URL or base64, or a list>}`; image URLs are
  not fetched. `dimensions` (64-2048) keeps the first values and renormalizes (the model is Matryoshka-trained).
  Token-id inputs are refused: clients that count tokens with OpenAI's tokenizer send ids (LangChain's
  `OpenAIEmbeddings` does unless `check_embedding_ctx_length=False`), which mean nothing to another vocabulary. Inputs
  up to 8192 tokens; ~100 tokens/s on the CPU (a short query in 0.25 s, an image in ~4 s), 3.7 GB of RAM idle.
* `steps` must be at least 2 (one step gives non-finite sigmas in most schedulers); `ays` fails on Z-Image-Turbo. The
  turbo models are tuned for `cfg_scale` 1 (2 already oversaturates them); raise it for Wan or undistilled models.
* Video: `POST /v1/videos` (`prompt`, `seconds`, `size`, optional `input_reference` image for image-to-video, and the
  settings above) returns a
  job at once; poll `GET /v1/videos/{id}` (`status`, `progress`) and fetch `/content` (MP4: H.264 + AAC, remuxed by the
  daemon to a standard `+faststart` file; needs the system `ffmpeg`, which sd-server also uses to encode).
* Measured (2x P100): MiniMax-H3-Image (20B, UD-Q4_K_XL, 6 steps, Qwen3-VL-32B Q2 encoder on the second GPU)
  1024x1024 in 42 s; Krea-2 Turbo (Q8_0) 113 s. LTX-2.5 distilled (22B Q4_K_M split over both GPUs, 8 steps with
  Lightricks' fixed distilled sigmas, Gemma 4 12B encoder at Q8_0): 864x480 with a soundtrack, 49 frames (2 s) in
  175 s. Its encoder must stay Q8_0: a Q4_K conversion loses the prompt (every clip becomes a generic talking person);
  the encoder and VAEs come from Lightricks' gated repo (licence accepted on Hugging Face, read token). MiniMax-H3 HyperFlow H3 Flash (14B Q6_K, 6 steps): 864x480 with a
  soundtrack, 56 frames (2.3 s) in 366-475 s. It needs `--linear-scale` /
  `--attn-scale` 0.0078125, without which fp16 overflows above ~512x288 (black frames); the undistilled pruned H3
  overflowed too and takes 20 steps (~19 min a clip), so it is not configured.
  Z-Image-Turbo 1024x1024 in 57 s (8 steps), Qwen-Image-2.1-Turbo 70 s;
  Wan2.2-TI2V-5B 832x480 2 s (33 frames, 20 steps) in 290 s, 640x352 2 s in 180 s through the API; Pocket TTS ~4x
  real time on the CPU, Qwen3-TTS ~2x on a GPU; Qwen3-ASR-0.6B on the CPU: a 4 s voice note in under 1 s.
* Workers to build once: `~/lcpp/sd.cpp` (`cmake -B build -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60`),
  `~/lcpp/pockettts.cpp` (`cmake -B build`, CPU), `~/lcpp/qwentts.cpp` (`cmake -B build -DGGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=60`); weights under `~/lcpp/models/media/`.

### Hermes agent

Declare duet once as a named provider (its models with their context and vision), then point the media tools at it.
Model names are duet's; any other name gets the kind's default. `/v1/models` lists the chat models plus the image /
video ones typed `image` / `video`, which Hermes keeps out of its chat model picker (and the embedding one, typed
`embedding`); the speech models are picked by
name below (all models: `GET /v1/daemon/models`).

```yaml
providers:
  duet:
    api: http://<duet-host>:8080/v1          # a LAN / local address needs no key
    default_model: qwen3.8-27b
    models:
      qwen3.8-27b:                { context_length: 131072, supports_vision: true }
      qwen3.8-27b-abliterated:    { context_length: 131072, supports_vision: true }
      inkling-2-mini:             { context_length: 131072, supports_vision: true }
      inkling-2-mini-abliterated: { context_length: 131072, supports_vision: true }
model:
  provider: duet
  default: qwen3.8-27b
image_gen:
  provider: openai
  openai: { provider: duet, model: minimax-h3-image }       # or krea-2-turbo / z-image-turbo / qwen-image-2.1-turbo
tts:
  provider: openai
  openai: { base_url: "http://<duet-host>:8080/v1", api_key: duet, model: pocket-tts, voice: alba }
  # GPU, higher quality (swaps the LLM out): model: qwen3-tts, voice: ryan / serena / vivian / aiden / eric / dylan / ...
stt:
  provider: openai
  openai: { base_url: "http://<duet-host>:8080/v1", model: qwen3-asr-0.6b }   # GPU: qwen3-asr-1.7b
```

Hermes sends pictures as `image_url` data URLs (attachments, screenshots, `vision_analyze`), voice notes as Ogg Opus,
asks speech as Opus (voice notes) or MP3, transcripts as `json` / `text`: all served as above. Image generation waits
for its turn on the GPUs (an LLM swap costs ~1 min each way); Hermes' image client has no read timeout.
Hermes has no setting for a custom video endpoint (its video providers are fal, OpenRouter, xAI and DeepInfra); the
OpenAI-style `/v1/videos` API above works from any OpenAI SDK.

## Limitations / next

* Qwen4-35B-A3B (GGUF arch `qwen4exp`) runs: 109 t/s decode (llama.cpp 41.6; 87 t/s at 500k context), 111-114 t/s
  fresh writing with MTP speculation through the server (llama.cpp 48), 251-270 t/s on edits (prompt lookup, verify of
  up to 16 tokens), 1550-1592 t/s prefill from 5k to 37k tokens (llama.cpp 598 at 512; fp16 GEMM tiles, two-half
  pipeline hiding the all-reduce, one-pass sparse attention, column-split DeltaNet scan), served as `qwen4-35b-a3b`. Q4_K /
  Q6_K weights are repacked at load for a mantissa-read GEMV. Pictures via `--vision mmproj-Qwen4-35B-A3B-BF16.gguf`
  (M-RoPE positions also for the sparse-attention indexer): [docs/QWEN4.md](docs/QWEN4.md).
  Unsloth's UD-Q4_K_XL also loads (split GGUF, IQ4_NL embedding and n-gram table, Q8_0 dense matrices, mixed
  Q4_K / Q5_K / Q6_K experts, MTP layer inside the pack): it loops less on long agent prompts (llama.cpp: reasoning
  closed in 14 of 16 samples vs 5 of 16 for Q4_K_M), decodes at 90 t/s and needs ~0.9 GiB more per GPU, so 262144
  context with MTP takes `--batch 1536` or less, and less again for full-size pictures (docs/QWEN4.md, "Unsloth
  UD-Q4_K_XL").

* One live sequence (requests are served one at a time; concurrent requests wait). Other conversations are kept as
  parked sequences in host memory and must match from their start or from one of their restore points (Qwen4 only;
  other engines need the whole record as a prefix; the system block is parked separately for that). Each parked record holds its whole prefix, so records of
  one conversation duplicate the shared part (the 4 GiB pool holds ~7 Qwen records of 6k tokens).
* Qwen at long context (stock Q6_K, 128k configuration): a 117.5k-token prompt prefills in 22 min (87 t/s; the fp32
  flash attention is quadratic), then decodes at 32 t/s with MTP; parked to disk (4.5 GB record) and reused in 9.4 s with
  identical output.
* Short prompt suffixes pay ~100 ms of launch overhead in the prefill path (eager launches).
* Speculation pays on predictable or copied text. On ordinary chat (DSpark acceptance ~0.45 greedy, ~0.1 sampled) it
  cannot: a verify costs 13.7 / 18.3 / 27.5 / 40.8 / 66 ms for 1 / 2 / 4 / 8 / 16 tokens against 11.2 ms per plain
  token, and drafting adds ~4 ms, so a 1-draft round at best ties two plain tokens. The policy decodes plainly and
  probes with single drafts (0–4 % below `--no-spec`). Beyond the second token most of a verify's extra cost is expert
  weights (distinct experts grow almost linearly with the tokens).
* Expert gate/up for tiles shared by several tokens costs about as much per token as single-token tiles (~4 µs per
  token-expert at 16 tokens, instruction-bound: nibble decode, activation reads and scales cost as much as streaming the
  weight). Kernels that keep the weights in registers and loop the tokens (activations staged in shared memory,
  decoded once per token group, 1–4 rows per activation load) all measured equal or slower; groups of 4 tokens instead
  of 2 from 7 tokens up is the only gain kept. GEMVs at 9–16 tokens cost ~1.7x those at 8.
* Decode is latency-bound: the weight reads (~2.35 GB per GPU per token) take about 40 % of a step. Fusing the attention
  merge into the attention kernel (last-block merge) and the router into the gate/up kernel (spin on a flag) both
  measured slower; prefetching the next projection's weights into L2 during the small kernels does not pay with the
  P100's 4 MB L2 (the prefetched lines are evicted by the GEMV's other rows before use). The SF4 gate/up kernel runs at
  ~36 µs per visit against ~29 µs for its loads alone; layouts that cut its shared-memory traffic gained under 5 %.
* 512-token prefill is bound by the fp16 expert GEMMs (~7–8 TFLOPS with 64-row tiles, 40 % of the HFMA2 peak: the
  fp16 partials go back to fp32 every 16-k scale block, ~25 % of the instructions); 32k prefill by flash attention (fp32,
  2.7 TFLOPS).
* Qwen: Q6_K, Q8_0, Q4_0 and F32/F16/BF16 tensors; no images.
* Images are not supported.
* Steering: only the projection ("ablate") mode with published edit files; no additive control vectors, no tool to
  derive directions here, and the capability cost per scale is unmeasured ([Steering](#steering-qwen4)).
