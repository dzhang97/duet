# Qwen4: status and what duet needs (2026-12-04, updated 2026-12-18)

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
  each, 128 wide; `per_layer_token_embd.weight` (160M rows, Q5_0, 88 bytes a row) is 14.1 GB in every GGUF. A lookup
  (16 rows per token), with a short conv and key / value / query norms.
* MTP: 1 layer (hybrid attention). Vision: the Qwen3-VL tower geometry duet already encodes (27 layers, 1152 wide,
  patch 16, 2x2 merge), output 2048. Tokenizer: GPT-2 BPE, pre-tokenizer `qwen4`; reasoning effort `xhigh` / `high`
  / `low` / `off`.
* Q4_K_M by part: experts 19.5 GB, n-gram table 14.1 GB, attention / GDN / shared experts 1.0 GB, embedding + head
  0.7 GB, hyper-connections 0.7 GB (BF16), indexer 0.03 GB. Without the table ~22 GB: it fits the two P100s.

## Support today (2026-12-03)

**duet runs Qwen4-35B-A3B** (`src/q4_engine.cu`, `q4_kernels.cuh`, `q4_prefill.cuh`; served by `duet-server` for arch
`qwen4exp`, daemon model `qwen4-35b-a3b`). Measured on 2x P100 with `Qwen4-35B-A3B-Q4_K_M.gguf`:

| | llama.cpp (2026-12-03, best of `-sm layer` / `tensor`) | duet |
| --- | --- | --- |
| Decode | 41.6 t/s | 109 t/s (9.2 ms; 104 before 2026-12-05, 87 at 500k context) |
| Decode with MTP speculation | 48 t/s (`-md mtp-...`, 3 drafts) | 119-121 t/s greedy with 1-2 drafts (`q4 spec`); server: fresh writing 111-114 t/s, edits (prompt lookup, up to 15 drafts) 251-270 t/s |
| Prefill, 4878 / 15754 / 37064 tokens | 598 t/s (pp512) | 1550 / 1592 / 1589 t/s (`q4` tool; 1442 / 1496 / 1464 earlier on 2026-12-05, 667 / - / 618 before); server 37k read 1537 t/s, 1590 with `--batch 3072` |

Accuracy (KLD of the next-token distributions vs llama.cpp `-sm tensor`): this model amplifies rounding differences
far more than Qwen3.8, so llama.cpp's own split modes disagree with each other by a lot. duet sits inside that spread:

| Prompt | llama.cpp tensor vs layer | duet vs llama.cpp tensor |
| --- | --- | --- |
| 450-token document | 0.034-0.039 (top-1 91-93 %) | 0.027 (top-1 91.1 %), PPL 7.236 vs 7.233 |
| 1050-token chat (eval 512+) | 0.156 (85.9 %) | 0.115-0.128 (86-89 %) |
| 4878-token chat (eval 4300+) | 0.241 (86.9 %) | 0.241 (86.7 %), PPL 58.1 vs 61.9 |

Re-checked 2026-12-04 after the decode / repack work (same references, llama.cpp `-sm tensor`): 450-token document
0.026 (top-1 91.1 %), 1050-token chat 0.131 (86.4 %), 4878-token chat 0.246 (86.8 %): unchanged within the spread.

The indexer matters beyond 2051 positions: with dense attention the 4878-token test drops to 84.2 % top-1, PPL 62.3.

Done: hyper-connections, Gated DeltaNet (sigmoid output gate), gated attention with the sparse indexer (decode and
prefill), MoE (256 experts + shared; each expert's rows split over the GPUs), n-gram block (table read from the
mmapped GGUF, rows requested together with MADV_WILLNEED, weights dropped from the page cache after upload so the
table's rows stay cached), chunked prefill (2048 tokens), checkpoints / parking / SSD prompt cache (restored state
reproduces greedy output exactly), Qwen4 chat template (effort xhigh / high / low / off, XML tool calls, tool role),
`qwen4` pre-tokenizer.

Speculative decoding (2026-12-04): the MTP block from the separate `mtp-*.gguf` drafts; verification of 2-8 tokens is
a graph-captured decode with M rows, and commit replays only the kept rows from the state saved before the round.
Verify rows match decode to KLD ~1e-7 for up to 4 rows (`q4 vcheck`); from 5 rows the multi-row kernels sum in another
order and isolated rows differ by 1e-4-1e-2 (a near-tied expert choice flipping), so a long greedy run can leave plain
decoding's path at a near-tie (with 3 / 7 drafts it did after 112 / 72 tokens on a 451-token document; 1, 2 and 15
drafts stayed identical over 256). MTP acceptance matches
llama.cpp's (55 % vs 58 % per draft token with 3 drafts; the first draft alone ~94 % on code). A round with one draft
costs 18.5 ms (draft ~1.1 ms, verify of 2 tokens ~17 ms) against 13 ms for one decode step: +35 % over plain decoding.

The verify GEMV (`k_gvx`, M = 2-8 rows sharing each weight load) uses k_gv's lane layout with the rows staged in
dynamic shared memory; the previous kernel staged 32 KB statically (2 blocks per SM) and cost 2x a one-row GEMV, the
new one ~1.05-1.15x at M = 2 (LM head 1777 -> 670 us). Split-K only where K is long (hyper-connection down, 8192): the
partial-sum kernel costs more than it saves on K = 2048.

GEMV efficiency (2026-12-04 ablations, 2x P100): the one-row GEMVs reach 150-280 GB/s against ~600 GB/s for a plain
coalesced read; they are issue / latency bound, every piece costs (Q4_K, 75 MB: loads alone 548 GB/s, + scale decode
476, + dot math 408, everything 295). Tried without an end-to-end gain: 16-byte-aligned loads (Q6_K padded to 224-byte
blocks, one uint4 Q4_K header load: the load pattern alone goes 260 -> 410-560 GB/s, the full kernel not at all),
weights built from mantissa bits instead of int -> float conversion, byte-permute dequant (+25 % on a Q6_K microbench,
slower for Q4_K), branch-free scale decode, unrolled / software-pipelined block loops, quarter-warp layouts, and reading
each distinct expert once across the verify tokens (no gain even at full overlap: the expert GEMVs are not bandwidth
bound). The P2P all-reduce itself is 8-10 us; the rest of its profiled 24-33 us is waiting for the other GPU.

Context: each 128k costs ~0.8 GiB per GPU. With MTP (speculation) and the vision tower: 256k leaves 1.1 GiB per GPU
(the daemon's setting; a picture's encoder scratch is ~0.4 GB), 384k only 0.30 GiB, 512k does not fit (since the weight
repack and the p3 head). Without MTP (`--no-spec`) 512k fits with 0.74 GiB free. Decode by position (before the weight repack): 92 t/s at
the start, 84 past 2k (the indexer engages), 82 at 131k, 78 at 500k (87 after the repack; was 40: the top-512 selection ran in one block, ~1 ms per attention layer
at 500k). Past 8k positions the selection runs over 112 blocks (k_sel_*: three radix histogram passes whose last
block stores the digit, block counts, in-order write: the same key list, bitwise) and the scoring uses 8 lanes per
pool in the same reduction order; shorter contexts keep the one-block kernel (graphs captured per variant).

Repacked weights (2026-12-04): Q4_K and Q6_K matrices are rewritten at load within each row (so row pointers, expert
strides, row views and the prefill GEMM keep working): WF_Q4R = a Q4_K row as [all qs][all block headers] (the same
bytes), WF_P3 = a Q6_K row in the Qwen3.8 engine's p3 layout, padded to 16 bytes (+6.7 % on the 256-wide expert-down
rows). k_gq reads them: a lane per 32-weight chunk (several rows per warp at K = 256), x staged once per block in the
format's consumption order, pre-scaled and rotated, quant fields read in place as mantissas of 2^23 (exact products),
the next row's weights loaded before the current row is reduced, 512-thread blocks for Q4R rows of K >= 1024. Per
call vs k_gv: expert down 31-34 -> 13 us, expert gate/up 34 -> 21, GDN qkv + z 37-41 -> 26-27, output projections 15 ->
14. Everything is repacked but attn_v (256 rows). Load +6 s (conversion on all cores). KLD vs the ggml-block path
0.018 (rounding noise); Q4_NO_REPACK=1 restores it.

Decode fusions (2026-12-04): the all-reduce kernel also sums the MoE slots, applies the hyper-connection combine and
the next mixer's RMS norm; one kernel for low-rank SiLU + up projection + stream mix; the MoE activation applied while
staging the down projection's input; router + shared-expert gate in one GEMV with a rank-based top-k; GEMVs that
share an input launched together; the 260 x 8192 mixer down projection split over K with the consumers summing the
partials; one-launch argmax. ~1150 -> ~660 kernels per token. The LM head is converted at load to the Qwen3.8
engine's p3 layout (k_qgemv / k_vgemv: ~450 GB/s against ~280). Q4_NO_FUSE=1 restores the separate kernels; the KLD
between the two paths (0.029 on a 1050-token chat) equals that of changing only the prefill chunk size (0.032):
rounding noise, which this model amplifies.

Pictures (2026-12-04): `--vision mmproj-Qwen4-35B-A3B-BF16.gguf` (qwen3vl_merger: 27 layers, 1152 wide, output 2048,
no deepstack layers; the existing Qwen3-VL tower, which matches its CPU fp32 reference at cosine >= 0.9992). Picture
prompts carry interleaved M-RoPE positions (sections 11 / 11 / 10, as llama.cpp's IMROPE) through prefill: attention
q / k, the indexer's queries, each pooled indexer key at its block's first member (a device table of the prompt's
positions, so pools across chunk boundaries are right) and the MTP layer's keys; decode, drafts and verify use the
offset (pools completed in decode start on text with this template). The n-gram block maps picture tokens to
`ple.image_token_id`. Checked against llama.cpp's server on the same prompts (identical prompt lengths, 439 / 244
tokens; same descriptions and answers), and with six pictures (2081 tokens, past the indexer threshold) plus a
follow-up turn from the cache. Prompt lookup drafting stops at picture placeholders (it used to draft their negative
keys after a repeated phrase: an out-of-bounds embedding read); the engine now rejects out-of-vocabulary tokens in
decode / verify.

Prefill (2026-12-05; 37k-token read through the server 618 -> 1403 t/s, the q4 tool 1464). Profile at 4.9k tokens
before: GEMMs 74 % (fp32, 2.5-5 TFLOPS), attention 10 %, GDN scan 7 %, the all-reduce waits ~12 % of the span.
* GEMM (`k_hgemm_db`): fp16 operands as k-pairs (half2 = (k, k + 1) for X and W, so one HFMA2 is two multiply-adds of
  one output, no operand duplication), fp32 accumulation every 32 k, 64 x 128 tiles, two shared-memory stages. Q4R and
  BF16 rows are unpacked with 16-byte loads and byte permutes straight into half pairs ((1024 + q) as a half mantissa,
  then (h - 1024) * ds - dm): the per-byte loads of the fp32 path were 40 % of the kernel. ~10 TFLOPS on the dense
  shapes (fp32: 4.5). Expert tiles are 64 rows, an expert's remainder of <= 32 rows gets a 32-row tile.
* All-reduce in fp16: P2P runs at 5.2 GB/s per direction on this board (both directions at once cost nothing extra;
  staging through pinned host memory, Scream-P100's way, is slower here: 3.2 GB/s). Both GPUs add the same two rounded
  halves, so the replicated residuals stay identical.
* Sparse attention (`k_att_pf`): the prompt used the decode kernel per token (32 splits x 8 heads x 256 partials per
  token written and merged, ~17.7 us per token and layer); now one block per (token, split of 4) over 128-key tiles:
  scores with two keys per thread, online softmax with a warp per head, P V with each V byte unpacked once for the 8
  heads: ~5.7 us.
* GDN scan (`k_gdn_scan_w`): each value column of the 128 x 128 state evolves on its own, so a warp owns 4 columns and
  reduces over row groups with shuffles (128 blocks instead of 16 heads, no block barriers per token), inputs staged
  per 16 tokens: 5.85 -> 2.65 ms per layer and 2048-token chunk. It is now issue / latency bound (~0.7 ms is the issue
  floor of this formulation); the chunked (WY) form would turn it into matmuls (Scream-P100 found theirs slower).
* GDN conv computed 16 tokens per thread across the grid; the residual combine after each all-reduce also writes the
  next mixer's normed streams.
KLD vs llama.cpp after all of it: 4878-token chat 0.228-0.266 (fp32 0.246; the spread is this model's rounding
amplification), 1050-token chat 0.123 (0.131), 451-token document 0.029 (0.027). Switches for the old paths:
`Q4_F32GEMM`, `Q4_AR32`, `Q4_ATTPF=0`, `Q4_SCAN2`, `Q4_CONVSEQ`, `Q4_TILES64`, `Q4_HCSPLIT`.

Verify and prefill, second pass (2026-12-05):
* Verify up to 16 tokens (was 8): prompt-lookup rounds draft up to 15. Rows past 8 run the dense GEMVs and the LM head
  in two passes; the hyper-connection down projection splits K 16 ways (staged rows <= 32 KB); `k_gvx` has 12 / 16-row
  variants; `k_hc_upmix` for more than 4 rows is `k_hc_act` (the low-rank activation once per row; every one of the
  256 blocks restaged it before, and `k_hc_upmix<5..8>` spilled 128 bytes) + `k_hc_upmix_g` (groups of 4 rows per
  decoded column). Verify ms for 1 / 2 / 4 / 8 / 16 tokens: 11.45 / 16.64 / 21.48 / 36.84 / - -> 11.1 / 14.5 / 20.2 /
  32.2 / 57.0. Edits (sbench: rename in a Python file, heading change in a Markdown file) 200-208 -> 251-270 t/s.
* Expert routing `k_route_t`: one warp; the smallest of 8 group maxima bounds the 8th-largest probability, so only the
  experts above it are ranked (the 256 x 256 comparisons of `k_route_r` ran on one SM: 10.4 -> 6.0 us, ~20 us in the
  graph). Bitwise the same picks and weights (checked on 4096 rows with ties). Decode 9.67 -> 9.2 ms.
* Tried without a gain: register-blocked dense GEMV (2 matrix rows per warp step, each x load used twice): the dense
  multi-row GEMVs are within 2-4x of the fp32 FMA floor, not shared-memory bound; a one-block all-reduce + combine +
  norm for 2-4 verify rows (decode's `k_ar_post` generalised): slower than the separate kernels.
* Prefill pipeline: each chunk runs as two halves; the mixer per half (A's all-reduce runs under B's mixer), combine
  + mix per half, the routed experts over the whole chunk (per-half experts doubled the 32-row remainder tiles and
  cost more than the overlap saved), then shared expert + sum per half so A's all-reduce starts under B's.
  `ar_start` / `ar_finish` keep per-half events and receive-buffer quarters. `Q4_PIPE=0`: the sequential loop.
  37k 1464 -> 1554 t/s with the next item.
* `k_hc_inj`: the hyper-connection down projection's 4 injection rows by one warp per token; the GEMM keeps the 256
  low-rank rows (a third 128-column tile for 4 rows cost 46 % of the call). `Q4_HCINJ=0`.
* Indexer: `k_idx_score_t` (16 query tokens staged once, a pool per thread streaming its keys; the per-token blocks
  were all staging), `k_idx_select` with 256 threads a row (22 % faster, same keys). `Q4_IDXT=0`.
* The n-gram rows of a chunk gathered on 8 host threads (55-70 -> 18 ms per 2048 tokens; the server calls the engine
  per chunk, so the gather was not hidden): server 37k read 1479 -> 1540 t/s.
* Hyper-connection up rows stored [d][stream] (the 4 gates of an output adjacent); the prefill GEMM forms the stream
  mix in its epilogue (no gate rows written and read back). Bitwise the same outputs everywhere.
* KLD: 4878-token chat 0.270 (top-1 87.0 %; the same test spans 0.266-0.307 across chunk sizes and split-K orders),
  15.6k-token prompt 0.0182 (top-1 94.8 %) against 0.0195 (93.5 %) for the earlier path.
* Chunk size: `--batch 3072` gives 37k reads of 1590-1596 t/s through the server, but at 256k context with MTP and
  vision a 1024-token picture no longer fits (the encoder needs 325 MiB at request time). The daemon uses `--batch
  2560`: 37k / 45k reads 1581 / 1580 t/s (2048: 1537), one 1003-token picture and six pictures (4710 tokens) plus a
  follow-up turn work; peak use 16047 of 16280 MiB per GPU (~230 MiB headroom; 2048 leaves ~0.45 GiB more).

The dense Qwen4 (`ffn_gate_inp` absent, llama.cpp added the path on release day) is the
same engine with a dense FFN.

llama.cpp before 2026-12-03 (`-p100`, `-merge`, upstream 11-23) cannot load the released GGUF: unknown pre-tokenizer
`qwen4`. Today's upstream is built in `~/lcpp/llama.cpp-qwen4` (worktree of `~/lcpp/llama.cpp`, CUDA sm_60).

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

## Long context (checked 2026-12-18)

Decode logits vs llama.cpp (upstream 2026-12-03, `-sm tensor`, f16 KV) on 512 assistant tokens of a real 199k-token
Hermes conversation, `q4 acc` against `llref` built on the Qwen4 llama.cpp (the `llref` in `build/` links
llama.cpp-p100, which has no Qwen4; llama.cpp needs `LLREF_UBATCH=512` at 168k to fit):

| Window starts at | mean KLD | p99 KLD | top-1 | PPL llama.cpp / duet |
| --- | --- | --- | --- | --- |
| 70,275 | 0.0041 | 0.053 | 98.8 % | 1.3013 / 1.3018 |
| 119,205 | 0.0339 | 0.489 | 94.0 % | 1.9403 / 1.9818 |
| 168,599 | 0.0046 | 0.049 | 98.2 % | 1.3149 / 1.3188 |

So nothing degrades with position (8-bit KV, the multi-block top-k past 8k, rope at 168k). Caveat for such tests: the
model predicts only its own turns well. On the same conversation (positions 15k-21k) assistant tokens score PPL 2.1,
system / tool-schema text 200 and tool results ~4000 (top-1 20-28 %, `<|endoftext|>` often the argmax), in llama.cpp
as in duet; even the template's own "You may call one or more functions..." scores 0 % top-1 right after
`<|im_start|>system\n`. README text alone scores PPL 7-9.5; `<|im_start|>system\n` in front of it 34. KLD windows
must therefore sit on assistant text (the 4k / 32k windows on tool text gave KLD 0.5-0.8 with PPL ~2000 on both sides).

The looping seen with Hermes (reasoning that repeats "Making the call." / "I'm providing the answer now." without
ever closing `</think>`) is the model: on the 197k-token prompt that once ran 65,040 tokens to the context limit, 2 of 3
samples (temperature 1.0, top-k 20) looped within 16k tokens, and it is no better at 70k (the same question with 127k
tokens of older history removed: 4 of 6 samples still reasoning at 4096 tokens, vs 3 of 6 at 197k) or with
`presence_penalty` 1.5 (5 of 6). It does depend on the quantization: see "Unsloth UD-Q4_K_XL" (Q4_K_M loops far
more often than UD on this prompt). The server's reasoning guard ends such loops (README, "Reasoning loops"): with it,
4 of 4 samples of that prompt finished (two closed by the guard at 10-12k reasoning tokens, then a correct answer or
a sensible tool call; two finished on their own), and none of 6 unrelated long-reasoning prompts (code with a review
pass, number theory, primes, an itinerary, a red-black tree trace, a recurrence) triggered it.
`q4 nll` (prefill, then decode with per-bucket NLL / top-1, `Q4_VERBOSE` per token) is the tool for such checks.

## Fixed 2026-12-17: prefill chunks of 2-17 tokens used stale hyper-connection coefficients

Since c1d19ee (2026-12-05) `hc_pre_m` took the verify path's fused small-row route (`hc_down` + `upmix_m`) for any
M <= VMAX (17). That route leaves the low-rank / injection coefficients in the split-K partials `LIP`, which the verify
combine (`hc_combine_norm`) reads; the prefill combine (`hc_post_norm_m` / `hc_post_m`) reads `LI`, which still held
the rows of the last prefill chunk of more than 17 tokens. So every short prefill (a follow-up of a few tokens after a
cache hit, or the two pieces a short suffix is split into at the last-message checkpoint) mixed its residual streams
with another chunk's coefficients: from the same conversation's previous long chunk, or, after a switch, from the
other conversation. Symptoms: replies that ignored the newest message (asked "And the smallest?", it answered the
previous question again), a reply opening with a second `<think>`, mid-sentence starts, and output that depended on
which conversation ran before. Found by bisecting per-layer hashes of identical restored states (KV, scales, pooled
keys, recurrent state and tail tokens bit-identical; the residual after layer 0 differed, the mixer output did not).
Now only callers that combine from `LIP` (verify) or need no combine (MTP catch-up, the verify LM-head pre-mix) take
the fused route; prefill always writes `LI`. Check: the same request after a restore gives bit-identical output
whatever ran before (four histories), and a cold full prefill agrees with the cached path except for ordinary
rounding drift.

## Unsloth UD-Q4_K_XL (2026-12-18)

Status: duet loads and serves `models/Qwen4-35B-A3B-UD/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (commit
750ce34), but the daemon (`models.json`, `qwen4-35b-a3b`) still runs the ggml-org Q4_K_M at `--ctx 262144 --batch
2560`: with UD that configuration does not load, and no tested UD configuration yet has 262144 context, MTP and
full-size pictures together (see Memory below; the choice of what to give up is open, item 8 of "Next").

Why: the looping above depends on the quantization. On the 197k-token prompt in llama.cpp (temperature 1.0, top-k 20,
8 samples per file and KV type, 16k-token cap, the server's loop criteria applied offline), Unsloth's
`Qwen4-35B-A3B-UD-Q4_K_XL` closed `</think>` in 14 of 16 samples (f16 KV 8 / 8, q8_0 KV 6 / 8), the ggml-org Q4_K_M
in 5 of 16 (2 / 8, 3 / 8; Fisher p = 0.003). The KV type mattered less (loops 3 of 16 with f16 vs 9 of 16 with q8_0,
p = 0.07), and removing earlier looped reasoning from the history changed nothing measurable. In duet with UD (8-bit
KV, `--no-loop-guard`, 16 samples, seeds 1000-1015): 10 closed the reasoning and gave the correct answer, 3 looped, 3
were still reasoning at the cap; in line with llama.cpp on the same file (6 / 8, p = 0.22 against 14 / 16; 0.16
against Q4_K_M's 5 / 16).

The file differs from the ggml-org one in ways duet had to learn:

* Split GGUF (`-00001-of-00002.gguf`, 24.7 + 11.5 GB): `Gguf::open` reads `split.count` parts; each tensor records its
  part (the n-gram table is in the second one and is mmapped from there).
* IQ4_NL token embedding and n-gram table (`k_embed<20>`, the IQ4_NL branch of `ple_gather`); Q8_0 embeddings too.
* Q8_0 attention, GDN (`ssm_out`, `ssm_beta_alpha`, `attn_qkv_gate`), shared experts and hyper-connection matrices.
  Q8_0 rows of the projections (not the hyper-connection mixers, which stay ggml Q8_0 for the fused kernels) are
  repacked at load to `WF_Q8R` (per row: the K int8 values, then the K / 32 fp16 scales; exact) for
  16-byte loads in the GEMVs and the GEMM tile loader. The fused hyper-connection kernels (`k_hc_upmix`, `gvx` down)
  take Q8_0 as well as BF16.
* Mixed expert formats: per layer the routed gate / up are Q4_K or Q5_K and down Q5_K or Q6_K, the shared expert Q8_0.
  `gv_moe` launches the routed slots and the shared slot separately (the shared one on a side stream, concurrently),
  `slot0` / `nsl` in `GV` select the slot range.
* MTP layer embedded (`blk.40`, `qwen4exp.nextn_predict_layers` = 1): the server uses the pack itself when no
  `mtp-*.gguf` is beside it. Its hyper-connection matrices are Q5_K, widened to BF16 at load (no fused Q5_K path).

Results: KLD against llama.cpp on the same file 0.0281, top-1 94.7 % (assistant window at 22,903; Q4_K_M against its
llama.cpp on the same window 0.0275 / 94.5 %); Q4_K_M logits bit-identical to before (4.5k-position dump).
Decode (`q4 bench`, 512 tokens) 90 t/s vs 109 for Q4_K_M; through the server at 197k context with MTP 86.5 t/s on the
loop prompt; prefill of the 197k prompt 1083 t/s at `--batch 1536`. Q8_0 repacking took decode from 78 to 88 t/s,
the shared expert on a side stream and 8-byte loads in the Q5_K rows to 90. What is left of the gap: the Q8_0 GEMVs
(attention, GDN, shared experts; `k_gv<WF_Q8R>`, one row per warp) and the Q5_K experts, which have no repacked path.

Memory: UD costs ~0.9 GiB more per GPU than Q4_K_M (Q8_0 dense matrices, Q5_K / Q6_K experts; the n-gram table stays
in host memory). At 262144 context `--batch 2560` does not load; 2048 loads without room for the speculation graphs
(the server then runs without MTP); 1536 leaves 0.39 GiB free with MTP, vision and steering, but a 1024-token picture
is then refused ("needs 325 MiB, 19 MiB free": the vision tower's weights and workspace come out of that). For
pictures, MTP and 262144 together the batch has to go to ~512-768, or the context to ~229k at batch 1024 (unmeasured
with a picture); the daemon still runs Q4_K_M.

| Configuration (MTP on) | free per GPU |
| --- | --- |
| UD, 131072, batch 2560 | 0.76 GiB |
| UD, 180224, batch 2560 | 0.44 GiB |
| UD, 229376, batch 1024 | 0.82 GiB |
| UD, 262144, batch 1024 | 0.62 GiB |
| UD, 262144, batch 1536 | 0.39 GiB |

How it was checked (repeat these after any change to the paths above):

* Q4_K_M unchanged: `q4 dump <Q4_K_M> ids.txt out.bin 4500` before and after, `cmp` (bit-identical).
* Accuracy: `q4 acc <UD> ids.txt ref.bin 24576` against a reference from `llref` built on llama.cpp-qwen4
  (`g++ -O2 -std=c++17 tools/llref.cpp -I$Q/include -I$Q/ggml/include -L$Q/build/bin -lllama -lggml -lggml-base
  -Wl,-rpath,$Q/build/bin`, `Q` = the llama.cpp-qwen4 checkout), window on assistant tokens (see "Long context").
* Speed: `q4 bench <model> 512`; per kernel `nsys profile -t cuda --cuda-graph-trace=node` then
  `nsys stats -r cuda_gpu_kern_sum -f csv` (`cuda_gpu_trace` for per-launch grid sizes).
* Loops: the 197k prompt (as token ids) to `/v1/completions` with `return_tokens: true`, a seed per sample, server
  started with `--no-loop-guard`; the prefix cache reuses the prefill, so samples after the first cost only their
  decode. Each sample is classified offline with ThinkGuard's criteria (answered = `</think>` emitted; loop = the
  line / 16-gram repetition thresholds fired first; unfinished = neither by the cap).
* Memory: start the server with the exact daemon arguments and read `GPUn: ... free` and `speculative on/off` in its
  log, then send a 1024-token picture: free memory after load is not the whole story (see below).

Lessons:

* Estimating memory from the file's tensor sizes said +0.4 GiB per GPU for UD; loading showed +0.9. Measure by loading.
* `speculative off` in the ready line means the speculation graphs (~0.45 GiB) did not fit; the server says nothing
  else, so check that line when changing `--ctx` / `--batch` or the model.
* The vision tower's per-picture workspace (325 MiB for 1024 tokens) is allocated at request time from what the
  engine left free, so a configuration can load with vision on and still refuse every large picture.
* Loop rates need many samples: 16 per arm separated Q4_K_M from UD (p = 0.003) but not clearly the KV types (3 vs 9
  loops of 16, p = 0.07). Duet and llama.cpp on the same file agree within that noise (10 / 16 vs 6 / 8).

Fixed on the way: when capturing a CUDA graph failed (out of memory while building the speculation graphs) the stream
stayed in capture mode, so the next request and SIGTERM hung. `capture()` now ends the capture on every stream,
destroys the partial graphs and clears the error; the server continues without speculation.

## Next

1. Per-launch fixed cost, not bytes, is what is left: ~660 kernels per token, most 5-15 us. One-row k_gq launches cost
   ~8 us fixed (k_gv ~6.5), which keeps attn_v (256 rows) on ggml blocks. Tried 2026-12-04 and dropped: the
   hyper-connection matrices (BF16, ~680 MB per token on each GPU) as 8-bit rows (fp32 scale per 32): half the bytes,
   but the down projection (11.7 vs 10.4 us) and the up + mix kernel (11.7 vs 10.5) are no faster, decode unchanged,
   and KLD vs BF16 0.117 (top-1 89 %), 4x the rounding-noise floor. Splitting them over the GPUs needs two more
   exchanges per mixer (~8 us each, 162 per token) for ~0.8 ms of reads. Launches themselves are cheap (160 extra
   empty kernels in the decode graph: +0.15 ms), so merging kernels buys little; the time is the dependency chain
   inside each one (stage x, load weights, reduce). Levers: run independent GEMVs on parallel graph branches (a few %),
   or a persistent decode kernel that prefetches the next step's weights (large rewrite).
2. Prefill (profile at 37k tokens after the second 2026-12-05 pass; GPU0 busy 98 % of the span): GEMMs 63 % (~10
   TFLOPS dense, ~7.5 on the expert tiles; the fp32 flush interval is not the limit: 64 / 128 k gain 2-3 %), sparse
   attention 9 % (fp32, ~2.8 TFLOPS), GDN scan 6.5 % (low occupancy: 128 blocks), hyper-connection elementwise 6 %
   (at the DRAM floor for fp32 [M][4][D]; the normed streams in fp16 would halve it), indexer 5 %, MTP catch-up 1.2 %.
   Left: fp16 normed streams, the scan of half B overlapping half A's GEMMs (a second stream per half), fp16 attention.
   Smaller items left (each <= ~1 %): `k_hc_inj` with 4 tokens per warp (the injection weights are re-read from L2
   per token, 240 ms at 37k); `k_idx_score_t` still converts each key half separately (keys as fp32 in shared
   memory need 16 KB more than fits beside the queries); `k_idx_select` is latency bound (many syncs per row, not
   atomics or the bin scan; the staged-in-shared variant was slower at 1 block per SM); the server's per-chunk calls
   still leave the ~18 ms n-gram gather of each chunk unhidden (an engine call over the whole span with a stop
   callback, or a gather of the next chunk on a host thread, would hide it).
3. Writing (fresh prose 111-114 t/s vs Scream's 121): the verify path for 2-4 tokens still runs ~120 more kernels than
   decode (separate Q / K and QKV / Z GEMVs, BE / AL as two GEMVs, the GDN conv / prep / scan / out chain, slot sum,
   all-reduce + combine as separate launches); a 2-token verify costs 14.5 ms against 9.2 for a decode step. A
   decode-style fused verify for M <= 4 is what MTP needs to pay more than ~8 % on prose (target: 2 tokens ~12 ms).
   Dead ends: the one-block all-reduce + combine + norm over M rows (slower), register-blocked dense GEMV (no gain).
   The MTP draft step costs 1.34 ms, 0.47 of it the full-vocabulary LM head.
4. Memory: `--batch 2560` (daemon) leaves ~230 MiB per GPU at the peak of a 1024-token picture at 256k context; 3072
   (+0.6 % more read speed, 1590-1596 t/s) does not fit a picture. fp16 normed streams (item 2) would shrink the
   prefill buffers (~570 KB per chunk row now) and make 3072 fit; so would ~192k context.
5. Not measured yet: prefill with the power limit raised (`sudo nvidia-smi -pl 250`; clocks sit at ~1.18-1.23 GHz of
   1.33 under the 125 W cap, so ~+10 % expected, less for decode). UD-Q4_K_XL: items 8 and 9.
6. Caveat: the chunk's n-gram rows go through one pinned host buffer (`h_ple_m`) that a multi-chunk `prefill` call
   refills while the previous chunk's upload may still be queued. Safe today only because kernel launches block once
   the launch queue fills (checked: identical logits with a sync after every chunk); double-buffer it with an event
   before relying on deeper host run-ahead.
7. Steering / runtime abliteration: implemented 2026-12-17 (README "Steering (Qwen4)") as the projection mode with
   published edit files (OpenUncensored's `edit.safetensors`: per writer `B` [2048, k], `s`). The writers of a sublayer
   share `B` and `s`, so `W' = W - s B B^T W` on all of them equals `out -= S s B (B^T out)` on the all-reduced sublayer
   output before the hyper-connection combine, one projection for the 4 streams. Placement: `k_ar_post<true>` (fused
   decode all-reduce + combine + norm; the `<false>` instance has no steering code, 38
   registers, 0 spills),
   `k_steer` before `hc_post` (unfused decode) and before the multi-row combines (verify `hc_combine_norm`, prefill
   `hc_post_norm_m` / `hc_post_m`), all with the decode reduction order (256 threads, float4 at t and t + 256, fmaf
   chains, warp sums in order). Coefficients `S s` per sublayer live in device memory (`steer_coef`), set by a
   stream-ordered copy, so captured graphs stay valid; a null basis = off; MTP blocks are not steered.
   Results: no file / scale 0 bit-identical to the old build (2.6k-position logit dump); layer 8 output vs CPU
   reference of the projection 4.9e-08 (layer 7 untouched, exact); scale 1 vs 0 on neutral text KLD 0.10, top-1 85 %,
   PPL 8.61 -> 9.45; prefill vs decode under steering KLD 0.010 (unsteered 0.011); `vcheck` 1-4 rows ~1e-10 steered,
   5-16 rows within the unsteered spread (2 top-1 flips of 544 rows at near-ties); decode 109.7 / 108.9 / 106.2 t/s
   (no file / scale 0 / scale 1), prefill unchanged. Cache keys (live, checkpoints, parked, disk `DUETREC2`) carry
   `hash(file) ^ f(scale)`; 0 -> 1 -> 0 -> 1 -> 0.5 alternation reproduces each answer from its own cache.
   Not done: additive control vectors, a direction-extraction tool (`q4 resid`), per-effort directions, and a
   capability sweep over scales (the published s = 1.5 overshoots: the component is reversed, x-0.5 at scale 1).

8. UD-Q4_K_XL in the daemon (open): pick what to give up at 262144, then confirm with the daemon's arguments and a
   1024-token picture before editing `models.json` (it takes effect on the daemon's next load of qwen4). Candidates:
   `--batch` ~768 (keeps 262144; prefill slower, how much unmeasured), `--ctx` ~229376 at `--batch` 1024, or no
   full-size pictures at `--batch` 1536. Also unmeasured: Q4_K_M prefill on the same 197k prompt (UD did 1083 t/s at
   batch 1536), needed to state UD's prefill cost.
9. UD speed: decode 90 vs 109 t/s. The Q8_0 GEMVs read one row per warp (`row_q8r` / `rowx_q8r`); several rows per
   warp or a `k_gq`-style kernel for Q8R is the next step, then a repacked Q5_K expert format. Prefill: the
   injection kernel `k_hc_inj` needs BF16 hyper-connection down matrices (`m.down.fmt == WF_BF16` in `hc_pre_m`), so
   UD's Q8_0 ones take the generic GEMM path; a Q8R `k_hc_inj` would close that. The MTP layer's Q5_K mixers are
   widened to BF16 at load (memory, not speed).

Measured against Scream-P100 (Megla123/Scream-P100, a Pascal fork of Strata's split engine; their numbers are
self-reported single runs at 125 W, UD-Q4_K_XL, 768k profile), 2026-12-05 after the second pass, also at 125 W:
reading a ~36k prompt 1594 t/s there vs 1581 here through the server (daemon `--batch 2560`; 1537 at 2048, 1403 in the morning),
edits 230 / 241 vs 251-270 t/s (verify of up to 16 tokens), fresh writing 121 vs 111-114 t/s (MTP 4 drafts + prompt
lookup there; here a 2-token verify costs 14.5 ms against 9.2 for a decode step, so MTP pays ~+8 % on prose: the
verify path still runs unfused multi-row kernels where decode has fused ones).

Expert offload to system RAM (asked 2026-12-03): not useful for this model. Context is not VRAM-bound: only 10 of 40
layers keep KV, 1 KV head per GPU, so a token costs ~6 KB per GPU (8-bit KV + pooled indexer keys); at 131072
context each GPU has 12.5 GiB allocated and 2.75 GiB still free (room for ~550k tokens). Moving the experts out
(19.5 GB) does not fit the 15 GB of RAM, so they would stream from the SSD; even from RAM, the 320 expert uses per
token (~610 MB) over PCIe (~12 GB/s per GPU) cap decode near 30-40 t/s, vs 67 resident. Weights are read-only, so
"moving" instead of copying saves RAM, never VRAM. Worth it only for MoE models larger than 32 GB (e.g. Qwen4 at Q8_0,
59 GB) with a RAM upgrade, keeping the frequently routed experts resident.
