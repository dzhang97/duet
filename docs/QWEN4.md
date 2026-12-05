# Qwen4: status and what duet needs (2026-12-04)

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
| Decode | 41.6 t/s | 104 t/s (87 at 500k context) |
| Decode with MTP speculation | 48 t/s (`-md mtp-...`, 3 drafts) | 124 t/s greedy with 1-2 drafts (`q4 spec`); through the server 104-114 t/s (greedy code), 102 (prose), ~93 (temperature 1) |
| Prefill, 2112 / 4878 / 15754 / 37064 tokens | 598 t/s (pp512) | 1325 / 1442 / 1496 / 1464 t/s (before 2026-12-05: 630-640 / 667 / - / 618) |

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
Greedy speculative output is identical to plain greedy decoding (checked for 1-7 drafts); MTP acceptance matches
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
2. Prefill (profile at 15.7k tokens after the 2026-12-05 work, GPU0 kernel time): GEMMs ~55 % (expert gate / up
   alone 15 %, at ~6.5 TFLOPS against ~10 for the dense shapes), attention + indexer 12 %, GDN scan 6.5 %, hyper-
   connection elementwise 5 %; the GPU also idles ~10 % of the span on the all-reduce. Left: the stream mix folded
   into the up projection's epilogue, overlapping the all-reduce with the next rows' GEMM, a chunked DeltaNet scan.

Measured against Scream-P100 (Megla123/Scream-P100, a Pascal fork of Strata's split engine; their numbers are
self-reported single runs at 125 W, UD-Q4_K_XL, 768k profile): reading a ~36k prompt 1594 t/s there vs 1403 here
(server, 37k; 618 before 2026-12-05), fresh writing 121 vs 105 t/s (MTP draft 4 + prompt lookup 15 there, MTP 1-2
drafts here), edits 230 / 241 vs 200-208 t/s (lookup drafts up to 15 there, 7 here: the verify takes 8 rows).

Expert offload to system RAM (asked 2026-12-03): not useful for this model. Context is not VRAM-bound: only 10 of 40
layers keep KV, 1 KV head per GPU, so a token costs ~6 KB per GPU (8-bit KV + pooled indexer keys); at 131072
context each GPU has 12.5 GiB allocated and 2.75 GiB still free (room for ~550k tokens). Moving the experts out
(19.5 GB) does not fit the 15 GB of RAM, so they would stream from the SSD; even from RAM, the 320 expert uses per
token (~610 MB) over PCIe (~12 GB/s per GPU) cap decode near 30-40 t/s, vs 67 resident. Weights are read-only, so
"moving" instead of copying saves RAM, never VRAM. Worth it only for MoE models larger than 32 GB (e.g. Qwen4 at Q8_0,
59 GB) with a RAM upgrade, keeping the frequently routed experts resident.
