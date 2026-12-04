// q4_engine.h - Qwen4 MoE (GGUF arch "qwen4exp": hyper-connections, Gated DeltaNet + gated attention every 4th layer,
// 256-expert MoE with a shared expert, n-gram (PLE) embeddings) on 2x P100, tensor-parallel across both GPUs.
//
// Split (per GPU g in {0,1}):
//   hyper-connection mixers, router, n-gram block, residual streams: replicated (identical on both GPUs)
//   attention      : query heads [nqh/2 g, +nqh/2) (query + gate rows), KV heads [nkv/2 g, +nkv/2), wo local columns
//   Gated DeltaNet : key heads [nkh/2 g, +nkh/2) and their value heads (value head h uses key head h % nkh), out-proj
//                    local columns
//   experts        : each expert's gate / up rows [F/2 g, +F/2) and down columns of the same range (shared expert too)
//   LM head        : vocab rows [V/2 g, +V/2)
// Sublayer outputs are partial sums joined by a P2P all-reduce. The n-gram table (GBs) stays in the GGUF file (mmap):
// 16 rows per token are gathered on the host.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duet {

struct Q4Config {
    int n_layer = 0, D = 0, nqh = 0, nkv = 0, hd = 0, n_rot = 0;
    int conv = 4, dk = 128, nkh = 0, nvh = 0, d_inner = 0;
    int n_expert = 0, n_used = 0, F_exp = 0, F_sh = 0;
    int hc = 0, hc_lr = 0;
    int idx_nh = 0, idx_dim = 0, idx_topk = 0, idx_kp = 0;   // sparse attention indexer (0 heads: dense attention)
    int vocab = 0, nextn = 0;
    float eps = 1e-6f, rope_base = 1e7f;
    int rope_sec[3] = {0, 0, 0};
    std::vector<uint8_t> recurrent;
    int n_attn = 0, n_rec = 0;
    // n-gram embeddings
    int ple_layer = -1, ple_ngram = 0, ple_per = 0, ple_heads = 0, ple_dim = 0, ple_kernel = 0;
    int32_t ple_eos = 0, ple_img = 0;
    std::vector<uint64_t> ple_mult, ple_vocab, ple_off;
    std::string arch, name;
};

struct Q4Opts {
    int max_ctx = 8192;
    int max_batch = 2048;     // prefill chunk (tokens)
    bool graphs = true;
    bool verbose = true;
};

class Q4Engine {
public:
    Q4Engine();
    ~Q4Engine();
    bool load(const std::string& gguf_path, const Q4Opts& opts, std::string& err);
    const Q4Config& config() const;
    // one token at `pos` (in order). logits (host, vocab floats) optional
    bool decode(int32_t token, int pos, float* logits, std::string& err);
    // n tokens at [pos, pos + n) (chunks of max_batch); logits of the last one (optional)
    bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err);
    int32_t last_argmax();
    void reset();
    // n-gram rows of token `tok` at `pos` given the tokens before it (host; exposed for tests)
    void ple_rows(int32_t tok, int pos, int32_t* rows) const;
    void dump_print();   // Q4_DUMP: intermediate sums

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace duet
