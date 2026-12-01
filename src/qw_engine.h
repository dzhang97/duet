// qw_engine.h - Qwen3.5 / 3.8 dense hybrid models (GGUF arch "qwen35": Gated DeltaNet + gated full attention every
// 4th layer, dense SwiGLU FFN, optional MTP head) on 2x P100, every op tensor-parallel across both GPUs.
//
// Split (per GPU g in {0,1}):
//   full attention : query heads [nqh/2 g, +nqh/2) (query + gate rows), KV heads [nkv/2 g, +nkv/2), wo columns of the
//                    local heads -> partial sums, P2P all-reduce
//   Gated DeltaNet : key heads [nkh/2 g, +nkh/2) and the value heads that use them (value head h uses key head h % nkh),
//                    their conv channels / z / alpha / beta rows; out-proj columns of the local value heads -> partials
//   FFN            : gate/up rows [F/2 g, +F/2), down columns of the same range -> partials
//   LM head        : vocab rows [V/2 g, +V/2); token embedding replicated
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duet {

struct QwConfig {
    int n_layer = 0, D = 0, F = 0, nqh = 0, nkv = 0, hd = 0, n_rot = 0;
    int conv = 4, dk = 128, nkh = 0, nvh = 0, d_inner = 0;
    int vocab = 0, nextn = 0;
    float eps = 1e-6f, rope_base = 1e7f;
    std::vector<uint8_t> recurrent;   // [n_layer]
    int n_attn = 0, n_rec = 0;
    std::string arch, name;
};

struct QwOpts {
    int max_ctx = 8192;
    int max_batch = 1024;
    bool graphs = true;
    bool verbose = true;
};

class QwEngine {
public:
    QwEngine();
    ~QwEngine();
    bool load(const std::string& gguf_path, const QwOpts& opts, std::string& err);
    const QwConfig& config() const;
    // one token at `pos` (in order). logits (host, vocab floats) optional
    bool decode(int32_t token, int pos, float* logits, std::string& err);
    // n tokens at [pos, pos + n); logits of the last one (optional)
    bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err);
    int32_t last_argmax();
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace duet
