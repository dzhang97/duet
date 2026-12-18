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
#include <utility>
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
    int max_checkpoints = 4;
    size_t park_bytes = 0;    // pinned host memory for parked sequences (0: none)
    std::string mtp_path;     // MTP GGUF (blk.<n_layer>, e.g. mtp-Qwen4-35B-A3B-Q8_0.gguf); empty: no speculative decoding
    std::string steer_path;   // steering file (safetensors of output edits W' = W - s B B^T W); empty: none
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
    // rpos (pictures): M-RoPE positions (temporal, row, column) of each token [n][3]
    bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err, const int32_t* rpos = nullptr);
    int32_t last_argmax();
    void reset();
    // steering: each edited sublayer output is projected, out -= scale * s (B^T out) B, before the combine. scale 0 (the
    // start): identical to the unsteered model. Set between calls; cached states depend on it (steer_key: 0 unsteered).
    bool has_steer() const;
    bool set_steer(float scale, std::string& err);
    float steer() const;
    uint64_t steer_key() const;
    // n-gram rows of token `tok` at `pos` given the tokens before it (host; exposed for tests)
    void ple_rows(int32_t tok, int pos, int32_t* rows) const;
    void dump_print();   // Q4_DUMP: intermediate sums
    // pictures: prompt tokens < 0 read row (-t - 1) of `rows` ([n][D] fp32, pinned host memory mapped for the GPUs)
    void set_image_rows(const float* rows);
    void set_rope_delta(int delta);
    // checkpoints / parking: as QwEngine (recurrent state = GDN conv + state, n-gram conv history, indexer ring, and the
    // two tokens before the position; KV and pooled indexer keys of [0, pos) are append-only)
    bool save_checkpoint(int slot, int pos, std::string& err);
    bool restore_checkpoint(int slot, int& pos, std::string& err);
    int park_checkpoint(int slot, std::string& err);
    bool restore_parked(int id, int& pos, std::string& err);
    bool parked_alive(int id) const;
    void drop_parked(int id);
    bool parked_data(int id, const void*& data, size_t& bytes, int& pos) const;
    int import_parked(const void* data, size_t bytes, int pos, std::string& err);
    void set_park_evict(bool on);
    size_t park_record_bytes(int pos) const;
    bool park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err);
    bool restore_file(const std::string& path, int pos, size_t bytes, std::string& err);
    // restore points inside a parked record: a state blob (state_bytes(): per GPU the recurrent state + the two tokens
    // before its position, the layout of a record's per-GPU header) taken from checkpoint `slot` or from a parked record
    // (pool id, or file when id == 0); restore_prefix loads [0, rows) of a record (rows <= its pos) with such a blob
    size_t state_bytes() const;
    bool checkpoint_state(int slot, std::vector<uint8_t>& out, std::string& err);
    bool parked_state(int id, const std::string& file, int pos, std::vector<uint8_t>& out, std::string& err);
    bool restore_prefix(int id, const std::string& file, int pos, size_t bytes, int rows, const std::vector<uint8_t>& state,
                        std::string& err);
    // ---- speculative decoding with the MTP layer (as QwEngine): drafts from the MTP block, verify through the model
    bool has_mtp() const;
    bool prepare_speculative(std::string& err);   // capture the draft / verify graphs (warm-up)
    int max_verify() const;
    bool verify(const int32_t* tokens, int m, int pos, float* logits, int32_t* argmax, std::string& err);
    bool commit(int n, std::string& err);
    bool spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err);
    bool draft_topk(int32_t tok, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace duet
