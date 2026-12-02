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
    int rope_sec[3] = {0, 0, 0};      // M-RoPE (interleaved) sections: rotary pair i turns with position (i % 3)
    std::vector<uint8_t> recurrent;   // [n_layer]
    int n_attn = 0, n_rec = 0;
    std::string arch, name;
};

struct QwOpts {
    int max_ctx = 8192;
    int max_batch = 1024;
    int max_checkpoints = 4;
    size_t park_bytes = 0;    // pinned host memory for parked sequences (0: none)
    bool graphs = true;
    bool mtp = true;          // load the MTP (nextn) layer for speculative decoding when the GGUF has one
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
    // n tokens at [pos, pos + n); logits of the last one (optional). snap_pos in (pos, pos + n): the recurrent state
    // after tokens [0, snap_pos) is also stored in checkpoint slot snap_slot (taken inside the forward, no extra pass).
    // rpos (optional, 3 per token): M-RoPE positions (temporal, row, column) of each token, for prompts with pictures
    bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err, int snap_pos = -1, int snap_slot = -1,
                 const int32_t* rpos = nullptr);
    // pictures: a prompt token t < 0 reads row (-t - 1) of `rows` ([n][D] fp32 in pinned host memory mapped for the GPUs)
    // in place of its embedding. rope delta: tokens decoded / verified / drafted at cache position p turn with
    // position p + delta (text after a picture continues from the picture's largest position + 1)
    void set_image_rows(const float* rows);
    void set_rope_delta(int delta);
    int32_t last_argmax();
    void reset();
    // Checkpoints: the recurrent state (GDN conv history + state) at `pos`; valid while the live sequence still shares
    // tokens [0, pos) with the one it was taken from (attention KV of those positions is append-only, not copied).
    bool save_checkpoint(int slot, int pos, std::string& err);
    bool restore_checkpoint(int slot, int& pos, std::string& err);
    // Parking: checkpoint `slot` plus the attention KV of [0, pos) into host memory (LRU pool); id > 0 or 0 if it does not fit
    int park_checkpoint(int slot, std::string& err);
    bool restore_parked(int id, int& pos, std::string& err);
    bool parked_alive(int id) const;
    void drop_parked(int id);
    // cache persistence: a parked record's bytes (valid until the pool changes) and re-import of such bytes (0: failed)
    bool parked_data(int id, const void*& data, size_t& bytes, int& pos) const;
    int import_parked(const void* data, size_t bytes, int pos, std::string& err);
    // SSD tier: no eviction from the pinned pool (park_checkpoint returns 0 when full), park straight to a file, restore
    // the live state from such a file (or from a pool record written out with parked_data)
    void set_park_evict(bool on);
    size_t park_record_bytes(int pos) const;
    bool park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err);
    bool restore_file(const std::string& path, int pos, size_t bytes, std::string& err);

    // ---- speculative decoding with the MTP layer (exact fp32 verify)
    bool has_mtp() const;
    int max_verify() const;   // tokens per verify (anchor + drafts)
    // forward of m tokens at [pos, pos + m): argmax[i] (and logits rows, m x vocab, optional) is the prediction after
    // tokens[0..i]; attention KV for all m positions is written
    bool verify(const int32_t* tokens, int m, int pos, float* logits, int32_t* argmax, std::string& err);
    // accept the first n tokens of the last verify: the state then equals n decode() calls
    bool commit(int n, std::string& err);
    // MTP: draft nd tokens after `anchor` (input token at `pos`, not yet processed), then verify [anchor, drafts]
    bool spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err);
    // one MTP draft step for token `tok` at pos + i (i == 0 after the committed state, else after draft step i - 1):
    // the k largest (logit, id) of its logits, descending (approximate: at most 16 per 1024-id chunk)
    bool draft_topk(int32_t tok, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace duet
