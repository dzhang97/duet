// ink_engine.h - Inkling-2-Mini on 2x P100: every op tensor-parallel across both GPUs.
//
// Split (per GPU g in {0,1}):
//   attention  : Q/gate/R/sink rows of Q heads [12g, 12g+12); K/V (+ conv, cache) of KV heads [4g, 4g+4);
//                wo columns of the local heads -> partial sums, P2P all-reduce
//   experts    : every routed expert split inside: gate/up rows of n_ff [576g, 576g+576), down columns of the
//                same range -> partial sums, P2P all-reduce (no per-token load imbalance)
//   unembed    : vocab rows [100512g, 100512g+100512)
//   replicated : norms, depth mixing, loop controllers, router, post-attention/MLP short convs (cheap, avoids syncs)
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duet {

struct InkConfig {
    int n_phys = 24, core_start = 6, core_end = 18, passes = 3, rank = 64, block = 6;
    int D = 2304, inter = 1152, n_head = 24, n_kv = 8, hd = 128, d_rel = 16, rel_extent = 1024, swa = 1024;
    int n_exp = 128, top_k = 8, vocab_pad = 201024, vocab = 200058;
    float eps = 1e-6f, qk_clip = 22.627417f, rel_clip = 8.0f, log_alpha = 0.1f, route_scale = 8.0f;
    float situ_beta = 4.0f, situ_lb = 25.0f, softcap = 30.0f;
    int log_floor = 8192;
    std::vector<uint8_t> is_swa;   // [n_phys]
    // visit schedule
    std::vector<int> visit_phys, visit_pass, visit_kv;  // kv = index into the SWA or global pool
    int n_visits = 0, n_swa_visits = 0, n_global_visits = 0;
};

struct EngineOpts {
    int max_ctx = 8192;
    int max_batch = 2048;  // prefill chunk (tokens per batched forward); also the rollback slack of the SWA rings
    int max_checkpoints = 4;
    size_t park_bytes = 0;    // pinned host memory for parked checkpoints (0: none)
    bool drafter = false;  // load the pack's DSpark drafter (speculative decoding); its context is kept for every token
    bool fp16_moe = true;     // prefill: SF4 expert GEMMs in fp16 (HFMA2, fp32 accumulation across 16-k blocks); decode stays fp32
    bool fp16_trunk = false;  // prefill: bf16 trunk GEMMs in fp16 (same scheme)
    bool fp16_attn = false;   // prefill: flash attention with HFMA2 partial sums (fp32 softmax and accumulation)
    bool verbose = true;
};

class InkEngine {
public:
    InkEngine();
    ~InkEngine();
    bool load(const std::string& pack_path, const EngineOpts& opts, std::string& err);
    const InkConfig& config() const;

    // Process one token at `pos` (positions must be fed in order). When `logits` is non-null the full
    // unpadded vocabulary logits (softcapped) are written to it (host memory, config().vocab floats).
    bool decode(int32_t token, int pos, float* logits, std::string& err);
    // Batched forward of n tokens at positions [pos, pos + n) (chunks of max_batch). Caches and conv histories advance
    // exactly as n decode() calls would; `logits` (optional) receives the last token's logits; last_argmax() is set.
    bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err);
    // pictures: a prompt token t < 0 reads row (-t - 1) of `rows` ([n][D] fp32, pinned host memory mapped for the GPUs)
    // in place of its normed embedding
    void set_image_rows(const float* rows);
    void debug_prefill_check(const int32_t* tokens, int n);
    // Checkpoints capture the recurrent state at position `pos` (conv histories + sliding-window KV) on the GPUs.
    // Restoring one is valid while the live sequence still shares tokens [0, pos) with the one it was taken from
    // (global-attention KV for those positions is append-only and is not copied).
    bool save_checkpoint(int slot, int pos, std::string& err);
    bool restore_checkpoint(int slot, int& pos, std::string& err);
    // Parking: copy checkpoint `slot` together with the global-attention KV of positions [0, pos) (target and drafter)
    // into host memory, so that it can be restored after other sequences have overwritten the caches. Returns an id > 0,
    // or 0 when it does not fit the pool (least recently used parked records are dropped to make room).
    int park_checkpoint(int slot, std::string& err);
    bool restore_parked(int id, int& pos, std::string& err);   // the live state becomes that sequence at its position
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
    // argmax of the last decode's logits, computed on the GPUs
    int32_t last_argmax();

    // ---- speculative decoding
    // Forward of m <= 16 tokens at [pos, pos + m) without advancing the conv histories: argmax[i] (and optionally
    // logits rows, m x vocab) is the prediction after tokens[0..i]. KV for all m positions is written.
    bool verify(const int32_t* tokens, int m, int pos, float* logits, int32_t* argmax, std::string& err);
    // Accept the first n tokens of the last verify (1 <= n <= m): the state then equals n decode() calls.
    bool commit(int n, std::string& err);
    // DSpark: draft nd <= 7 tokens after `anchor` (input token at `pos`, not yet processed) and verify [anchor, drafts]
    // in one forward (state as after verify(); call commit()).
    bool spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err);
    bool has_drafter() const;
    // record the draft graph and the verify graphs (m = 2..16) ahead of time
    bool prepare_speculative(std::string& err);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace duet
