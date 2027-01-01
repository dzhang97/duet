// gl_engine.h - Muse Glimmer 1.5 (GGUF arch "muse-glimmer": 52-layer dense transformer, 39 SWA-2048 + 13 Global NoPE,
// gated attention, QK-norm, pre+post RMSNorm, logit softcap) + DFlash-2 speculative drafter (GGUF arch "dflash")
// on 2x Tesla P100 (sm_60), tensor-parallel across both GPUs.
//
// Split (per GPU g in {0, 1}):
//   norms, residuals, DFlash-2 conv bases/selector projections: replicated (identical on both GPUs)
//   attention : query/gate heads [16*g, +16), KV head g (1 per GPU!), wo local columns [2048*g, +2048)
//   FFN       : gate / up rows [9984*g, +9984), down columns [9984*g, +9984)
//   LM head   : vocab rows [V/2*g, +V/2)
//   DFlash-2  : 5 layers, 16 Q heads / 4 KV heads per GPU, FFN 9984/GPU, shares target token_embd + lm_head
//
// KV cache:
//   39 SWA-2048 layers : FP16 ring buffer (4096 slots, 82 MB/GPU)
//   13 Global NoPE     : 8-bit (int8 + fp16 scale per 32 dims, 0.86 GiB/GPU at 256k context)
//   DFlash-2 5 layers  : FP16 ring buffer (4096 slots, 42 MB/GPU)
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duet {

struct GlConfig {
    int n_layer = 0, D = 0, F = 0, nqh = 0, nkv = 0, hd = 0, vocab = 0;
    int swa_window = 2048;
    float eps = 1e-5f, post_norm_eps = 1e-8f, rope_base = 500000.f;
    float logit_scale = 1.f, softcap = 0.f;
    std::vector<uint8_t> is_swa;    // [n_layer]: 1 = SWA + RoPE, 0 = Global NoPE
    int n_swa = 0, n_global = 0;
    // DFlash-2 drafter config (df_layers > 0 when loaded)
    int df_layers = 0, df_nqh = 0, df_nkv = 0, df_hd = 0, df_F = 0, df_swa = 2048;
    int df_block_size = 16, df_conv_k = 2, df_conv_g = 16;
    int df_sel_rank = 256, df_sel_topk = 16;
    int32_t df_mask_tok = 201818;
    float df_eps = 1e-5f, df_rope_base = 500000.f;
    float df_logit_scale = 0.f, df_softcap = 0.f;
    bool df_softcap_post = false;
    std::vector<int> df_target_layers;
    std::string arch, name;
};

struct GlOpts {
    int max_ctx = 262144;
    int max_batch = 2048;
    int max_checkpoints = 4;
    size_t park_bytes = 0;
    std::string dflash_path;
    bool graphs = true;
    bool verbose = true;
};

class GlEngine {
public:
    GlEngine();
    ~GlEngine();
    bool load(const std::string& gguf_path, const GlOpts& opts, std::string& err);
    const GlConfig& config() const;
    bool decode(int32_t token, int pos, float* logits, std::string& err);
    bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err);
    int32_t last_argmax();
    void reset();
    // pictures: prompt tokens < 0 read row (-t - 1) of `rows` ([n][D] fp32, pinned host memory)
    void set_image_rows(const float* rows);
    // checkpoints / parking / restore points (SWA rings = state_bytes(); Global KV = append-only)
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
    size_t state_bytes() const;
    bool checkpoint_state(int slot, std::vector<uint8_t>& out, std::string& err);
    bool parked_state(int id, const std::string& file, int pos, std::vector<uint8_t>& out, std::string& err);
    bool restore_prefix(int id, const std::string& file, int pos, size_t bytes, int rows, const std::vector<uint8_t>& state,
                        std::string& err);
    // speculative decoding (DFlash-2 + prompt-lookup verify)
    bool has_dflash() const;
    bool prepare_speculative(std::string& err);
    int max_verify() const;
    int max_draft() const;
    bool verify(const int32_t* tokens, int m, int pos, float* logits, int32_t* argmax, std::string& err);
    bool commit(int n, std::string& err);
    bool spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err);
    bool draft_topk(int32_t tok, int pos, int step, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err);
    bool draft_lattice(int32_t anchor, int pos, int32_t cand_out[15][16], float scores_out[15][16][16], std::string& err);
    bool verify_tree(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                     float* logits, int32_t* argmax, std::string& err);
    bool verify_tree_topk(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                          int k, float temp, std::vector<std::vector<std::pair<float, int32_t>>>& out,
                          std::vector<double>& sums_all, std::string& err);
    bool commit_tree(const int* accept_slots, int n, std::string& err);
    // Exact single-kernel GPU top-K sampling (avoids 808 KB x m PCIe logit transfers + CPU nth_element)
    bool decode_topk(int32_t token, int pos, int k, float temp,
                     std::vector<std::pair<float, int32_t>>& out, double& sum_all, std::string& err);
    bool verify_topk(const int32_t* tokens, int m, int pos, int k, float temp,
                     std::vector<std::vector<std::pair<float, int32_t>>>& out, std::vector<double>& sums_all,
                     std::string& err);
    bool read_logits_row(int row, float* dst, std::string& err);
    // Disaggregated prefill KV ingest (KV15 v1 global layers + KV15 v2 SWA-2048 & DFlash-2 taps)
    uint64_t global_layer_mask() const;
    uint64_t dflash_tap_mask() const;
    int max_dflash_tap_rows() const;
    bool ingest_global_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                          const void* payload, size_t payload_len, std::string& err);
    bool ingest_swa_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                       const void* payload, size_t payload_len, std::string& err);
    bool ingest_dflash_tap(int layer_idx, int row_off, int count, uint8_t dtype,
                           const void* payload, size_t payload_len, std::string& err);
    bool finalize_dflash_taps(int swa_beg, int count, std::string& err);
    bool sync_kv_ingest(std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace duet
