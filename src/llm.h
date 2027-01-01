// llm.h - the engine interface the server uses, with adapters for the Inkling (.strata) and Qwen3.5/3.8 (GGUF) engines.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ink_engine.h"
#include "qw_engine.h"
#include "q4_engine.h"
#include "gl_engine.h"

namespace duet {

class LlmEngine {
public:
    virtual ~LlmEngine() = default;
    virtual int vocab() const = 0;
    virtual bool decode(int32_t token, int pos, float* logits, std::string& err) = 0;
    virtual bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err) = 0;
    // prefill that also leaves a checkpoint of the state after tokens [0, snap_pos) in slot snap_slot
    virtual bool prefill_snap(const int32_t* tokens, int n, int pos, float* logits, int snap_pos, int snap_slot, std::string& err) {
        const int k = snap_pos - pos;
        if (k <= 0 || k >= n) return prefill(tokens, n, pos, logits, err);
        std::string e2;
        if (!prefill(tokens, k, pos, nullptr, err) || !save_checkpoint(snap_slot, snap_pos, err)) return false;
        return prefill(tokens + k, n - k, snap_pos, logits, err);
    }
    virtual int32_t last_argmax() = 0;
    virtual void reset() = 0;
    // pictures: prompt tokens < 0 read row (-t - 1) of `rows` (embedding width floats each, pinned mapped host memory)
    virtual int embed_width() const = 0;
    virtual void set_image_rows(const float* rows) = 0;
    // M-RoPE models: prefill with per-token (temporal, row, column) positions, and the rope offset of later tokens
    virtual bool uses_mrope() const { return false; }
    virtual bool prefill_rope(const int32_t* t, int n, int pos, float* logits, int snap_pos, int snap_slot, const int32_t* rpos, std::string& err) {
        (void) rpos;
        return prefill_snap(t, n, pos, logits, snap_pos, snap_slot, err);
    }
    virtual void set_rope_delta(int) {}
    virtual bool save_checkpoint(int slot, int pos, std::string& err) = 0;
    virtual bool restore_checkpoint(int slot, int& pos, std::string& err) = 0;
    virtual int park_checkpoint(int slot, std::string& err) = 0;
    virtual bool restore_parked(int id, int& pos, std::string& err) = 0;
    virtual bool parked_alive(int id) const = 0;
    virtual void drop_parked(int id) = 0;
    virtual bool parked_data(int id, const void*& data, size_t& bytes, int& pos) const = 0;
    virtual int import_parked(const void* data, size_t bytes, int pos, std::string& err) = 0;
    virtual void set_park_evict(bool on) = 0;
    virtual size_t park_record_bytes(int pos) const = 0;
    virtual bool park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err) = 0;
    virtual bool restore_file(const std::string& path, int pos, size_t bytes, std::string& err) = 0;
    // restore points inside parked records (engines without them: state_bytes() == 0): the state blob of a checkpoint
    // slot or of a parked record (pool id, or file when id == 0), and the restore of [0, rows) of a record with a blob
    virtual size_t state_bytes() const { return 0; }
    virtual bool checkpoint_state(int, std::vector<uint8_t>&, std::string& err) { err = "no restore points"; return false; }
    virtual bool parked_state(int, const std::string&, int, std::vector<uint8_t>&, std::string& err) { err = "no restore points"; return false; }
    virtual bool restore_prefix(int, const std::string&, int, size_t, int, const std::vector<uint8_t>&, std::string& err) {
        err = "no restore points"; return false;
    }
    // speculative decoding (engines without it: has_drafter() false and can_verify() false)
    virtual bool has_drafter() const { return false; }
    virtual bool can_verify() const { return false; }
    virtual int max_verify() const { return 17; }   // tokens per verify (anchor + drafts)
    virtual int max_draft() const { return 7; }     // max drafter tokens per round (15 for DFlash-2, 7 for DSpark/MTP)
    virtual bool prepare_speculative(std::string& err) { err = "no speculative decoding"; return false; }
    virtual bool verify(const int32_t*, int, int, float*, int32_t*, std::string& err) { err = "no verify"; return false; }
    virtual bool commit(int, std::string& err) { err = "no verify"; return false; }
    virtual bool spec_round(int32_t, int, int, int32_t*, int32_t*, float*, std::string& err) { err = "no drafter"; return false; }
    // sampled drafting: one draft step's best k (logit, id) candidates (step i follows step i - 1; i == 0 the anchor)
    virtual bool can_draft_topk() const { return false; }
    virtual bool draft_topk(int32_t, int, int, int, std::vector<std::pair<float, int32_t>>&, std::string& err) { err = "no drafter"; return false; }
    // DFlash-2 tree speculation (full 15x16x16 lattice + tree verify + KV compaction)
    virtual bool can_tree_spec() const { return false; }
    virtual bool draft_lattice(int32_t, int, int32_t[15][16], float[15][16][16], std::string& err) { err = "no lattice"; return false; }
    virtual bool verify_tree(const int32_t*, const int*, const uint16_t*, int, int, float*, int32_t*, std::string& err) { err = "no tree verify"; return false; }
    virtual bool verify_tree_topk(const int32_t*, const int*, const uint16_t*, int, int, int, float,
                                  std::vector<std::vector<std::pair<float, int32_t>>>&, std::vector<double>&, std::string& err) {
        err = "no tree verify"; return false;
    }
    virtual bool commit_tree(const int*, int, std::string& err) { err = "no tree commit"; return false; }
    // GPU top-K sampling (avoids full-vocab PCIe logit copy + CPU nth_element)
    virtual bool can_topk_sample() const { return false; }
    virtual bool decode_topk(int32_t, int, int, float, std::vector<std::pair<float, int32_t>>&, double&, std::string& err) {
        err = "no gpu topk"; return false;
    }
    virtual bool verify_topk(const int32_t*, int, int, int, float,
                             std::vector<std::vector<std::pair<float, int32_t>>>&, std::vector<double>&, std::string& err) {
        err = "no gpu topk"; return false;
    }
    virtual bool read_logits_row(int, float*, std::string& err) { err = "no gpu topk"; return false; }
    // Disaggregated prefill KV ingest (supported by Muse Glimmer 1.5: KV15 v1 global + v2 SWA/DFlash taps)
    virtual bool can_ingest_global_kv() const { return false; }
    virtual bool can_ingest_swa_kv() const { return false; }
    virtual uint64_t global_layer_mask() const { return 0; }
    virtual uint64_t dflash_tap_mask() const { return 0; }
    virtual int num_layers() const { return 0; }
    virtual int swa_window() const { return 0; }
    virtual int max_dflash_tap_rows() const { return 0; }
    virtual bool ingest_global_kv(int, int, int, uint8_t, uint8_t, const void*, size_t, std::string& err) {
        err = "no remote kv ingest"; return false;
    }
    virtual bool ingest_swa_kv(int, int, int, uint8_t, uint8_t, const void*, size_t, std::string& err) {
        err = "no remote swa kv ingest"; return false;
    }
    virtual bool ingest_dflash_tap(int, int, int, uint8_t, const void*, size_t, std::string& err) {
        err = "no remote dflash tap ingest"; return false;
    }
    virtual bool finalize_dflash_taps(int, int, std::string& err) {
        err = "no remote dflash tap ingest"; return false;
    }
    virtual bool sync_kv_ingest(std::string& err) { err = "no remote kv ingest"; return false; }
    // steering (Q4 with a steering file): the scale for the following calls; steer_key identifies the setting the
    // engine state is computed with (0: unsteered), for the prompt cache
    virtual bool has_steer() const { return false; }
    virtual bool set_steer(float scale, std::string& err) {
        if (scale == 0.f) return true;
        err = "this model has no steering file (--steer)"; return false;
    }
    virtual uint64_t steer_key() const { return 0; }
};

class InkLlm : public LlmEngine {
public:
    InkEngine e;
    int vocab() const override { return e.config().vocab; }
    int embed_width() const override { return e.config().D; }
    void set_image_rows(const float* rows) override { e.set_image_rows(rows); }
    bool decode(int32_t t, int pos, float* l, std::string& err) override { return e.decode(t, pos, l, err); }
    bool prefill(const int32_t* t, int n, int pos, float* l, std::string& err) override { return e.prefill(t, n, pos, l, err); }
    int32_t last_argmax() override { return e.last_argmax(); }
    void reset() override { e.reset(); }
    bool save_checkpoint(int s, int pos, std::string& err) override { return e.save_checkpoint(s, pos, err); }
    bool restore_checkpoint(int s, int& pos, std::string& err) override { return e.restore_checkpoint(s, pos, err); }
    int park_checkpoint(int s, std::string& err) override { return e.park_checkpoint(s, err); }
    bool restore_parked(int id, int& pos, std::string& err) override { return e.restore_parked(id, pos, err); }
    bool parked_alive(int id) const override { return e.parked_alive(id); }
    void drop_parked(int id) override { e.drop_parked(id); }
    bool parked_data(int id, const void*& d, size_t& n, int& pos) const override { return e.parked_data(id, d, n, pos); }
    int import_parked(const void* d, size_t n, int pos, std::string& err) override { return e.import_parked(d, n, pos, err); }
    void set_park_evict(bool on) override { e.set_park_evict(on); }
    size_t park_record_bytes(int pos) const override { return e.park_record_bytes(pos); }
    bool park_checkpoint_file(int s, const std::string& path, int& pos, size_t& n, std::string& err) override { return e.park_checkpoint_file(s, path, pos, n, err); }
    bool restore_file(const std::string& path, int pos, size_t n, std::string& err) override { return e.restore_file(path, pos, n, err); }
    bool has_drafter() const override { return e.has_drafter(); }
    bool can_verify() const override { return true; }
    bool prepare_speculative(std::string& err) override { return e.prepare_speculative(err); }
    bool verify(const int32_t* t, int m, int pos, float* l, int32_t* am, std::string& err) override { return e.verify(t, m, pos, l, am, err); }
    bool commit(int n, std::string& err) override { return e.commit(n, err); }
    bool spec_round(int32_t a, int pos, int nd, int32_t* d, int32_t* am, float* l, std::string& err) override {
        return e.spec_round(a, pos, nd, d, am, l, err);
    }
};

class QwLlm : public LlmEngine {
public:
    QwEngine e;
    int vocab() const override { return e.config().vocab; }
    int embed_width() const override { return e.config().D; }
    void set_image_rows(const float* rows) override { e.set_image_rows(rows); }
    bool uses_mrope() const override { return e.config().rope_sec[0] > 0; }
    bool prefill_rope(const int32_t* t, int n, int pos, float* l, int sp, int ss, const int32_t* rpos, std::string& err) override {
        return e.prefill(t, n, pos, l, err, sp, ss, rpos);
    }
    void set_rope_delta(int d) override { e.set_rope_delta(d); }
    bool prefill_snap(const int32_t* t, int n, int pos, float* l, int sp, int ss, std::string& err) override {
        return e.prefill(t, n, pos, l, err, sp, ss);
    }
    bool decode(int32_t t, int pos, float* l, std::string& err) override { return e.decode(t, pos, l, err); }
    bool prefill(const int32_t* t, int n, int pos, float* l, std::string& err) override { return e.prefill(t, n, pos, l, err); }
    int32_t last_argmax() override { return e.last_argmax(); }
    void reset() override { e.reset(); }
    bool save_checkpoint(int s, int pos, std::string& err) override { return e.save_checkpoint(s, pos, err); }
    bool restore_checkpoint(int s, int& pos, std::string& err) override { return e.restore_checkpoint(s, pos, err); }
    int park_checkpoint(int s, std::string& err) override { return e.park_checkpoint(s, err); }
    bool restore_parked(int id, int& pos, std::string& err) override { return e.restore_parked(id, pos, err); }
    bool parked_alive(int id) const override { return e.parked_alive(id); }
    void drop_parked(int id) override { e.drop_parked(id); }
    bool parked_data(int id, const void*& d, size_t& n, int& pos) const override { return e.parked_data(id, d, n, pos); }
    int import_parked(const void* d, size_t n, int pos, std::string& err) override { return e.import_parked(d, n, pos, err); }
    void set_park_evict(bool on) override { e.set_park_evict(on); }
    size_t park_record_bytes(int pos) const override { return e.park_record_bytes(pos); }
    bool park_checkpoint_file(int s, const std::string& path, int& pos, size_t& n, std::string& err) override { return e.park_checkpoint_file(s, path, pos, n, err); }
    bool restore_file(const std::string& path, int pos, size_t n, std::string& err) override { return e.restore_file(path, pos, n, err); }
    bool has_drafter() const override { return e.has_mtp(); }
    bool can_verify() const override { return e.has_mtp(); }
    int max_verify() const override { return e.max_verify(); }
    bool prepare_speculative(std::string&) override { return true; }
    bool verify(const int32_t* t, int m, int pos, float* l, int32_t* am, std::string& err) override { return e.verify(t, m, pos, l, am, err); }
    bool commit(int n, std::string& err) override { return e.commit(n, err); }
    bool spec_round(int32_t a, int pos, int nd, int32_t* d, int32_t* am, float* l, std::string& err) override {
        return e.spec_round(a, pos, nd, d, am, l, err);
    }
    bool can_draft_topk() const override { return e.has_mtp(); }
    bool draft_topk(int32_t t, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err) override {
        return e.draft_topk(t, pos, i, k, out, err);
    }
};

class Q4Llm : public LlmEngine {
public:
    Q4Engine e;
    bool has_steer() const override { return e.has_steer(); }
    bool set_steer(float scale, std::string& err) override { return e.set_steer(scale, err); }
    uint64_t steer_key() const override { return e.steer_key(); }
    int vocab() const override { return e.config().vocab; }
    int embed_width() const override { return e.config().D; }
    void set_image_rows(const float* rows) override { e.set_image_rows(rows); }
    void set_rope_delta(int d) override { e.set_rope_delta(d); }
    bool uses_mrope() const override { return e.config().rope_sec[0] > 0; }
    bool prefill_rope(const int32_t* t, int n, int pos, float* l, int sp, int ss, const int32_t* rpos, std::string& err) override {
        const int k = sp - pos;   // checkpoint after [0, k): two calls, the positions split with the tokens
        if (k <= 0 || k >= n || ss < 0) return e.prefill(t, n, pos, l, err, rpos);
        return e.prefill(t, k, pos, nullptr, err, rpos) && e.save_checkpoint(ss, sp, err) &&
               e.prefill(t + k, n - k, sp, l, err, rpos ? rpos + (size_t) 3 * k : nullptr);
    }
    bool decode(int32_t t, int pos, float* l, std::string& err) override { return e.decode(t, pos, l, err); }
    bool prefill(const int32_t* t, int n, int pos, float* l, std::string& err) override { return e.prefill(t, n, pos, l, err); }
    int32_t last_argmax() override { return e.last_argmax(); }
    void reset() override { e.reset(); }
    bool save_checkpoint(int s, int pos, std::string& err) override { return e.save_checkpoint(s, pos, err); }
    bool restore_checkpoint(int s, int& pos, std::string& err) override { return e.restore_checkpoint(s, pos, err); }
    int park_checkpoint(int s, std::string& err) override { return e.park_checkpoint(s, err); }
    bool restore_parked(int id, int& pos, std::string& err) override { return e.restore_parked(id, pos, err); }
    bool parked_alive(int id) const override { return e.parked_alive(id); }
    void drop_parked(int id) override { e.drop_parked(id); }
    bool parked_data(int id, const void*& d, size_t& n, int& pos) const override { return e.parked_data(id, d, n, pos); }
    int import_parked(const void* d, size_t n, int pos, std::string& err) override { return e.import_parked(d, n, pos, err); }
    void set_park_evict(bool on) override { e.set_park_evict(on); }
    size_t park_record_bytes(int pos) const override { return e.park_record_bytes(pos); }
    bool park_checkpoint_file(int s, const std::string& path, int& pos, size_t& n, std::string& err) override { return e.park_checkpoint_file(s, path, pos, n, err); }
    bool restore_file(const std::string& path, int pos, size_t n, std::string& err) override { return e.restore_file(path, pos, n, err); }
    size_t state_bytes() const override { return e.state_bytes(); }
    bool checkpoint_state(int s, std::vector<uint8_t>& out, std::string& err) override { return e.checkpoint_state(s, out, err); }
    bool parked_state(int id, const std::string& f, int pos, std::vector<uint8_t>& out, std::string& err) override {
        return e.parked_state(id, f, pos, out, err);
    }
    bool restore_prefix(int id, const std::string& f, int pos, size_t n, int rows, const std::vector<uint8_t>& st, std::string& err) override {
        return e.restore_prefix(id, f, pos, n, rows, st, err);
    }
    bool has_drafter() const override { return e.has_mtp(); }
    bool can_verify() const override { return e.has_mtp(); }
    int max_verify() const override { return e.max_verify(); }
    bool prepare_speculative(std::string& err) override { return e.prepare_speculative(err); }
    bool verify(const int32_t* t, int m, int pos, float* l, int32_t* am, std::string& err) override { return e.verify(t, m, pos, l, am, err); }
    bool commit(int n, std::string& err) override { return e.commit(n, err); }
    bool spec_round(int32_t a, int pos, int nd, int32_t* d, int32_t* am, float* l, std::string& err) override {
        return e.spec_round(a, pos, nd, d, am, l, err);
    }
    bool can_draft_topk() const override { return e.has_mtp(); }
    bool draft_topk(int32_t t, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err) override {
        return e.draft_topk(t, pos, i, k, out, err);
    }
};

class GlLlm : public LlmEngine {
public:
    GlEngine e;
    int vocab() const override { return e.config().vocab; }
    int embed_width() const override { return e.config().D; }
    void set_image_rows(const float* rows) override { e.set_image_rows(rows); }
    bool decode(int32_t t, int pos, float* l, std::string& err) override { return e.decode(t, pos, l, err); }
    bool prefill(const int32_t* t, int n, int pos, float* l, std::string& err) override { return e.prefill(t, n, pos, l, err); }
    int32_t last_argmax() override { return e.last_argmax(); }
    void reset() override { e.reset(); }
    bool save_checkpoint(int s, int pos, std::string& err) override { return e.save_checkpoint(s, pos, err); }
    bool restore_checkpoint(int s, int& pos, std::string& err) override { return e.restore_checkpoint(s, pos, err); }
    int park_checkpoint(int s, std::string& err) override { return e.park_checkpoint(s, err); }
    bool restore_parked(int id, int& pos, std::string& err) override { return e.restore_parked(id, pos, err); }
    bool parked_alive(int id) const override { return e.parked_alive(id); }
    void drop_parked(int id) override { e.drop_parked(id); }
    bool parked_data(int id, const void*& d, size_t& n, int& pos) const override { return e.parked_data(id, d, n, pos); }
    int import_parked(const void* d, size_t n, int pos, std::string& err) override { return e.import_parked(d, n, pos, err); }
    void set_park_evict(bool on) override { e.set_park_evict(on); }
    size_t park_record_bytes(int pos) const override { return e.park_record_bytes(pos); }
    bool park_checkpoint_file(int s, const std::string& path, int& pos, size_t& n, std::string& err) override { return e.park_checkpoint_file(s, path, pos, n, err); }
    bool restore_file(const std::string& path, int pos, size_t n, std::string& err) override { return e.restore_file(path, pos, n, err); }
    size_t state_bytes() const override { return e.state_bytes(); }
    bool checkpoint_state(int s, std::vector<uint8_t>& out, std::string& err) override { return e.checkpoint_state(s, out, err); }
    bool parked_state(int id, const std::string& f, int pos, std::vector<uint8_t>& out, std::string& err) override {
        return e.parked_state(id, f, pos, out, err);
    }
    bool restore_prefix(int id, const std::string& f, int pos, size_t n, int rows, const std::vector<uint8_t>& st, std::string& err) override {
        return e.restore_prefix(id, f, pos, n, rows, st, err);
    }
    bool has_drafter() const override { return e.has_dflash(); }
    bool can_verify() const override { return true; }
    int max_verify() const override { return e.max_verify(); }
    int max_draft() const override { return e.max_draft(); }
    bool prepare_speculative(std::string& err) override { return e.prepare_speculative(err); }
    bool verify(const int32_t* t, int m, int pos, float* l, int32_t* am, std::string& err) override { return e.verify(t, m, pos, l, am, err); }
    bool commit(int n, std::string& err) override { return e.commit(n, err); }
    bool spec_round(int32_t a, int pos, int nd, int32_t* d, int32_t* am, float* l, std::string& err) override {
        return e.spec_round(a, pos, nd, d, am, l, err);
    }
    bool can_draft_topk() const override { return e.has_dflash(); }
    bool draft_topk(int32_t t, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err) override {
        return e.draft_topk(t, pos, i, k, out, err);
    }
    bool can_tree_spec() const override { return e.has_dflash(); }
    bool draft_lattice(int32_t anchor, int pos, int32_t cand_out[15][16], float scores_out[15][16][16], std::string& err) override {
        return e.draft_lattice(anchor, pos, cand_out, scores_out, err);
    }
    bool verify_tree(const int32_t* t, const int* depth, const uint16_t* mask, int m, int pos,
                     float* l, int32_t* am, std::string& err) override {
        return e.verify_tree(t, depth, mask, m, pos, l, am, err);
    }
    bool verify_tree_topk(const int32_t* t, const int* depth, const uint16_t* mask, int m, int pos,
                          int k, float temp, std::vector<std::vector<std::pair<float, int32_t>>>& out,
                          std::vector<double>& sums_all, std::string& err) override {
        return e.verify_tree_topk(t, depth, mask, m, pos, k, temp, out, sums_all, err);
    }
    bool commit_tree(const int* accept_slots, int n, std::string& err) override {
        return e.commit_tree(accept_slots, n, err);
    }
    bool can_topk_sample() const override { return true; }
    bool decode_topk(int32_t t, int pos, int k, float temp, std::vector<std::pair<float, int32_t>>& out,
                     double& sum_all, std::string& err) override {
        return e.decode_topk(t, pos, k, temp, out, sum_all, err);
    }
    bool verify_topk(const int32_t* t, int m, int pos, int k, float temp,
                     std::vector<std::vector<std::pair<float, int32_t>>>& out, std::vector<double>& sums_all,
                     std::string& err) override {
        return e.verify_topk(t, m, pos, k, temp, out, sums_all, err);
    }
    bool read_logits_row(int row, float* dst, std::string& err) override { return e.read_logits_row(row, dst, err); }
    bool can_ingest_global_kv() const override { return true; }
    bool can_ingest_swa_kv() const override { return true; }
    uint64_t global_layer_mask() const override { return e.global_layer_mask(); }
    uint64_t dflash_tap_mask() const override { return e.dflash_tap_mask(); }
    int num_layers() const override { return e.config().n_layer; }
    int swa_window() const override { return e.config().swa_window; }
    int max_dflash_tap_rows() const override { return e.max_dflash_tap_rows(); }
    bool ingest_global_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                          const void* payload, size_t payload_len, std::string& err) override {
        return e.ingest_global_kv(layer_idx, token_start, count, dtype, kv_layout, payload, payload_len, err);
    }
    bool ingest_swa_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                       const void* payload, size_t payload_len, std::string& err) override {
        return e.ingest_swa_kv(layer_idx, token_start, count, dtype, kv_layout, payload, payload_len, err);
    }
    bool ingest_dflash_tap(int layer_idx, int row_off, int count, uint8_t dtype,
                           const void* payload, size_t payload_len, std::string& err) override {
        return e.ingest_dflash_tap(layer_idx, row_off, count, dtype, payload, payload_len, err);
    }
    bool finalize_dflash_taps(int swa_beg, int count, std::string& err) override {
        return e.finalize_dflash_taps(swa_beg, count, err);
    }
    bool sync_kv_ingest(std::string& err) override { return e.sync_kv_ingest(err); }
};

}  // namespace duet
