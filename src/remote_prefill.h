// remote_prefill.h - Decode-side KV15 v1 client, cutover router, and fast fail-open fallback for disaggregated prefill.
// Streams global-layer KV slices from a remote prefill worker (e.g. RTX 3070 Ti) directly into LlmEngine::ingest_global_kv,
// enforcing bounded-RAM ACK_CREDITS flow control, CRC32C verification, full token coverage checks, and gaming/VRAM fallback.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "kv15_codec.h"
#include "llm.h"

namespace duet {

struct RemotePrefillConfig {
    std::string host;
    int port = 0;
    int min_tokens = 6144;         // cold NVMe default cutover (N >= 6144)
    int min_delta = 4096;          // minimum uncached tokens delta = N - cached
    int tail_tokens = 2048;        // local P100 tail tokens (>= swa_window; populates SWA + DFlash-2 + logits)
    uint8_t preferred_dtype = kv15::DTYPE_FP16;
    uint64_t staging_credits = 64ULL << 20;  // 64 MiB bounded staging ring (safe on 16 GB P100 host RAM)
    int connect_timeout_ms = 200;  // fast fail-open when desktop is asleep/unreachable
    int init_timeout_ms = 500;     // NVML admission check returns < 10 ms
    int stall_timeout_ms = 5000;   // mid-stream stall watchdog
    double cooldown_s = 30.0;      // backoff after unreachable / VRAM_INSUFFICIENT / WORKER_BUSY_GAMING
    bool enable_crc = true;

    bool enabled() const { return !host.empty() && port > 0; }
    std::string endpoint() const { return host + ":" + std::to_string(port); }
};

struct RemotePrefillResult {
    bool ok = false;               // true: [0, prefill_tokens) ingested for all global layers
    bool fallback = false;         // true: caller should seamlessly fall back to local P100 prefill
    bool gpu_dirty = false;        // true: at least one KV_SLICE touched GPU KV before failing (caller must reset)
    int prefill_tokens = 0;        // P = N - tail_tokens
    int slices_rx = 0;
    int layers_done = 0;
    uint64_t bytes_rx = 0;
    double ms = 0.0;
    uint16_t abort_reason = 0;
    std::string reason;            // concise human-readable fallback/error reason
};

class RemotePrefillClient {
public:
    RemotePrefillConfig cfg;
    uint64_t model_fingerprint = 0;

    static double mono_s() {
        timespec ts{};
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
    }

    // Decide whether a prompt of length N (with best local prefix `cached`) should be delegated.
    bool should_delegate(int N, int cached, bool has_images, bool engine_supported, int swa_window,
                         std::string* skip_reason = nullptr) const {
        if (!cfg.enabled()) return false;
        if (!engine_supported) { if (skip_reason) *skip_reason = "engine unsupported"; return false; }
        if (has_images) { if (skip_reason) *skip_reason = "contains images"; return false; }
        const int tail = std::max(cfg.tail_tokens, swa_window);
        if (N <= tail || N < cfg.min_tokens) {
            if (skip_reason) *skip_reason = "prompt below min_tokens";
            return false;
        }
        const int delta = N - cached;
        if (delta < cfg.min_delta) {
            if (skip_reason) *skip_reason = "uncached delta below min_delta";
            return false;
        }
        // Partially cached cutover: offload only when cold remote prefill beats incremental local P100 prefill
        // (delta / 330 > 6.8 + max(4.0, (N - 2048) / 1000)  =>  delta > 0.33 * N + 1600).
        if (cached > 0 && (double) delta <= 0.33 * (double) N + 1600.0) {
            if (skip_reason) *skip_reason = "high local cache hit";
            return false;
        }
        const double now = mono_s();
        if (now < cooldown_until_s_) {
            if (skip_reason) {
                char buf[96];
                std::snprintf(buf, sizeof buf, "cooldown %.0fs (%s)", cooldown_until_s_ - now, last_cooldown_reason_.c_str());
                *skip_reason = buf;
            }
            return false;
        }
        return true;
    }

    void reset_cooldown() { cooldown_until_s_ = 0.0; last_cooldown_reason_.clear(); }

    // Execute one KV15 v1 remote prefill session for prompt[0 .. N - tail_tokens).
    // progress_fn(done_tokens_est, layers_done, total_global_layers, bytes_rx) is called as slices arrive.
    // cancel_fn() returns 0 (continue), 1 (client disconnected), or 6 (server shutting down).
    template <class ProgressFn, class CancelFn>
    RemotePrefillResult run(LlmEngine& eng, const std::vector<int32_t>& prompt,
                            ProgressFn&& progress_fn, CancelFn&& cancel_fn) {
        RemotePrefillResult R;
        const double t0 = mono_s();
        const int N = (int) prompt.size();
        const int tail = std::max(cfg.tail_tokens, eng.swa_window());
        const int P = N - tail;
        R.prefill_tokens = P;
        if (P <= 0) {
            R.fallback = true; R.reason = "prompt <= tail_tokens"; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }

        const uint64_t expected_mask = eng.global_layer_mask();
        const int expected_nlayers = eng.num_layers();
        const int expected_swa = eng.swa_window();
        int n_global = 0;
        int global_map[64];
        for (int l = 0; l < 64; ++l) {
            if (expected_mask & (1ULL << l)) global_map[l] = n_global++;
            else global_map[l] = -1;
        }
        if (n_global <= 0) {
            R.fallback = true; R.reason = "no global layers"; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }

        // 1. Fast non-blocking connect (default 200 ms)
        std::string err;
        const int fd = kv15::connect_with_timeout(cfg.host, cfg.port, cfg.connect_timeout_ms, err);
        if (fd < 0) {
            enter_cooldown(err);
            R.fallback = true; R.reason = err; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }
        struct FdGuard { int fd; ~FdGuard() { if (fd >= 0) ::close(fd); } } fg{fd};

        const uint64_t sid = ++session_seq_;
        auto send_abort = [&](uint16_t reason, const std::string& msg = "") {
            kv15::Header ah{};
            ah.msg_type = kv15::MSG_ABORT;
            ah.flags = reason;
            ah.session_id = sid;
            std::string e2;
            kv15::write_frame(fd, ah, msg.empty() ? nullptr : msg.data(), msg.size(), cfg.enable_crc, e2);
        };
        auto is_cancelled = [&]() -> bool { return cancel_fn() != 0; };

        // 2. Send PREFILL_REQ with token_ids[0..P)
        kv15::Header rh{};
        rh.msg_type = kv15::MSG_PREFILL_REQ;
        rh.session_id = sid;
        rh.seq_no = 0;
        rh.dtype = cfg.preferred_dtype;
        rh.kv_layout = kv15::LAYOUT_HEAD_SPLIT_K_THEN_V;
        rh.token_start = 0;
        rh.token_end = (uint32_t) P;
        rh.credit_delta = cfg.staging_credits;

        kv15::PrefillReqHeader req{};
        req.model_fingerprint = model_fingerprint;
        req.total_tokens = (uint32_t) N;
        req.prefill_tokens = (uint32_t) P;
        req.preferred_dtype = cfg.preferred_dtype;
        req.req_flags = kv15::REQ_GLOBAL_ONLY;

        if (!kv15::write_frame2(fd, rh, &req, sizeof(req), prompt.data(), (size_t) P * sizeof(int32_t), cfg.enable_crc, err)) {
            enter_cooldown("send PREFILL_REQ: " + err);
            R.fallback = true; R.reason = err; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }

        // 3. Wait for SESSION_INIT (or immediate ABORT from NVML gaming/VRAM guard) within init_timeout_ms
        kv15::Header h{};
        std::vector<uint8_t> payload;
        bool timed_out = false;
        const size_t max_payload = std::max<size_t>(cfg.staging_credits, 64ULL << 20);
        if (!kv15::read_frame(fd, h, payload, max_payload, cfg.init_timeout_ms, is_cancelled, err, &timed_out)) {
            const int ccode = cancel_fn();
            if (ccode != 0) {
                send_abort((uint16_t) ccode);
                R.fallback = false; R.abort_reason = (uint16_t) ccode;
                R.reason = kv15::abort_reason_str((uint16_t) ccode);
            } else {
                enter_cooldown(timed_out ? "SESSION_INIT timeout" : err);
                R.fallback = true; R.reason = timed_out ? "SESSION_INIT timeout" : err;
            }
            R.ms = (mono_s() - t0) * 1e3;
            return R;
        }
        if (h.msg_type == kv15::MSG_ABORT) {
            R.abort_reason = h.flags;
            std::string msg(reinterpret_cast<const char*>(payload.data()), payload.size());
            std::string rstr = kv15::abort_reason_str(h.flags);
            if (!msg.empty()) rstr += ": " + msg;
            if (h.flags == kv15::ABORT_VRAM_INSUFFICIENT || h.flags == kv15::ABORT_WORKER_BUSY_GAMING ||
                h.flags == kv15::ABORT_MODEL_MISMATCH || h.flags == kv15::ABORT_SHUTTING_DOWN) {
                enter_cooldown(kv15::abort_reason_str(h.flags));
            }
            R.fallback = true; R.reason = rstr; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }
        if (h.msg_type != kv15::MSG_SESSION_INIT || h.session_id != sid || payload.size() != sizeof(kv15::SessionInitPayload)) {
            send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "unexpected SESSION_INIT");
            R.fallback = true; R.reason = "bad SESSION_INIT frame"; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }
        kv15::SessionInitPayload init{};
        std::memcpy(&init, payload.data(), sizeof(init));
        if (init.global_layer_mask != expected_mask || init.num_layers != (uint16_t) expected_nlayers ||
            init.swa_window != (uint16_t) expected_swa || init.prefill_tokens != (uint32_t) P ||
            (model_fingerprint != 0 && init.model_fingerprint != 0 && init.model_fingerprint != model_fingerprint)) {
            send_abort(kv15::ABORT_MODEL_MISMATCH, "topology or model_fingerprint mismatch");
            enter_cooldown("MODEL_MISMATCH");
            R.abort_reason = kv15::ABORT_MODEL_MISMATCH;
            R.fallback = true; R.reason = "MODEL_MISMATCH"; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }

        // 4. Streaming KV_SLICE ingestion loop with out-of-order interval coverage tracking
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cov((size_t) n_global);
        std::vector<uint8_t> layer_done_flag((size_t) n_global, 0);
        uint64_t total_tok_layers_rx = 0;

        auto merge_and_check_complete = [&](int gi) -> bool {
            auto& iv = cov[(size_t) gi];
            if (iv.empty()) return false;
            std::sort(iv.begin(), iv.end());
            uint32_t cur_end = 0;
            if (iv[0].first != 0) return false;
            for (const auto& seg : iv) {
                if (seg.first > cur_end) return false;
                if (seg.second > cur_end) cur_end = seg.second;
            }
            return cur_end == (uint32_t) P;
        };

        for (;;) {
            const int ccode = cancel_fn();
            if (ccode != 0) {
                send_abort((uint16_t) ccode);
                R.fallback = false; R.abort_reason = (uint16_t) ccode;
                R.reason = kv15::abort_reason_str((uint16_t) ccode);
                R.ms = (mono_s() - t0) * 1e3;
                return R;
            }
            if (!kv15::read_frame(fd, h, payload, max_payload, cfg.stall_timeout_ms, is_cancelled, err, &timed_out)) {
                const int cc2 = cancel_fn();
                if (cc2 != 0) {
                    send_abort((uint16_t) cc2);
                    R.fallback = false; R.abort_reason = (uint16_t) cc2;
                    R.reason = kv15::abort_reason_str((uint16_t) cc2);
                } else {
                    if (err == "CRC32C mismatch") send_abort(kv15::ABORT_CRC_ERROR, err);
                    else if (timed_out) send_abort(kv15::ABORT_TIMEOUT, "stall watchdog");
                    R.fallback = true;
                    R.reason = timed_out ? "mid-stream stall timeout" : err;
                }
                R.ms = (mono_s() - t0) * 1e3;
                return R;
            }

            if (h.msg_type == kv15::MSG_PING_PONG) {
                if ((h.flags & kv15::FLAG_PONG) == 0) {
                    kv15::Header pong{};
                    pong.msg_type = kv15::MSG_PING_PONG;
                    pong.flags = kv15::FLAG_PONG;
                    pong.session_id = sid;
                    pong.seq_no = h.seq_no;
                    std::string e2;
                    kv15::write_frame(fd, pong, nullptr, 0, cfg.enable_crc, e2);
                }
                continue;
            }
            if (h.session_id != sid) {
                send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "session_id mismatch");
                R.fallback = true; R.reason = "session_id mismatch"; R.ms = (mono_s() - t0) * 1e3;
                return R;
            }
            if (h.msg_type == kv15::MSG_ABORT) {
                R.abort_reason = h.flags;
                std::string msg(reinterpret_cast<const char*>(payload.data()), payload.size());
                std::string rstr = kv15::abort_reason_str(h.flags);
                if (!msg.empty()) rstr += ": " + msg;
                if (h.flags == kv15::ABORT_VRAM_INSUFFICIENT || h.flags == kv15::ABORT_WORKER_BUSY_GAMING) {
                    enter_cooldown(kv15::abort_reason_str(h.flags));
                }
                R.fallback = true; R.reason = rstr; R.ms = (mono_s() - t0) * 1e3;
                return R;
            }
            if (h.msg_type == kv15::MSG_KV_SLICE) {
                if (h.layer_idx >= 64 || global_map[h.layer_idx] < 0) {
                    send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "non-global layer in v1");
                    R.fallback = true; R.reason = "unexpected non-global layer " + std::to_string(h.layer_idx);
                    R.ms = (mono_s() - t0) * 1e3;
                    return R;
                }
                if (h.token_end < h.token_start || h.token_end > (uint32_t) P) {
                    send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "bad token range");
                    R.fallback = true; R.reason = "bad KV_SLICE token range"; R.ms = (mono_s() - t0) * 1e3;
                    return R;
                }
                const int cnt = (int) (h.token_end - h.token_start);
                R.gpu_dirty = true;
                if (!eng.ingest_global_kv(h.layer_idx, (int) h.token_start, cnt, h.dtype, h.kv_layout,
                                          payload.data(), payload.size(), err) ||
                    !eng.sync_kv_ingest(err)) {
                    send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, err);
                    R.fallback = true; R.reason = "kv ingest: " + err; R.ms = (mono_s() - t0) * 1e3;
                    return R;
                }
                // Return flow-control credit now that H2D copy & quantize finished
                kv15::Header ack{};
                ack.msg_type = kv15::MSG_ACK_CREDITS;
                ack.session_id = sid;
                ack.seq_no = h.seq_no;
                ack.credit_delta = payload.size();
                if (!kv15::write_frame(fd, ack, nullptr, 0, cfg.enable_crc, err)) {
                    R.fallback = true; R.reason = "send ACK_CREDITS: " + err; R.ms = (mono_s() - t0) * 1e3;
                    return R;
                }
                const int gi = global_map[h.layer_idx];
                cov[(size_t) gi].emplace_back(h.token_start, h.token_end);
                R.slices_rx++;
                R.bytes_rx += payload.size();
                total_tok_layers_rx += (uint64_t) cnt;
                const int est_done = std::min(P, (int) (total_tok_layers_rx / (uint64_t) n_global));
                progress_fn(est_done, R.layers_done, n_global, R.bytes_rx);
                continue;
            }
            if (h.msg_type == kv15::MSG_LAYER_DONE) {
                if (h.layer_idx < 64 && global_map[h.layer_idx] >= 0) {
                    const int gi = global_map[h.layer_idx];
                    if (!layer_done_flag[(size_t) gi]) {
                        layer_done_flag[(size_t) gi] = 1;
                        R.layers_done++;
                    }
                    const int est_done = std::min(P, (int) (total_tok_layers_rx / (uint64_t) n_global));
                    progress_fn(est_done, R.layers_done, n_global, R.bytes_rx);
                }
                continue;
            }
            if (h.msg_type == kv15::MSG_DRAIN_DONE) {
                // Verify every global layer received complete coverage of [0, P)
                for (int gi = 0; gi < n_global; ++gi) {
                    if (!merge_and_check_complete(gi)) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "incomplete global KV coverage");
                        R.fallback = true; R.reason = "incomplete global KV at DRAIN_DONE"; R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                }
                if (!eng.sync_kv_ingest(err)) {
                    send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, err);
                    R.fallback = true; R.reason = "sync_kv_ingest: " + err; R.ms = (mono_s() - t0) * 1e3;
                    return R;
                }
                // Final commit ACK
                kv15::Header ack{};
                ack.msg_type = kv15::MSG_ACK_CREDITS;
                ack.flags = kv15::FLAG_FINAL_SLICE;
                ack.session_id = sid;
                ack.seq_no = h.seq_no;
                ack.credit_delta = 0;
                std::string e2;
                kv15::write_frame(fd, ack, nullptr, 0, cfg.enable_crc, e2);
                R.layers_done = n_global;
                progress_fn(P, n_global, n_global, R.bytes_rx);
                R.ok = true;
                R.ms = (mono_s() - t0) * 1e3;
                return R;
            }
            send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "unknown msg_type");
            R.fallback = true; R.reason = "unexpected msg_type " + std::to_string(h.msg_type);
            R.ms = (mono_s() - t0) * 1e3;
            return R;
        }
    }

private:
    double cooldown_until_s_ = 0.0;
    std::string last_cooldown_reason_;
    uint64_t session_seq_ = 0;

    void enter_cooldown(const std::string& why) {
        if (cfg.cooldown_s > 0.0) {
            cooldown_until_s_ = mono_s() + cfg.cooldown_s;
            last_cooldown_reason_ = why;
        }
    }
};

}  // namespace duet
