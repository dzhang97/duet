// remote_prefill.h - Decode-side KV15 v1/v2 client, cutover router, and fast fail-open fallback for disaggregated prefill.
// Streams global KV slices (v1/v2), SWA-2048 tail slices (v2), and DFlash-2 tap hidden states (v2) from a remote prefill
// worker (e.g. RTX 3070 Ti) directly into LlmEngine with zero extra VRAM, enforcing bounded-RAM ACK_CREDITS flow control,
// CRC32C verification, complete interval coverage checks, gaming/VRAM fallback, and transparent v2 -> v1 interop.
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
    int min_tokens = 4096;         // KV15 v2 default cutover (N >= 4096; v1 tail=2048 works at >= 4096 too)
    int min_delta = 4096;          // minimum uncached tokens delta = N - cached
    int tail_tokens = 1;           // KV15 v2 default: 1 local P100 token for exact logits + final step (2048 = v1)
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
    bool ok = false;               // true: all required slices ingested and committed
    bool fallback = false;         // true: caller should seamlessly fall back to local P100 prefill
    bool gpu_dirty = false;        // true: at least one KV_SLICE touched GPU KV before failing (caller must reset)
    bool used_v2 = false;          // true: KV15 v2 (SWA + optional DFlash taps, tail < swa_window)
    bool swa_included = false;
    bool dflash_included = false;
    int prefill_tokens = 0;        // P = N - effective_tail
    int slices_rx = 0;
    int swa_slices_rx = 0;
    int dflash_slices_rx = 0;
    int layers_done = 0;
    uint64_t bytes_rx = 0;
    double ms = 0.0;
    double dflash_inject_ms = 0.0;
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

    static bool engine_supports_v2(const LlmEngine& eng) {
        if (!eng.can_ingest_swa_kv()) return false;
        if (eng.has_drafter()) {
            if (eng.dflash_tap_mask() == 0) return false;
            if (eng.max_dflash_tap_rows() < eng.swa_window()) return false;
        }
        return true;
    }

    bool will_try_v2(int swa_window, bool engine_v2) const {
        return engine_v2 && cfg.tail_tokens < swa_window && mono_s() >= v2_downgrade_until_s_;
    }

    int planned_tail(int swa_window, bool engine_v2) const {
        return will_try_v2(swa_window, engine_v2) ? std::max(1, cfg.tail_tokens)
                                                  : std::max(cfg.tail_tokens, swa_window);
    }

    // Decide whether a prompt of length N (with best local prefix `cached`) should be delegated.
    bool should_delegate(int N, int cached, bool has_images, bool engine_supported, int swa_window,
                         std::string* skip_reason = nullptr, bool engine_v2 = true) const {
        if (!cfg.enabled()) return false;
        if (!engine_supported) { if (skip_reason) *skip_reason = "engine unsupported"; return false; }
        if (has_images) { if (skip_reason) *skip_reason = "contains images"; return false; }
        const bool v2 = will_try_v2(swa_window, engine_v2);
        const int tail = v2 ? std::max(1, cfg.tail_tokens) : std::max(cfg.tail_tokens, swa_window);
        if (N <= tail || N < cfg.min_tokens) {
            if (skip_reason) *skip_reason = "prompt below min_tokens";
            return false;
        }
        const int delta = N - cached;
        if (delta < cfg.min_delta) {
            if (skip_reason) *skip_reason = "uncached delta below min_delta";
            return false;
        }
        // Partially cached cutover: offload only when cold remote prefill beats incremental local P100 prefill.
        // v2 (no 6.5s P100 tail): delta / 330 > 0.35 + max(4.0, N / 1100)  =>  delta > 0.30 * N + 1200
        // v1 (2048-tok P100 tail): delta / 330 > 6.8 + max(4.0, (N - 2048) / 1000)  =>  delta > 0.33 * N + 1600
        const double cache_cut = v2 ? (0.30 * (double) N + 1200.0) : (0.33 * (double) N + 1600.0);
        if (cached > 0 && (double) delta <= cache_cut) {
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

    void reset_cooldown() {
        cooldown_until_s_ = 0.0;
        last_cooldown_reason_.clear();
        v2_downgrade_until_s_ = 0.0;
    }

    // Execute one KV15 v2 (or v1) remote prefill session.
    // If v2 is requested against an older v1-only worker, transparently retries once in v1 mode (tail = swa_window)
    // when N > swa_window without touching GPU state or entering worker-dead cooldown.
    // progress_fn(done_tokens_est, layers_done, total_layers, bytes_rx) is called as slices/layers arrive.
    // cancel_fn() returns 0 (continue), 1 (client disconnected), or 6 (server shutting down).
    template <class ProgressFn, class CancelFn>
    RemotePrefillResult run(LlmEngine& eng, const std::vector<int32_t>& prompt,
                            ProgressFn&& progress_fn, CancelFn&& cancel_fn) {
        const bool try_v2 = will_try_v2(eng.swa_window(), engine_supports_v2(eng));
        bool v1_retry_needed = false;
        RemotePrefillResult R = run_once(eng, prompt, try_v2, progress_fn, cancel_fn, v1_retry_needed);
        if (try_v2 && v1_retry_needed) {
            v2_downgrade_until_s_ = mono_s() + std::max(cfg.cooldown_s, 15.0);
            if ((int) prompt.size() > eng.swa_window()) {
                bool dummy = false;
                return run_once(eng, prompt, false, progress_fn, cancel_fn, dummy);
            }
        }
        return R;
    }

private:
    double cooldown_until_s_ = 0.0;
    std::string last_cooldown_reason_;
    double v2_downgrade_until_s_ = 0.0;
    uint64_t session_seq_ = 0;

    void enter_cooldown(const std::string& why) {
        if (cfg.cooldown_s > 0.0) {
            cooldown_until_s_ = mono_s() + cfg.cooldown_s;
            last_cooldown_reason_ = why;
        }
    }

    static bool merge_and_check_range(std::vector<std::pair<uint32_t, uint32_t>>& iv,
                                      uint32_t expected_beg, uint32_t expected_end) {
        if (expected_beg == expected_end) return true;
        if (iv.empty()) return false;
        std::sort(iv.begin(), iv.end());
        if (iv[0].first != expected_beg) return false;
        uint32_t cur_end = expected_beg;
        for (const auto& seg : iv) {
            if (seg.first > cur_end) return false;
            if (seg.second > cur_end) cur_end = seg.second;
        }
        return cur_end == expected_end;
    }

    template <class ProgressFn, class CancelFn>
    RemotePrefillResult run_once(LlmEngine& eng, const std::vector<int32_t>& prompt, bool use_v2,
                                 ProgressFn&& progress_fn, CancelFn&& cancel_fn, bool& v1_retry_needed) {
        v1_retry_needed = false;
        RemotePrefillResult R;
        const double t0 = mono_s();
        const int N = (int) prompt.size();
        const int expected_swa = eng.swa_window();
        const int tail = use_v2 ? std::max(1, cfg.tail_tokens) : std::max(cfg.tail_tokens, expected_swa);
        const int P = N - tail;
        R.prefill_tokens = P;
        if (P <= 0) {
            R.fallback = true; R.reason = "prompt <= tail_tokens"; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }

        const uint64_t expected_mask = eng.global_layer_mask();
        const int expected_nlayers = eng.num_layers();
        const uint64_t df_mask = (use_v2 && eng.has_drafter()) ? eng.dflash_tap_mask() : 0ULL;
        const int swa_beg = (P > expected_swa) ? (P - expected_swa) : 0;
        const int swa_cnt = P - swa_beg;

        int n_global = 0, n_swa = 0, n_df = 0;
        int global_map[64], swa_map[64], df_map[64];
        for (int l = 0; l < 64; ++l) {
            global_map[l] = swa_map[l] = df_map[l] = -1;
            if (l < expected_nlayers) {
                if (expected_mask & (1ULL << l)) global_map[l] = n_global++;
                else swa_map[l] = n_swa++;
                if (df_mask & (1ULL << l)) df_map[l] = n_df++;
            }
        }
        if (n_global <= 0) {
            R.fallback = true; R.reason = "no global layers"; R.ms = (mono_s() - t0) * 1e3;
            return R;
        }
        const int total_layers_expected = use_v2 ? expected_nlayers : n_global;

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

        // 2. Send PREFILL_REQ with token_ids[0..P) (+ optional uint64_t dflash_tap_mask in v2)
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
        if (use_v2) {
            req.req_flags = kv15::REQ_INCLUDE_SWA | (df_mask != 0 ? kv15::REQ_INCLUDE_DFLASH : 0u);
        } else {
            req.req_flags = kv15::REQ_GLOBAL_ONLY;
        }

        const bool sent_ok = (df_mask != 0)
            ? kv15::write_frame3(fd, rh, &req, sizeof(req), prompt.data(), (size_t) P * sizeof(int32_t),
                                 &df_mask, sizeof(df_mask), cfg.enable_crc, err)
            : kv15::write_frame2(fd, rh, &req, sizeof(req), prompt.data(), (size_t) P * sizeof(int32_t),
                                 cfg.enable_crc, err);
        if (!sent_ok) {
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
            // Older KV15 v1 worker rejects the trailing 8-byte dflash_tap_mask with ABORT_WORKER_OOM_OR_ERROR:
            // "PREFILL_REQ token_ids length mismatch". Detect cleanly and downgrade to v1 without cooldown!
            if (use_v2 && df_mask != 0 && h.flags == kv15::ABORT_WORKER_OOM_OR_ERROR &&
                (msg.find("PREFILL_REQ") != std::string::npos || msg.find("length") != std::string::npos)) {
                v1_retry_needed = true;
                R.fallback = true;
                R.reason = "worker rejected v2 PREFILL_REQ trailer (v1 worker)";
                R.ms = (mono_s() - t0) * 1e3;
                return R;
            }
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

        // Verify v2 capability echo in SESSION_INIT Header::flags (graceful downgrade to v1 if unsupported)
        if (use_v2) {
            const bool swa_ok = (h.flags & kv15::FLAG_SWA_INCLUDED) != 0;
            const bool df_ok = (df_mask == 0) || ((h.flags & kv15::FLAG_IS_DFLASH) != 0);
            if (!swa_ok || !df_ok) {
                send_abort(kv15::ABORT_UNKNOWN, "worker lacks KV15 v2 SWA/DFlash support");
                v1_retry_needed = true;
                R.fallback = true;
                R.reason = !swa_ok ? "worker lacks FLAG_SWA_INCLUDED (v1 worker)" : "worker lacks FLAG_IS_DFLASH";
                R.ms = (mono_s() - t0) * 1e3;
                return R;
            }
        }
        R.used_v2 = use_v2;
        R.swa_included = use_v2;
        R.dflash_included = (df_mask != 0);

        // 4. Streaming KV_SLICE ingestion loop with out-of-order interval coverage tracking
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cov_glob((size_t) n_global);
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cov_swa(use_v2 ? (size_t) n_swa : 0u);
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cov_df(df_mask != 0 ? (size_t) n_df : 0u);
        std::vector<uint8_t> layer_done_flag((size_t) std::max(expected_nlayers, 1), 0);
        uint64_t total_tok_layers_rx = 0;

        auto estimate_done_tokens = [&]() -> int {
            const int by_glob = (n_global > 0) ? (int) (total_tok_layers_rx / (uint64_t) n_global) : 0;
            if (!use_v2) return std::min(P, by_glob);
            const int by_layer = (total_layers_expected > 0)
                ? (int) (((uint64_t) P * (uint64_t) R.layers_done) / (uint64_t) total_layers_expected) : 0;
            return std::min(P, std::max(by_glob, by_layer));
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
                if ((h.flags & kv15::FLAG_IS_DFLASH) != 0) {
                    if (df_mask == 0 || h.layer_idx >= 64 || df_map[h.layer_idx] < 0) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "unexpected DFlash tap layer");
                        R.fallback = true; R.reason = "unexpected DFlash tap layer " + std::to_string(h.layer_idx);
                        R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    if (h.dtype != kv15::DTYPE_FP16 || h.kv_layout != 0 ||
                        h.token_start < (uint32_t) swa_beg || h.token_end < h.token_start || h.token_end > (uint32_t) P) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "bad DFlash tap slice header/range");
                        R.fallback = true; R.reason = "bad DFlash tap slice header/range";
                        R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    const int cnt = (int) (h.token_end - h.token_start);
                    const int row_off = (int) h.token_start - swa_beg;
                    R.gpu_dirty = true;
                    if (!eng.ingest_dflash_tap(h.layer_idx, row_off, cnt, h.dtype,
                                               payload.data(), payload.size(), err) ||
                        !eng.sync_kv_ingest(err)) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, err);
                        R.fallback = true; R.reason = "dflash tap ingest: " + err; R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    cov_df[(size_t) df_map[h.layer_idx]].emplace_back(h.token_start, h.token_end);
                    R.dflash_slices_rx++;
                } else if ((h.flags & kv15::FLAG_GLOBAL_ATTN) != 0 || !use_v2) {
                    if (h.layer_idx >= 64 || global_map[h.layer_idx] < 0) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "non-global layer with FLAG_GLOBAL_ATTN/v1");
                        R.fallback = true; R.reason = "unexpected non-global layer " + std::to_string(h.layer_idx);
                        R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    if (h.token_end < h.token_start || h.token_end > (uint32_t) P) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "bad global token range");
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
                    cov_glob[(size_t) global_map[h.layer_idx]].emplace_back(h.token_start, h.token_end);
                    total_tok_layers_rx += (uint64_t) cnt;
                } else {
                    // KV15 v2 SWA layer KV slice (flags == 0)
                    if (h.layer_idx >= 64 || swa_map[h.layer_idx] < 0) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "unexpected non-SWA layer");
                        R.fallback = true; R.reason = "unexpected non-SWA layer " + std::to_string(h.layer_idx);
                        R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    if (h.dtype != kv15::DTYPE_FP16 ||
                        h.token_start < (uint32_t) swa_beg || h.token_end < h.token_start || h.token_end > (uint32_t) P) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "bad SWA KV_SLICE header/range");
                        R.fallback = true; R.reason = "bad SWA KV_SLICE header/range";
                        R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    const int cnt = (int) (h.token_end - h.token_start);
                    R.gpu_dirty = true;
                    if (!eng.ingest_swa_kv(h.layer_idx, (int) h.token_start, cnt, h.dtype, h.kv_layout,
                                           payload.data(), payload.size(), err) ||
                        !eng.sync_kv_ingest(err)) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, err);
                        R.fallback = true; R.reason = "swa kv ingest: " + err; R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    cov_swa[(size_t) swa_map[h.layer_idx]].emplace_back(h.token_start, h.token_end);
                    R.swa_slices_rx++;
                }

                // Return flow-control credit now that H2D copy & quantize/unpack finished
                kv15::Header ack{};
                ack.msg_type = kv15::MSG_ACK_CREDITS;
                ack.session_id = sid;
                ack.seq_no = h.seq_no;
                ack.credit_delta = payload.size();
                if (!kv15::write_frame(fd, ack, nullptr, 0, cfg.enable_crc, err)) {
                    R.fallback = true; R.reason = "send ACK_CREDITS: " + err; R.ms = (mono_s() - t0) * 1e3;
                    return R;
                }
                R.slices_rx++;
                R.bytes_rx += payload.size();
                progress_fn(estimate_done_tokens(), R.layers_done, total_layers_expected, R.bytes_rx);
                continue;
            }
            if (h.msg_type == kv15::MSG_LAYER_DONE) {
                const bool valid_layer = use_v2
                    ? (h.layer_idx < (uint16_t) expected_nlayers)
                    : (h.layer_idx < 64 && global_map[h.layer_idx] >= 0);
                if (valid_layer) {
                    if (!layer_done_flag[(size_t) h.layer_idx]) {
                        layer_done_flag[(size_t) h.layer_idx] = 1;
                        R.layers_done++;
                    }
                    progress_fn(estimate_done_tokens(), R.layers_done, total_layers_expected, R.bytes_rx);
                }
                continue;
            }
            if (h.msg_type == kv15::MSG_DRAIN_DONE) {
                // Verify every global layer received complete coverage of [0, P)
                for (int gi = 0; gi < n_global; ++gi) {
                    if (!merge_and_check_range(cov_glob[(size_t) gi], 0u, (uint32_t) P)) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "incomplete global KV coverage");
                        R.fallback = true; R.reason = "incomplete global KV at DRAIN_DONE"; R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                }
                // Verify every SWA layer received complete coverage of [swa_beg, P) in v2
                if (use_v2) {
                    for (int si = 0; si < n_swa; ++si) {
                        if (!merge_and_check_range(cov_swa[(size_t) si], (uint32_t) swa_beg, (uint32_t) P)) {
                            send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "incomplete SWA KV coverage");
                            R.fallback = true; R.reason = "incomplete SWA KV at DRAIN_DONE"; R.ms = (mono_s() - t0) * 1e3;
                            return R;
                        }
                    }
                }
                // Verify every DFlash tap layer received complete coverage of [swa_beg, P)
                if (df_mask != 0) {
                    for (int di = 0; di < n_df; ++di) {
                        if (!merge_and_check_range(cov_df[(size_t) di], (uint32_t) swa_beg, (uint32_t) P)) {
                            send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, "incomplete DFlash tap coverage");
                            R.fallback = true; R.reason = "incomplete DFlash tap at DRAIN_DONE"; R.ms = (mono_s() - t0) * 1e3;
                            return R;
                        }
                    }
                }
                if (!eng.sync_kv_ingest(err)) {
                    send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, err);
                    R.fallback = true; R.reason = "sync_kv_ingest: " + err; R.ms = (mono_s() - t0) * 1e3;
                    return R;
                }
                if (df_mask != 0 && swa_cnt > 0) {
                    const double tdf0 = mono_s();
                    if (!eng.finalize_dflash_taps(swa_beg, swa_cnt, err)) {
                        send_abort(kv15::ABORT_WORKER_OOM_OR_ERROR, err);
                        R.fallback = true; R.reason = "finalize_dflash_taps: " + err; R.ms = (mono_s() - t0) * 1e3;
                        return R;
                    }
                    R.dflash_inject_ms = (mono_s() - tdf0) * 1e3;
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
                R.layers_done = total_layers_expected;
                progress_fn(P, total_layers_expected, total_layers_expected, R.bytes_rx);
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
};

}  // namespace duet
