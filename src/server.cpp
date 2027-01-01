// server.cpp - duet-server: OpenAI-compatible HTTP API for the duet engine with prefix reuse.
//
//   POST /v1/chat/completions   (messages, tools, stream, max_tokens, temperature, top_p, top_k, min_p, seed, stop,
//                                presence_penalty, frequency_penalty,
//                                reasoning_effort)
//   POST /v1/responses          — OpenAI Responses API (input items, function tools, reasoning items, streaming events,
//                                previous_response_id)
//   POST /v1/completions        (raw prompt: a string, special-token strings recognised, or token ids)
//   GET  /v1/models, /health
//
// Prefix reuse: the engine holds one live sequence. A request whose prompt extends the live tokens only prefills the
// new suffix. Otherwise the longest checkpoint (taken at the end of every prompt) that is a prefix of both the request
// and the live sequence is restored, and only the remainder is prefilled. A request identical to a checkpointed prompt
// reuses the stored last-token logits and prefills nothing. Before a request replaces the live sequence, the latest
// prompt-end checkpoint of it (>= --park-min tokens) is parked in host memory with its global-attention KV; a later
// request that starts with a parked sequence restores it (bit-exact) instead of prefilling it again. The sequence's other
// checkpoints (message starts, earlier prompt ends) stay with the record as restore points (recurrent state only, host
// memory up to --points-mb): a request that shares only part of it (a rewritten last message, a side request branched
// off the conversation) restores the record's KV up to the point.
#include <cuda_runtime.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <dirent.h>
#include <signal.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <deque>
#include <functional>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <thread>
#include <unordered_set>
#include <vector>

#include "chat.h"
#include "chat_format.h"
#include "gguf.h"
#include "llm.h"
#include "http.h"
#include "jsonv.h"
#include "remote_prefill.h"
#include "spec.h"
#include "tokenizer.h"
#include "vision.h"

using namespace duet;

namespace {

// set by the signal thread: generation stops and prefill stops between pieces (its progress is parked), then the cache is saved
std::atomic<bool> g_stopping{false};

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
long long unix_time() { return (long long) std::time(nullptr); }

// ---------------------------------------------------------------- sampling
// ---------------------------------------------------------------- engine service (one live sequence)
// sk: the steering setting the state was computed with (engine steer_key; 0 unsteered): states match only the same one
struct Ckpt { int slot; std::vector<int32_t> toks; std::vector<float> logits; uint64_t used = 0; uint64_t sk = 0; };
// a restore point inside a parked record: the recurrent state after toks[0, pos) (host memory; the KV is the record's)
struct Point { int pos = 0; std::shared_ptr<std::vector<uint8_t>> st; uint64_t used = 0; };
// parked conversation state: in the engine's pinned pool (id != 0) and / or in a record file (SSD tier); prefix = shared
// system block (kept when its conversation is superseded); pts = earlier message boundaries of the same sequence
struct Parked {
    int id = 0;
    std::string file;
    int pos = 0; size_t bytes = 0;
    std::vector<int32_t> toks; std::vector<float> logits;
    bool prefix = false;
    uint64_t used = 0;
    uint64_t sk = 0;
    std::vector<Point> pts;
};
struct PrepStats {
    int prompt = 0, cached = 0, prefilled = 0; double ms = 0; bool parked = false, unparked = false, from_disk = false, point = false;
    int pics = 0, pic_tokens = 0, encoded = 0; double enc_ms = 0;
    bool remote_delegated = false, remote_v2 = false;
    int remote_tokens = 0, local_tail_tokens = 0;
    double remote_ms = 0.0, remote_dflash_ms = 0.0, tail_ms = 0.0;
    std::string remote_fallback, remote_skip;
};
// a picture of the request: its image tokens are the prompt's [start, start + nx * ny), with keys derived from the
// picture's hash (so the prompt cache matches the same picture in any conversation)
struct Pic {
    uint64_t hash = 0;                     // of the file bytes and the token grid
    int nx = 0, ny = 0, start = 0;
    std::vector<uint8_t> bytes;            // the picture file (prepared again only if it must be encoded)
    std::shared_ptr<VisionInput> in;       // prepared pixels, when already at hand
    int ntok() const { return nx * ny; }
};
struct PicSet {
    std::vector<Pic> pics;
    std::vector<int32_t> rpos;             // M-RoPE models: [prompt][3] positions
    int delta = 0;                         // rope position - cache position after the prompt
};

class Service {
public:
    std::unique_ptr<LlmEngine> engp;
    std::unique_ptr<ChatFormat> fmt;
    Tokenizer tk;
    std::string model_name = "inkling-2-mini";
    SampleParams defaults;
    bool loop_guard = true;     // end reasoning that has turned into a loop (ThinkGuard)
    int reasoning_budget = -1;  // end reasoning at this many tokens (-1: no limit)
    int max_ctx = 0, vocab = 0;
    std::mutex mu;   // one request on the engine at a time
    int req_fd = -1; // active client socket while mu is held (for disconnect detection)
    // pictures
    std::unique_ptr<VisionTower> vision;
    int32_t image_pad = -1;                // the template's one-per-picture placeholder token
    const PicSet* pics = nullptr;          // the running request's pictures (set under mu)
    // disaggregated prefill client (optional: --prefill-worker HOST:PORT)
    RemotePrefillClient remote_prefill;

    // live progress for long prefill / decode (lock-free reads from GET /status + live TTY bar / stderr heartbeats)
    struct LiveProgress {
        // 0 = idle, 1 = restore, 2 = prefill, 3 = decode
        std::atomic<int> phase{0};
        // 0 = local, 1 = remote, 2 = remote+tail
        std::atomic<int> prefill_mode{0};
        std::atomic<int> prompt_tokens{0};
        std::atomic<int> cached_tokens{0};
        std::atomic<int> prefill_done{0};
        std::atomic<int> prefill_total{0};
        std::atomic<int> decode_done{0};
        std::atomic<int> decode_max{0};
        std::atomic<int> live_ctx{0};
        std::atomic<double> t_phase{0.0};
        int prefill_base = 0;      // under mu
        double last_log_s = 0.0;   // under mu
    } prog;
    bool tty_err = ::isatty(STDERR_FILENO) != 0;
    std::mutex tty_mu;
    bool tty_dirty = false;
    static void fmt_dur(double s, char* buf, size_t n) {
        const int t = std::max(0, (int) std::lround(s));
        if (t < 60) std::snprintf(buf, n, "%ds", t);
        else if (t < 3600) std::snprintf(buf, n, "%dm%02ds", t / 60, t % 60);
        else std::snprintf(buf, n, "%dh%02dm", t / 3600, (t % 3600) / 60);
    }
    void clear_live_line() {
        if (!tty_err) return;
        std::lock_guard<std::mutex> lk(tty_mu);
        if (tty_dirty) { std::fputs("\r\033[K", stderr); std::fflush(stderr); tty_dirty = false; }
    }
    void draw_live_line() {
        if (!tty_err) return;
        std::lock_guard<std::mutex> lk(tty_mu);
        const int ph = prog.phase.load(std::memory_order_relaxed);
        if (ph == 0) {
            if (tty_dirty) { std::fputs("\r\033[K", stderr); std::fflush(stderr); tty_dirty = false; }
            return;
        }
        const double tph = prog.t_phase.load(std::memory_order_relaxed);
        const double el = tph > 0 ? std::max(0.0, now_s() - tph) : 0.0;
        char eb[24], etab[24], line[256] = "";
        fmt_dur(el, eb, sizeof eb);
        if (ph == 1) {
            if (el < 0.5) return;
            std::snprintf(line, sizeof line, "[duet-server] restore: %d cached tokens from disk... (%s)",
                          prog.cached_tokens.load(std::memory_order_relaxed), eb);
        } else if (ph == 2) {
            const int done = prog.prefill_done.load(std::memory_order_relaxed);
            const int tot  = prog.prefill_total.load(std::memory_order_relaxed);
            const int pm   = prog.prefill_mode.load(std::memory_order_relaxed);
            const char* ptag = pm == 1 ? "prefill (remote)" : (pm == 2 ? "prefill (remote+tail)" : "prefill");
            if (tot <= 0 || (pm == 0 && tot <= batch_ && el < 1.0)) return;
            const double frac = std::max(0.0, std::min(1.0, (double) done / tot));
            const int fill = (int) std::lround(frac * 20.0);
            char bar[21];
            for (int i = 0; i < 20; ++i) bar[i] = i < fill ? '=' : (i == fill && done < tot ? '>' : ' ');
            bar[20] = '\0';
            if (done <= 0 || el < 0.05) {
                std::snprintf(line, sizeof line, "[duet-server] %s [%s] 0/%d (0.0%%) | %s", ptag, bar, tot, eb);
            } else {
                const double tps = done / el;
                fmt_dur((tot - done) / std::max(1e-6, tps), etab, sizeof etab);
                std::snprintf(line, sizeof line, "[duet-server] %s [%s] %d/%d (%.1f%%) | %.1f t/s | %s | ETA %s",
                              ptag, bar, done, tot, 100.0 * frac, tps, eb, etab);
            }
        } else if (ph == 3) {
            if (el < 0.8) return;
            const int done = prog.decode_done.load(std::memory_order_relaxed);
            const double tps = el > 0.05 ? done / el : 0.0;
            std::snprintf(line, sizeof line, "[duet-server] decode: %d tok | %.1f t/s | %s | ctx %d",
                          done, tps, eb, prog.live_ctx.load(std::memory_order_relaxed));
        }
        if (line[0]) {
            std::fprintf(stderr, "\r\033[K%s", line);
            std::fflush(stderr);
            tty_dirty = true;
        }
    }
    struct PhaseGuard {
        Service& S;
        ~PhaseGuard() { S.prog.phase.store(0, std::memory_order_relaxed); S.clear_live_line(); }
    };

    // auto-save state (all defaults active when --cache-dir is set; 0 disables each trigger)
    double auto_save_idle = 60.0;          // save to SSD after this many idle seconds
    double auto_save_max  = 300.0;         // save at least this often during active turns or long prefills
    std::atomic<bool> req_busy{false};
    std::atomic<double> last_activity_s{0.0};
    std::atomic<double> last_save_atomic{0.0};
    double last_save_s_ = 0.0;

    bool prepare(const std::vector<int32_t>& prompt, std::vector<float>& logits, PrepStats& st, std::string& err, double steer = 0) {
        // steering of this request (prompt and generation): cached states computed with another setting do not match
        if (!engp->set_steer((float) steer, err)) return false;
        cur_sk_ = engp->steer_key();
        // text prefills turn with their cache positions; the picture prompt's own positions come with each call
        const bool mrope = engp->uses_mrope();
        if (mrope) engp->set_rope_delta(0);
        enc_n_ = 0; enc_ms_ = 0;
        const bool ok = prepare_inner(prompt, logits, st, err);
        if (pics) {
            st.pics = (int) pics->pics.size();
            for (const Pic& p : pics->pics) st.pic_tokens += p.ntok();
            st.encoded = enc_n_; st.enc_ms = enc_ms_;
        }
        if (ok && mrope && pics) engp->set_rope_delta(pics->delta);
        return ok;
    }
    bool prepare_inner(const std::vector<int32_t>& prompt, std::vector<float>& logits, PrepStats& st, std::string& err) {
        PhaseGuard pg{*this};
        const double t0 = now_s();
        st = PrepStats{}; st.prompt = (int) prompt.size();
        if (prompt.empty()) { err = "empty prompt"; return false; }
        if ((int) prompt.size() >= max_ctx) { err = "prompt exceeds the context size (" + std::to_string(max_ctx) + ")"; return false; }
        auto lcp = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            size_t i = 0; while (i < a.size() && i < b.size() && a[i] == b[i]) ++i; return i;
        };
        const size_t l_live = live_sk_ == cur_sk_ ? lcp(live_, prompt) : 0;
        if (std::getenv("DUET_DEBUG_CACHE")) {
            std::fprintf(stderr, "[cache] live %zu prompt %zu lcp %zu:", live_.size(), prompt.size(), l_live);
            for (size_t i = l_live > 3 ? l_live - 3 : 0; i < l_live + 4 && i < std::max(live_.size(), prompt.size()); ++i)
                std::fprintf(stderr, " [%zu] live=%d prompt=%d", i, i < live_.size() ? live_[i] : -1, i < prompt.size() ? prompt[i] : -1);
            std::fprintf(stderr, "\n");
        }
        // Check if any parked record (RAM pool or SSD) or restore point matches further than the current live sequence.
        // Without this check, an empty live_ (right after startup, model switch, or an aborted prefill) satisfies
        // l_live == live_.size() == 0 and would bypass the entire parked cache!
        bool parked_longer = false;
        if (!live_.empty() && l_live == live_.size() && live_.size() < prompt.size()) {
            for (const Parked& q : pk_) {
                if (q.sk != cur_sk_ || !alive(q)) continue;
                const size_t l = lcp(q.toks, prompt);
                if (l == q.toks.size() && l > live_.size() && !(l == prompt.size() && q.logits.empty())) { parked_longer = true; break; }
                for (const Point& p : q.pts)
                    if ((size_t) p.pos <= l && (size_t) p.pos < prompt.size() && (size_t) p.pos > live_.size()) { parked_longer = true; break; }
                if (parked_longer) break;
            }
        }
        // Disaggregated prefill check: estimate best local cached prefix (without disk I/O) before deciding
        // whether offloading prompt[0 .. N - tail) to the remote prefill worker beats local incremental prefill.
        if (remote_prefill.cfg.enabled()) {
            size_t best_local_cached = 0;
            if (!live_.empty() && l_live == live_.size() && live_.size() < prompt.size()) {
                best_local_cached = live_.size();
            }
            for (const Ckpt& c : ck_) {
                if (c.toks.empty() || c.sk != cur_sk_ || c.sk != live_sk_ || c.toks.size() > prompt.size() || c.toks.size() > live_.size()) continue;
                if (c.toks.size() == prompt.size() && c.logits.empty()) continue;
                if (lcp(c.toks, prompt) == c.toks.size() && lcp(c.toks, live_) == c.toks.size())
                    best_local_cached = std::max(best_local_cached, c.toks.size());
            }
            for (const Parked& q : pk_) {
                if (q.sk != cur_sk_ || !alive(q)) continue;
                const size_t l = lcp(q.toks, prompt);
                if (l == q.toks.size() && !(l == prompt.size() && q.logits.empty())) {
                    best_local_cached = std::max(best_local_cached, l);
                    continue;
                }
                for (const Point& p : q.pts)
                    if ((size_t) p.pos <= l && (size_t) p.pos < prompt.size())
                        best_local_cached = std::max(best_local_cached, (size_t) p.pos);
            }
            const bool has_images = pics && !pics->pics.empty();
            const bool eng_v2 = remote_prefill.engine_supports_v2(*engp);
            std::string skip_why;
            if (remote_prefill.should_delegate((int) prompt.size(), (int) best_local_cached, has_images,
                                               engp->can_ingest_global_kv(), engp->swa_window(), &skip_why, eng_v2)) {
                // Save current live sequence before overwriting GPU KV
                park_live(prompt, st);
                const int N = (int) prompt.size();
                const bool plan_v2 = remote_prefill.will_try_v2(engp->swa_window(), eng_v2);
                const int tail = remote_prefill.planned_tail(engp->swa_window(), eng_v2);
                const int P = N - tail;
                prog.prompt_tokens.store(N, std::memory_order_relaxed);
                prog.cached_tokens.store(0, std::memory_order_relaxed);
                prog.prefill_base = 0;
                prog.prefill_done.store(0, std::memory_order_relaxed);
                prog.prefill_total.store(N, std::memory_order_relaxed);
                prog.live_ctx.store(0, std::memory_order_relaxed);
                prog.prefill_mode.store(1, std::memory_order_relaxed);
                const double tpf = now_s();
                prog.t_phase.store(tpf, std::memory_order_relaxed);
                prog.last_log_s = tpf;
                prog.phase.store(2, std::memory_order_relaxed);
                clear_live_line();
                std::fprintf(stderr, "[duet-server] prefill: delegating (%s) to %s (remote %d + local tail %d = %d tokens; local cached %zu)\n",
                             plan_v2 ? "KV15 v2" : "KV15 v1", remote_prefill.cfg.endpoint().c_str(), P, tail, N, best_local_cached);
                std::fflush(stderr);
                if (tty_err) draw_live_line();

                auto progress_cb = [&](int done_est, int layers_done, int n_layers_exp, uint64_t) {
                    prog.prefill_done.store(done_est, std::memory_order_relaxed);
                    prog.live_ctx.store(done_est, std::memory_order_relaxed);
                    const double now = now_s();
                    if (tty_err) {
                        draw_live_line();
                    } else if (now - prog.last_log_s >= 10.0) {
                        const double el = std::max(1e-6, now - tpf);
                        const double tps = done_est / el;
                        std::fprintf(stderr, "[duet-server] prefill (remote): %d/%d tokens (layers %d/%d, %.1f t/s, elapsed %.0fs)\n",
                                     done_est, N, layers_done, n_layers_exp, tps, el);
                        std::fflush(stderr);
                        prog.last_log_s = now;
                    }
                };
                auto cancel_cb = [&]() -> int {
                    if (g_stopping) return kv15::ABORT_SHUTTING_DOWN;
                    if (req_fd >= 0 && !client_alive(req_fd)) return kv15::ABORT_CLIENT_DISCONNECTED;
                    return 0;
                };

                const RemotePrefillResult rr = remote_prefill.run(*engp, prompt, progress_cb, cancel_cb);
                if (rr.ok) {
                    if (plan_v2 && !rr.used_v2) {
                        clear_live_line();
                        std::fprintf(stderr, "[duet-server] prefill: worker %s lacks KV15 v2 support — transparently downgraded to KV15 v1 (remote %d + local tail %d)\n",
                                     remote_prefill.cfg.endpoint().c_str(), rr.prefill_tokens, N - rr.prefill_tokens);
                        std::fflush(stderr);
                    }
                    st.remote_delegated = true;
                    st.remote_v2 = rr.used_v2;
                    st.remote_tokens = rr.prefill_tokens;
                    st.local_tail_tokens = N - rr.prefill_tokens;
                    st.remote_ms = rr.ms;
                    st.remote_dflash_ms = rr.dflash_inject_ms;
                    st.cached = 0;
                    st.prefilled = N;
                    logits.assign((size_t) vocab, 0.f);
                    prog.prefill_mode.store(2, std::memory_order_relaxed);
                    prog.prefill_done.store(rr.prefill_tokens, std::memory_order_relaxed);
                    prog.live_ctx.store(rr.prefill_tokens, std::memory_order_relaxed);
                    if (tty_err) draw_live_line();
                    const double t_tail0 = now_s();
                    const size_t ts = fmt ? fmt->turn_start(tk, prompt) : 0;
                    int tslot = -1;
                    if (ts > (size_t) rr.prefill_tokens && ts + 1 < prompt.size()) tslot = alloc_slot();
                    int reached = rr.prefill_tokens;
                    if (!prefill_span(prompt, rr.prefill_tokens, N, logits.data(), tslot >= 0 ? (int) ts : -1, tslot, reached, err)) {
                        park_partial(prompt, reached); live_.clear(); return false;
                    }
                    st.tail_ms = (now_s() - t_tail0) * 1e3;
                    if (tslot >= 0) register_ckpt(tslot, std::vector<int32_t>(prompt.begin(), prompt.begin() + ts), {});
                    live_ = prompt;
                    live_sk_ = cur_sk_;
                    save_ckpt(prompt, logits);
                    st.ms = (now_s() - t0) * 1e3;
                    return true;
                }
                if (!rr.fallback) {
                    engp->reset();
                    live_.clear();
                    err = rr.reason;
                    return false;
                }
                // Fast fail-open fallback to local 2x P100 prefill
                st.remote_fallback = rr.reason;
                clear_live_line();
                std::fprintf(stderr, "[duet-server] prefill: remote %s rejected/unavailable (%s) — falling back to local P100\n",
                             remote_prefill.cfg.endpoint().c_str(), rr.reason.c_str());
                std::fflush(stderr);
                prog.prefill_mode.store(0, std::memory_order_relaxed);
                if (rr.gpu_dirty) {
                    engp->reset();
                    live_.clear();
                    live_sk_ = cur_sk_;
                }
            } else if (!skip_why.empty()) {
                st.remote_skip = skip_why;
            }
        }
        prog.prefill_mode.store(0, std::memory_order_relaxed);

        int start = -1;
        if (!live_.empty() && !parked_longer && l_live == live_.size() && live_.size() < prompt.size()) {
            start = (int) live_.size();   // pure extension of the live sequence
        } else {
            // the live sequence is about to be replaced: keep its latest prompt-end state in host memory
            park_live(prompt, st);
            // longest checkpoint that is a prefix of the prompt and of the live tokens (its global KV is still live)
            Ckpt* best = nullptr;
            for (Ckpt& c : ck_) {
                // (its global KV is the live sequence's: computed with the same steering only if the live one was)
                if (c.toks.empty() || c.sk != cur_sk_ || c.sk != live_sk_ || c.toks.size() > prompt.size() || c.toks.size() > live_.size()) continue;
                if (c.toks.size() == prompt.size() && c.logits.empty()) continue;
                if (lcp(c.toks, prompt) != c.toks.size() || lcp(c.toks, live_) != c.toks.size()) continue;
                if (!best || c.toks.size() > best->toks.size()) best = &c;
            }
            // or a parked sequence (any earlier conversation) that is a longer prefix of the prompt, or a restore point
            // inside one (a message boundary the prompt shares with it: the client rewrote a later message, or a
            // side request branched off the conversation there)
            Parked* pbest = nullptr; Point* ptbest = nullptr; size_t plen = 0;
            for (Parked& q : pk_) {
                if (q.sk != cur_sk_ || !alive(q)) continue;
                const size_t l = lcp(q.toks, prompt);
                if (l == q.toks.size() && !(l == prompt.size() && q.logits.empty())) {
                    if (l > plen) { pbest = &q; ptbest = nullptr; plen = l; }
                    continue;
                }
                for (Point& p : q.pts)
                    if ((size_t) p.pos <= l && (size_t) p.pos < prompt.size() && (size_t) p.pos > plen) { pbest = &q; ptbest = &p; plen = (size_t) p.pos; }
            }
            if (pbest && (!best || plen > best->toks.size())) {
                int pos = 0;
                st.from_disk = !(pbest->id && engp->parked_alive(pbest->id));
                prog.prompt_tokens.store((int) prompt.size(), std::memory_order_relaxed);
                prog.cached_tokens.store((int) plen, std::memory_order_relaxed);
                prog.t_phase.store(now_s(), std::memory_order_relaxed);
                prog.phase.store(1, std::memory_order_relaxed);
                if (!tty_err && st.from_disk && plen >= 16384) {
                    std::fprintf(stderr, "[duet-server] restore: loading %zu cached tokens from disk%s...\n", plen, ptbest ? " (restore point)" : "");
                    std::fflush(stderr);
                }
                if (ptbest) {
                    pbest->used = ptbest->used = ++tick_;
                    std::string e2;
                    if (!engp->restore_prefix(st.from_disk ? 0 : pbest->id, pbest->file, pbest->pos, pbest->bytes, ptbest->pos, *ptbest->st, e2)) {
                        // (the state may be half loaded: start over)
                        std::fprintf(stderr, "[duet-server] restore point: %s\n", e2.c_str());
                        pbest->pts.erase(pbest->pts.begin() + (ptbest - pbest->pts.data()));
                        engp->reset(); live_.clear(); live_sk_ = cur_sk_;
                        return prepare_inner(prompt, logits, st, err);
                    }
                    if (st.from_disk) ::utimensat(AT_FDCWD, pbest->file.c_str(), nullptr, 0);
                    pos = ptbest->pos;
                    st.point = true;
                } else if (!restore(*pbest, pos, err)) return false;
                st.unparked = true;
                live_.assign(prompt.begin(), prompt.begin() + pos);
                live_sk_ = cur_sk_;
                // keep the restored state as a checkpoint: a restore point of this sequence when it is parked again
                if (engp->state_bytes() > 0 && pos >= park_min_ && (size_t) pos < prompt.size()) {
                    bool have = false;
                    for (Ckpt& c : ck_) if (c.sk == cur_sk_ && c.toks.size() == (size_t) pos && lcp(c.toks, prompt) == (size_t) pos) have = true;
                    std::string e2;
                    const int slot = have ? -1 : alloc_slot();
                    if (slot >= 0 && engp->save_checkpoint(slot, pos, e2)) register_ckpt(slot, std::vector<int32_t>(prompt.begin(), prompt.begin() + pos), {});
                }
                if ((size_t) pos == prompt.size()) {
                    logits = pbest->logits;
                    st.cached = pos; st.prefilled = 0; st.ms = (now_s() - t0) * 1e3;
                    return true;
                }
                start = pos;
            } else if (best) {
                int pos = 0;
                if (!engp->restore_checkpoint(best->slot, pos, err)) return false;
                best->used = ++tick_;
                live_.assign(prompt.begin(), prompt.begin() + pos);
                live_sk_ = cur_sk_;
                if ((size_t) pos == prompt.size()) {   // identical prompt: reuse its logits
                    logits = best->logits;
                    st.cached = pos; st.prefilled = 0; st.ms = (now_s() - t0) * 1e3;
                    return true;
                }
                start = pos;
            } else {
                engp->reset();
                live_.clear();
                live_sk_ = cur_sk_;
                start = 0;
            }
        }
        st.cached = start;
        st.prefilled = (int) prompt.size() - start;
        prog.prompt_tokens.store((int) prompt.size(), std::memory_order_relaxed);
        prog.cached_tokens.store(start, std::memory_order_relaxed);
        prog.prefill_base = start;
        prog.prefill_done.store(0, std::memory_order_relaxed);
        prog.prefill_total.store(st.prefilled, std::memory_order_relaxed);
        prog.live_ctx.store(start, std::memory_order_relaxed);
        const double tpf = now_s();
        prog.t_phase.store(tpf, std::memory_order_relaxed);
        prog.last_log_s = tpf;
        prog.phase.store(2, std::memory_order_relaxed);
        if (!tty_err && st.prefilled > 2 * batch_) {
            std::fprintf(stderr, "[duet-server] prefill: local %d tokens (cached %d / %zu)%s\n",
                         st.prefilled, start, prompt.size(),
                         !st.remote_fallback.empty() ? (" [after remote fallback: " + st.remote_fallback + "]").c_str() :
                         (!st.remote_skip.empty() ? (" [remote skipped: " + st.remote_skip + "]").c_str() : ""));
            std::fflush(stderr);
        }
        if (tty_err && st.prefilled > batch_) draw_live_line();
        logits.assign((size_t) vocab, 0.f);
        // shared prefix (system prompt + tools): parked once, so new conversations with the same system block start there
        const size_t pe = fmt ? fmt->prefix_end(tk, prompt) : 0;
        if (pe > (size_t) start && (int) pe >= park_min_ && pe + 1 < prompt.size()) {
            bool have = false;
            for (const Parked& q : pk_) if (q.sk == cur_sk_ && q.toks.size() == pe && lcp(q.toks, prompt) == pe && alive(q)) have = true;
            if (!have) {
                const int slot = alloc_slot();
                int reached = start;
                if (!prefill_span(prompt, start, (int) pe, nullptr, -1, -1, reached, err)) { park_partial(prompt, reached); live_.clear(); return false; }
                live_.assign(prompt.begin(), prompt.begin() + pe);
                start = (int) pe;
                std::vector<int32_t> pt(prompt.begin(), prompt.begin() + pe);
                std::string e2;
                if (engp->save_checkpoint(slot, (int) pe, e2)) {
                    register_ckpt(slot, pt, {});
                    if (park_slot(slot, pt, {}, true, cur_sk_)) st.parked = true;
                }
            }
        }
        // checkpoint at the start of the last message too (the next request may rewrite it, or branch off there):
        // taken inside the same forward
        const size_t ts = fmt ? fmt->turn_start(tk, prompt) : 0;
        int tslot = -1;
        if (ts > (size_t) start && ts + 1 < prompt.size()) {
            bool have = false;
            for (Ckpt& c : ck_) if (c.sk == cur_sk_ && c.toks.size() == ts && lcp(c.toks, prompt) == ts) { have = true; c.used = ++tick_; }
            if (!have) tslot = alloc_slot();
        }
        int reached = start;
        if (!prefill_span(prompt, start, (int) prompt.size(), logits.data(), tslot >= 0 ? (int) ts : -1, tslot, reached, err)) {
            park_partial(prompt, reached); live_.clear(); return false;
        }
        if (tslot >= 0) register_ckpt(tslot, std::vector<int32_t>(prompt.begin(), prompt.begin() + ts), {});
        live_ = prompt;
        save_ckpt(prompt, logits);
        st.ms = (now_s() - t0) * 1e3;
        return true;
    }
    int batch_ = 2048;   // the engine's prefill chunk
    // prefill prompt[a, b) at position a (logits of the last token into `logits`; checkpoint after `snap` tokens into
    // `sslot`). Long spans run in pieces of one engine chunk so a shutdown can stop between them; the engine splits a
    // single call at the same boundaries (the last call takes the final 1-2 chunks), so the results are identical.
    // `reached`: position of the state when it returns.
    bool prefill_span(const std::vector<int32_t>& prompt, int a, int b, float* logits, int snap, int sslot, int& reached, std::string& err) {
        reached = a;
        static const bool whole = std::getenv("DUET_NO_PIECES") != nullptr;   // A/B: one engine call
        while (!whole && b - a > 2 * batch_) {
            if (g_stopping) { err = "server shutting down"; return false; }
            if (req_fd >= 0 && !client_alive(req_fd)) { err = "client disconnected"; return false; }
            const int e = a + batch_;
            const bool here = sslot >= 0 && snap > a && snap < e;
            if (!prefill_call(prompt, a, e - a, nullptr, here ? snap : -1, here ? sslot : -1, err)) return false;
            reached = e;
            const int done = std::max(0, reached - prog.prefill_base);
            const int tot = prog.prefill_total.load(std::memory_order_relaxed);
            prog.prefill_done.store(done, std::memory_order_relaxed);
            prog.live_ctx.store(reached, std::memory_order_relaxed);
            const double now = now_s();
            if (tty_err) {
                draw_live_line();
            } else if (tot > 2 * batch_ && done < tot && now - prog.last_log_s >= 10.0) {
                const double el = std::max(1e-6, now - prog.t_phase.load(std::memory_order_relaxed));
                const double tps = done / el;
                const double eta = (tot - done) / std::max(1e-6, tps);
                std::fprintf(stderr, "[duet-server] prefill: %d/%d tokens (%.1f%%, %.1f t/s, elapsed %.0fs, ETA %.0fs)\n",
                             done, tot, 100.0 * done / tot, tps, el, eta);
                std::fflush(stderr);
                prog.last_log_s = now;
            }
            if (sslot >= 0 && snap == e && !engp->save_checkpoint(sslot, snap, err)) return false;
            if (!cache_dir_.empty() && auto_save_max > 0 && reached >= park_min_ && (now_s() - last_save_s_) >= auto_save_max) {
                auto_save_partial(prompt, reached, sslot);
            }
            a = e;
        }
        if (g_stopping) { err = "server shutting down"; return false; }
        if (req_fd >= 0 && !client_alive(req_fd)) { err = "client disconnected"; return false; }
        const bool here = sslot >= 0 && snap > a && snap < b;
        if (!prefill_call(prompt, a, b - a, logits, here ? snap : -1, here ? sslot : -1, err)) return false;
        reached = b;
        prog.prefill_done.store(std::max(0, reached - prog.prefill_base), std::memory_order_relaxed);
        prog.live_ctx.store(reached, std::memory_order_relaxed);
        return true;
    }
    // one engine prefill of prompt[a, a + n): picture keys become rows of the mapped row table (encoded on demand)
    bool prefill_call(const std::vector<int32_t>& prompt, int a, int n, float* logits, int snap, int sslot, std::string& err) {
        if (!pics || pics->pics.empty()) return engp->prefill_snap(prompt.data() + a, n, a, logits, snap, sslot, err);
        std::vector<int32_t> et(prompt.begin() + a, prompt.begin() + a + n);
        const int W = engp->embed_width();
        int used = 0;
        for (const Pic& p : pics->pics) {
            const int s0 = std::max(a, p.start), s1 = std::min(a + n, p.start + p.ntok());
            if (s0 >= s1) continue;
            const float* rows = pic_rows(p, err);
            if (!rows) return false;
            if (!row_room(used + (s1 - s0), W, err)) return false;
            std::memcpy(row_tab_ + (size_t) used * W, rows + (size_t) (s0 - p.start) * W, (size_t) (s1 - s0) * W * 4);
            for (int i = s0; i < s1; ++i) et[i - a] = -(used + (i - s0) + 1);
            used += s1 - s0;
        }
        for (int32_t t : et) if (t < 0 && -t > used) { err = "picture tokens out of place in the prompt"; return false; }
        if (!pics->rpos.empty()) return engp->prefill_rope(et.data(), n, a, logits, snap, sslot, pics->rpos.data() + (size_t) 3 * a, err);
        return engp->prefill_snap(et.data(), n, a, logits, snap, sslot, err);
    }
    // the mapped row table the engine reads picture rows from (grown as needed; the engine is idle between calls)
    float* row_tab_ = nullptr;
    size_t row_cap_ = 0;
    bool row_room(int rows, int W, std::string& err) {
        if ((size_t) rows <= row_cap_) return true;
        const size_t cap = std::max<size_t>((size_t) rows, 2 * (size_t) batch_ + 64);
        float* p = nullptr;
        if (cudaHostAlloc((void**) &p, cap * W * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "no pinned memory for picture rows";
            return false;
        }
        if (row_tab_) {
            std::memcpy(p, row_tab_, row_cap_ * W * 4);
            cudaFreeHost(row_tab_);
        }
        row_tab_ = p; row_cap_ = cap;
        engp->set_image_rows(row_tab_);
        return true;
    }
    // encoded pictures (LRU, ~1 GiB): the rows of a picture, encoding it first if needed
    struct Enc { uint64_t hash; std::vector<float> rows; uint64_t used; };
    std::vector<Enc> enc_;
    size_t enc_bytes_ = 0;
    int enc_n_ = 0; double enc_ms_ = 0;
    const float* pic_rows(const Pic& p, std::string& err) {
        for (Enc& e : enc_) if (e.hash == p.hash) { e.used = ++tick_; return e.rows.data(); }
        std::shared_ptr<VisionInput> in = p.in;
        if (!in) {
            in = std::make_shared<VisionInput>();
            if (!vision->prepare(p.bytes.data(), p.bytes.size(), *in, err)) return nullptr;
            if (in->nx != p.nx || in->ny != p.ny) { err = "picture prepared at a different size"; return nullptr; }
        }
        Enc e;
        e.hash = p.hash;
        e.rows.resize((size_t) p.ntok() * vision->out_dim());
        // the GPU with more free memory
        int dev = 0;
        size_t best = 0;
        for (int g = 0; g < 2; ++g) {
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(g) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > best) { best = fr; dev = g; }
        }
        const double t0 = now_s();
        const bool ok = vision->encode(*in, dev, e.rows.data(), err);
        cudaSetDevice(0);
        if (!ok) return nullptr;
        enc_ms_ += (now_s() - t0) * 1e3; ++enc_n_;
        const size_t b = e.rows.size() * 4;
        while (!enc_.empty() && enc_bytes_ + b > ((size_t) 1 << 30)) {
            auto lru = std::min_element(enc_.begin(), enc_.end(), [](const Enc& x, const Enc& y) { return x.used < y.used; });
            enc_bytes_ -= lru->rows.size() * 4;
            enc_.erase(lru);
        }
        e.used = ++tick_;
        enc_bytes_ += b;
        enc_.push_back(std::move(e));
        return enc_.back().rows.data();
    }
    // a prefill stopped by shutdown: keep what it computed (the next request with this prompt continues from there)
    void park_partial(const std::vector<int32_t>& prompt, int reached) {
        if (!g_stopping || reached < park_min_) return;
        std::vector<int32_t> pt(prompt.begin(), prompt.begin() + reached);
        for (const Parked& q : pk_) if (q.sk == cur_sk_ && q.toks == pt && alive(q)) return;
        const int slot = alloc_slot();
        std::string e;
        if (!engp->save_checkpoint(slot, reached, e)) { std::fprintf(stderr, "[duet-server] partial prefill: %s\n", e.c_str()); return; }
        register_ckpt(slot, pt, {});
        if (park_slot(slot, pt, {}, false, cur_sk_))
            std::fprintf(stderr, "[duet-server] prefill stopped at %d of %zu tokens; kept for the next request\n", reached, prompt.size());
    }
    // decode `tok` at the next position; logits of the following position into `logits` (or null for greedy argmax)
    bool step(int32_t tok, std::vector<float>* logits, int32_t& argmax, std::string& err) {
        const int pos = (int) live_.size();
        if (pos >= max_ctx) { err = "context full"; return false; }
        const double t0 = now_s();
        if (!engp->decode(tok, pos, logits ? logits->data() : nullptr, err)) { live_.clear(); return false; }
        if (spec_on) { const double dt = now_s() - t0; dpol[0].on_plain(dt); dpol[1].on_plain(dt); tpol.on_plain(dt); }
        live_.push_back(tok);
        argmax = engp->last_argmax();
        return true;
    }
    bool use_topk_gpu(const SampleParams& sp, int& k, float& temp) const {
        if (!engp->can_topk_sample() || sp.temperature <= 0.0 || sp.penalized()) return false;
        if (sp.top_k > 0 && sp.top_k <= 256) { k = sp.top_k; temp = 0.f; return true; }
        if (sp.top_k <= 0 && (sp.top_p < 1.0 || sp.min_p > 0.0)) { k = 256; temp = (float) sp.temperature; return true; }
        return false;
    }
    bool topk_row_probs(int row_idx, const std::vector<std::pair<float, int32_t>>& cand, double sum_all,
                        const SampleParams& sp, std::vector<std::pair<int32_t, double>>& out, std::string& err) {
        if (filtered_probs_topk(cand, sum_all, sp, out)) return true;
        vrows.resize((size_t) vocab);
        if (!engp->read_logits_row(row_idx, vrows.data(), err)) return false;
        filtered_probs(vrows.data(), vocab, sp, out);
        return true;
    }
    bool step_sample(int32_t tok, const SampleParams& sp, std::mt19937_64& rng, uint64_t step_idx, int32_t& out_tok, std::string& err) {
        const int pos = (int) live_.size();
        if (pos >= max_ctx) { err = "context full"; return false; }
        int k = 0; float temp = 0.f;
        if (!use_topk_gpu(sp, k, temp)) { err = "step_sample requires topk_gpu"; return false; }
        const double t0 = now_s();
        double sum_all = 0.0;
        if (!engp->decode_topk(tok, pos, k, temp, tk_cand, sum_all, err)) { live_.clear(); return false; }
        if (spec_on) { const double dt = now_s() - t0; dpol[0].on_plain(dt); dpol[1].on_plain(dt); tpol.on_plain(dt); }
        live_.push_back(tok);
        std::vector<std::pair<int32_t, double>> dist;
        if (!topk_row_probs(0, tk_cand, sum_all, sp, dist, err)) { live_.clear(); return false; }
        out_tok = gumbel_spec_on ? sample_gumbel(dist, gumbel_key, step_idx) : sample_from(dist, rng);
        return true;
    }
    size_t live_size() const { return live_.size(); }

    // speculative round: draft nd tokens after `anchor` (unprocessed, next position), verify, accept (greedy or lossless
    // sampling), commit. emitted = accepted drafts + the following token (the new unprocessed anchor, last).
    // DSpark rounds (separate statistics for greedy and sampled requests: sampling accepts far fewer drafts) and
    // prompt-lookup rounds (short / long matched suffix)
    SpecPolicy dpol[2], lpol[2] = {lookup_policy(), lookup_long_policy()};
    TreeSpecPolicy tpol;
    const bool tree_spec_on = !std::getenv("DUET_TREE_SPEC") || std::atoi(std::getenv("DUET_TREE_SPEC")) != 0;
    const bool gumbel_spec_on = !std::getenv("DUET_GUMBEL") || std::atoi(std::getenv("DUET_GUMBEL")) != 0;
    const bool wide_lookup_on = !std::getenv("DUET_WIDE_LOOKUP") || std::atoi(std::getenv("DUET_WIDE_LOOKUP")) != 0;
    uint64_t gumbel_key = 0;
    int smode = 0;                                                    // 0 greedy, 1 sampled (set per request)
    SpecPolicy& pol() { return dpol[smode]; }
    int lbucket = 0;                                                  // bucket of the planned lookup round
    const bool trace = std::getenv("DUET_SPEC_TRACE") != nullptr;
    bool spec_on = false;
    std::vector<float> vrows;
    std::vector<std::pair<float, int32_t>> tk_cand;
    std::vector<std::vector<std::pair<float, int32_t>>> tk_cands;
    std::vector<double> tk_sums;
    // draft plan for the next round: nd > 0 drafts (lookup: drafts filled from the context), 0 = plain decode
    int plan(int32_t anchor, int room, int32_t* lk, bool& lookup) {
        lookup = false;
        if (!spec_on || room < 1) return 0;
        live_.push_back(anchor);
        int ml = 0;
        const int vmax = engp->max_verify() - 1;
        const int lvmax = wide_lookup_on ? vmax : std::min(15, vmax);
        const int k = lookup_draft(live_, 4, std::min(std::min(SpecPolicy::ND_MAX, room), lvmax), lk, 32768, &ml);
        live_.pop_back();
        lbucket = lookup_bucket(ml);
        SpecPolicy& lp = lpol[lbucket];
        lp.t_plain = pol().t_plain;
        int bl = 0; double br = 0;
        const int kmax = std::min(k, lp.max_nd);
        for (int nd = 1; nd <= kmax; ++nd) { const double r = lp.rate(nd); if (r > br) { br = r; bl = nd; } }
        const int lim = std::min(std::min(engp->max_draft(), vmax), room);
        int nd = 0;
        double dr = pol().plain_rate();
        if (smode == 1 && tree_spec_on && engp->can_tree_spec()) {
            nd = tpol.choose(lim, &dr);
        } else {
            nd = pol().choose(lim);
            dr = nd > 0 ? pol().rate(nd) : pol().plain_rate();
        }
        if (bl > 0 && br > dr && br > pol().plain_rate() * 1.03) { lookup = true; return bl; }
        return nd;
    }
    bool spec_step(int32_t anchor, int nd, const int32_t* lk, const SampleParams& sp, std::mt19937_64& rng, uint64_t base_step,
                   std::vector<int32_t>& emitted, std::string& err) {
        const int pos = (int) live_.size();
        int32_t drafts[SpecPolicy::ND_MAX + 1], am[SpecPolicy::ND_MAX + 1];
        const bool greedy = sp.temperature <= 0.0 && !sp.penalized();   // penalised argmax: from the rows
        int tk_k = 0; float tk_temp = 0.f;
        const bool gpu_tk = !greedy && lk != nullptr && use_topk_gpu(sp, tk_k, tk_temp);
        if (!greedy && !gpu_tk) vrows.resize((size_t) (nd + 1) * vocab);
        const double t0 = now_s();
        last_nd = nd;
        if (sp.temperature > 0.0 && !lk && tree_spec_on && engp->can_tree_spec()) return spec_step_tree(anchor, nd, sp, rng, base_step, emitted, err);
        if (sp.temperature > 0.0 && !lk && draft_topk_k > 0 && engp->can_draft_topk()) return spec_step_sampled(anchor, nd, sp, rng, emitted, err);
        int32_t next = 0;
        int k = 0;
        if (lk && gpu_tk) {
            int32_t toks[SpecPolicy::ND_MAX + 1]; toks[0] = anchor;
            for (int i = 0; i < nd; ++i) toks[1 + i] = drafts[i] = lk[i];
            if (!engp->verify_topk(toks, nd + 1, pos, tk_k, tk_temp, tk_cands, tk_sums, err)) { live_.clear(); return false; }
            std::vector<std::pair<int32_t, double>> d;
            std::uniform_real_distribution<double> U(0.0, 1.0);
            k = nd;
            for (int j = 0; j <= nd; ++j) {
                if (!topk_row_probs(j, tk_cands[j], tk_sums[j], sp, d, err)) { live_.clear(); return false; }
                if (gumbel_spec_on) {
                    const int32_t t_star = sample_gumbel(d, gumbel_key, base_step + (uint64_t) j);
                    if (j < nd && drafts[j] == t_star) continue;
                    next = t_star;
                    k = j;
                    break;
                }
                if (j == nd) { next = sample_from(d, rng); k = j; break; }
                double p = 0.0;
                for (const auto& x : d) if (x.first == drafts[j]) { p = x.second; break; }
                if (p > 0.0 && U(rng) < p) continue;
                next = sample_from(d, rng, drafts[j]);
                k = j;
                break;
            }
        } else {
            if (lk) {
                int32_t toks[SpecPolicy::ND_MAX + 1]; toks[0] = anchor;
                for (int i = 0; i < nd; ++i) toks[1 + i] = drafts[i] = lk[i];
                if (!engp->verify(toks, nd + 1, pos, greedy ? nullptr : vrows.data(), am, err)) { live_.clear(); return false; }
            } else if (!engp->spec_round(anchor, pos, nd, drafts, am, greedy ? nullptr : vrows.data(), err)) { live_.clear(); return false; }
            if (gumbel_spec_on && sp.temperature > 0.0) {
                struct PenUndo { const SampleParams& sp; const int32_t* d; int n = 0; ~PenUndo() { if (sp.penalized()) for (int i = 0; i < n; ++i) sp.pen->sub(d[i]); } } undo{sp, drafts};
                std::vector<std::pair<int32_t, double>> d;
                k = nd;
                for (int j = 0; j <= nd; ++j) {
                    filtered_probs(vrows.data() + (size_t) j * vocab, vocab, sp, d);
                    const int32_t t_star = sample_gumbel(d, gumbel_key, base_step + (uint64_t) j);
                    if (j < nd && drafts[j] == t_star) {
                        if (sp.penalized()) { sp.pen->add(drafts[j]); undo.n = j + 1; }
                        continue;
                    }
                    next = t_star;
                    k = j;
                    break;
                }
            } else {
                k = accept_round(nd, drafts, am, greedy ? nullptr : vrows.data(), vocab, sp, rng, next);
            }
        }
        if (!engp->commit(k + 1, err)) { live_.clear(); return false; }
        (lk ? lpol[lbucket] : pol()).on_round(nd, k, now_s() - t0);
        if (trace) std::fprintf(stderr, "[trace] %s nd=%d acc=%d %.1f ms | dspark acc %.2f lookup acc %.2f/%.2f tp %.1f ms\n", lk ? (lbucket ? "lookupL" : "lookupS") : "dspark", nd, k,
                                (now_s() - t0) * 1e3, pol().acc(), lpol[0].acc(), lpol[1].acc(), pol().t_plain * 1e3);
        live_.push_back(anchor);
        emitted.clear();
        for (int i = 0; i < k; ++i) { live_.push_back(drafts[i]); emitted.push_back(drafts[i]); }
        emitted.push_back(next);
        stats_rounds++; stats_tokens += k + 1;
        return true;
    }
    uint64_t stats_rounds = 0, stats_tokens = 0;
    int last_nd = 0;   // drafts actually verified in the last spec_step (sampled drafting may stop early)
    // sampled drafting (llama.cpp-style): drafts drawn from the drafter's filtered distribution q (the request's sampling
    // settings, top-k <= DUET_DRAFT_TOPK = 20); drafting stops when q's top probability falls below DUET_DRAFT_PMIN = 0.2.
    // Acceptance min(1, p / q), residual max(0, p - q): the output keeps the target distribution exactly.
    const int draft_topk_k = std::getenv("DUET_DRAFT_TOPK") ? std::atoi(std::getenv("DUET_DRAFT_TOPK")) : 20;
    const double draft_pmin = std::getenv("DUET_DRAFT_PMIN") ? std::atof(std::getenv("DUET_DRAFT_PMIN")) : 0.2;
    std::vector<std::pair<float, int32_t>> dcand;
    std::vector<std::vector<std::pair<int32_t, double>>> dq;
    int32_t lat_cand_[15][16] = {};
    float lat_scores_[15][16][16] = {};
    DraftTree dtree_;
    bool spec_step_tree(int32_t anchor, int budget_nd, const SampleParams& sp, std::mt19937_64& rng, uint64_t base_step,
                        std::vector<int32_t>& emitted, std::string& err) {
        const int pos = (int) live_.size();
        const double t0 = now_s();
        if (!engp->draft_lattice(anchor, pos, lat_cand_, lat_scores_, err)) { live_.clear(); return false; }
        if (gumbel_spec_on) {
            build_dflash_tree_gumbel(anchor, lat_cand_, lat_scores_, sp, budget_nd + 1, budget_nd, tpol.step_acc, gumbel_key, base_step, dtree_);
        } else {
            build_dflash_tree(anchor, lat_cand_, lat_scores_, sp, budget_nd + 1, budget_nd, tpol.step_acc, rng, dtree_);
        }
        const int m = dtree_.n;
        last_nd = m - 1;
        int tk_k = 0; float tk_temp = 0.f;
        const bool gpu_tk = use_topk_gpu(sp, tk_k, tk_temp);
        int32_t next = 0;
        int accept_slots[DraftTree::MAX_NODES];
        int n_acc = 1;
        accept_slots[0] = 0;
        int first_trials = 0, first_accepts = 0;

        if (m <= 1) {
            if (gpu_tk) {
                double sum_all = 0.0;
                if (!engp->decode_topk(anchor, pos, tk_k, tk_temp, tk_cand, sum_all, err)) { live_.clear(); return false; }
                std::vector<std::pair<int32_t, double>> d;
                if (!topk_row_probs(0, tk_cand, sum_all, sp, d, err)) { live_.clear(); return false; }
                next = gumbel_spec_on ? sample_gumbel(d, gumbel_key, base_step) : sample_from(d, rng);
            } else {
                vrows.resize((size_t) vocab);
                if (!engp->decode(anchor, pos, vrows.data(), err)) { live_.clear(); return false; }
                next = gumbel_spec_on ? sample_gumbel_logits(vrows.data(), vocab, sp, gumbel_key, base_step) : sample(vrows.data(), vocab, sp, rng);
            }
        } else {
            if (gpu_tk) {
                if (!engp->verify_tree_topk(dtree_.toks, dtree_.depth, dtree_.mask, m, pos, tk_k, tk_temp, tk_cands, tk_sums, err)) {
                    live_.clear(); return false;
                }
            } else {
                vrows.resize((size_t) m * vocab);
                int32_t am[DraftTree::MAX_NODES];
                if (!engp->verify_tree(dtree_.toks, dtree_.depth, dtree_.mask, m, pos, vrows.data(), am, err)) {
                    live_.clear(); return false;
                }
            }
            struct PenUndo {
                const SampleParams& sp;
                std::vector<int32_t> added;
                ~PenUndo() { if (sp.penalized()) for (int32_t t : added) sp.pen->sub(t); }
            } undo{sp};
            std::vector<std::pair<int32_t, double>> dist;
            int cur = 0;
            for (;;) {
                if (gpu_tk) {
                    if (!topk_row_probs(cur, tk_cands[cur], tk_sums[cur], sp, dist, err)) { live_.clear(); return false; }
                } else {
                    filtered_probs(vrows.data() + (size_t) cur * vocab, vocab, sp, dist);
                }
                const int nxt_node = gumbel_spec_on
                    ? accept_tree_node_gumbel(dtree_, cur, dist, gumbel_key, base_step, next, first_trials, first_accepts)
                    : accept_tree_node(dtree_, cur, dist, rng, next, first_trials, first_accepts);
                if (nxt_node < 0) break;
                accept_slots[n_acc++] = nxt_node;
                if (sp.penalized()) { sp.pen->add(dtree_.toks[nxt_node]); undo.added.push_back(dtree_.toks[nxt_node]); }
                cur = nxt_node;
            }
            if (!engp->commit_tree(accept_slots, n_acc, err)) { live_.clear(); return false; }
            tpol.on_round(budget_nd, accept_slots, n_acc, first_trials, first_accepts, now_s() - t0);
        }
        if (trace) std::fprintf(stderr, "[trace] tree m=%d/%d acc=%d %.1f ms | step_acc %.2f tp %.1f ms\n",
                                m, budget_nd + 1, n_acc - 1, (now_s() - t0) * 1e3, tpol.step_acc, tpol.t_plain * 1e3);
        live_.push_back(anchor);
        emitted.clear();
        for (int j = 1; j < n_acc; ++j) {
            live_.push_back(dtree_.toks[accept_slots[j]]);
            emitted.push_back(dtree_.toks[accept_slots[j]]);
        }
        emitted.push_back(next);
        stats_rounds++; stats_tokens += n_acc;
        return true;
    }
    bool spec_step_sampled(int32_t anchor, int nd_max, const SampleParams& sp, std::mt19937_64& rng, std::vector<int32_t>& emitted,
                           std::string& err) {
        const int pos = (int) live_.size();
        const double t0 = now_s();
        int32_t toks[16], am[16];
        toks[0] = anchor;
        dq.resize(nd_max);
        int nd = 0;
        for (int32_t t = anchor; nd < nd_max; ++nd) {
            if (!engp->draft_topk(t, pos, nd, draft_topk_k, dcand, err)) { live_.clear(); return false; }
            draft_probs(dcand, sp, draft_topk_k, dq[nd]);
            if (dq[nd].empty() || dq[nd][0].second < draft_pmin) break;
            t = toks[1 + nd] = sample_from(dq[nd], rng);
        }
        last_nd = nd;
        int tk_k = 0; float tk_temp = 0.f;
        const bool gpu_tk = use_topk_gpu(sp, tk_k, tk_temp);
        if (!gpu_tk) vrows.resize((size_t) (nd + 1) * vocab);
        int32_t next = 0;
        int k = 0;
        if (nd == 0) {   // nothing confident to draft: plain decode
            if (gpu_tk) {
                double sum_all = 0.0;
                if (!engp->decode_topk(anchor, pos, tk_k, tk_temp, tk_cand, sum_all, err)) { live_.clear(); return false; }
                std::vector<std::pair<int32_t, double>> d;
                if (!topk_row_probs(0, tk_cand, sum_all, sp, d, err)) { live_.clear(); return false; }
                next = sample_from(d, rng);
            } else {
                if (!engp->decode(anchor, pos, vrows.data(), err)) { live_.clear(); return false; }
                next = sample(vrows.data(), vocab, sp, rng);
            }
        } else {
            if (gpu_tk) {
                if (!engp->verify_topk(toks, nd + 1, pos, tk_k, tk_temp, tk_cands, tk_sums, err)) { live_.clear(); return false; }
                std::vector<std::pair<int32_t, double>> d, r;
                std::uniform_real_distribution<double> U(0.0, 1.0);
                k = nd;
                for (int j = 0; j <= nd; ++j) {
                    if (!topk_row_probs(j, tk_cands[j], tk_sums[j], sp, d, err)) { live_.clear(); return false; }
                    if (j == nd) { next = sample_from(d, rng); k = j; break; }
                    const double px = prob_of(d, toks[1 + j]), qx = prob_of(dq[j], toks[1 + j]);
                    if (qx > 0.0 && U(rng) * qx < px) continue;
                    r.clear();
                    double tot = 0.0;
                    for (const auto& x : d) { const double v = x.second - prob_of(dq[j], x.first); if (v > 0.0) { r.emplace_back(x.first, v); tot += v; } }
                    next = tot > 0.0 ? sample_from(r, rng) : sample_from(d, rng);
                    k = j;
                    break;
                }
            } else {
                if (!engp->verify(toks, nd + 1, pos, vrows.data(), am, err)) { live_.clear(); return false; }
                k = accept_round_q(nd, toks + 1, dq, vrows.data(), vocab, sp, rng, next);
            }
            if (!engp->commit(k + 1, err)) { live_.clear(); return false; }
            pol().on_round(nd, k, now_s() - t0);
        }
        if (trace) std::fprintf(stderr, "[trace] sampled nd=%d/%d acc=%d %.1f ms\n", nd, nd_max, k, (now_s() - t0) * 1e3);
        live_.push_back(anchor);
        emitted.clear();
        for (int i = 0; i < k; ++i) { live_.push_back(toks[1 + i]); emitted.push_back(toks[1 + i]); }
        emitted.push_back(next);
        stats_rounds++; stats_tokens += k + 1;
        return true;
    }

private:
    std::vector<int32_t> live_;
    std::vector<Ckpt> ck_;
    std::vector<Parked> pk_;
    static size_t lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t i = 0; while (i < a.size() && i < b.size() && a[i] == b[i]) ++i; return i;
    }
    // park the longest checkpoint of the live sequence unless the new prompt still starts with it (then it is restored
    // the usual way) or it is short enough to prefill again quickly
    void park_live(const std::vector<int32_t>& prompt, PrepStats& st) {
        Ckpt* c = nullptr;
        for (Ckpt& k : ck_)
            if (!k.toks.empty() && k.sk == live_sk_ && k.toks.size() <= live_.size() && lcp(k.toks, live_) == k.toks.size() && (!c || k.toks.size() > c->toks.size())) c = &k;
        if (!c || (int) c->toks.size() < park_min_ || (c->sk == cur_sk_ && lcp(c->toks, prompt) + 64 >= c->toks.size())) return;
        prune();
        for (const Parked& q : pk_) if (q.toks == c->toks && q.sk == c->sk) return;   // already parked
        if (!park_slot(c->slot, c->toks, c->logits, false, c->sk)) return;
        const size_t ni = pk_.size() - 1;   // the new record
        const std::vector<int32_t> top = c->toks;
        const uint64_t tsk = c->sk;
        const bool points = engp->state_bytes() > 0 && pts_budget_ > 0;
        std::vector<Point> pts;
        // the other checkpoints of the live sequence become restore points of the record (message boundaries where the
        // client may rewrite the conversation or branch off it)
        if (points)
            for (const Ckpt& k : ck_) {
                if (&k == c || k.toks.empty() || k.sk != tsk || (int) k.toks.size() < park_min_ || k.toks.size() >= top.size() ||
                    lcp(k.toks, top) != k.toks.size()) continue;
                Point p; p.pos = (int) k.toks.size(); p.used = k.used; p.st = std::make_shared<std::vector<uint8_t>>();
                std::string e;
                if (engp->checkpoint_state(k.slot, *p.st, e)) pts.push_back(std::move(p));
            }
        // earlier states of the same conversation are covered by this one (unless the new prompt can still use them):
        // their records go, their states stay as restore points
        for (size_t i = 0; i < pk_.size(); ++i) {
            Parked& q = pk_[i];
            if (i == ni) continue;
            const bool usable = q.sk == cur_sk_ && lcp(q.toks, prompt) == q.toks.size();
            const bool covered = !q.prefix && q.sk == tsk && q.toks.size() < top.size() && lcp(q.toks, top) == q.toks.size() && !usable;
            if (!covered) continue;
            if (points && alive(q)) {
                Point p; p.pos = (int) q.toks.size(); p.used = q.used; p.st = std::make_shared<std::vector<uint8_t>>();
                std::string e;
                const bool pool = q.id && engp->parked_alive(q.id);
                if (engp->parked_state(pool ? q.id : 0, q.file, q.pos, *p.st, e)) pts.push_back(std::move(p));
                else std::fprintf(stderr, "[duet-server] restore point: %s\n", e.c_str());
                for (Point& x : q.pts) pts.push_back(std::move(x));
            }
            drop(q);
        }
        // one point per position, none where a record of the whole prefix exists (the shared system block)
        std::sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) { return a.pos < b.pos || (a.pos == b.pos && a.used > b.used); });
        for (const Point& p : pts) {
            if (!pk_[ni].pts.empty() && pk_[ni].pts.back().pos == p.pos) continue;
            bool rec = false;
            for (const Parked& q : pk_) if (alive(q) && q.sk == tsk && (int) q.toks.size() == p.pos && lcp(q.toks, top) == q.toks.size()) rec = true;
            if (!rec) pk_[ni].pts.push_back(p);
        }
        prune();
        points_budget();
        st.parked = true;
    }
    // restore points live in host memory: least recently used ones go beyond --points-mb
public:
    size_t pts_budget_ = (size_t) 1 << 30;
private:
    void points_budget() {
        for (;;) {
            size_t tot = 0; Point* lru = nullptr; Parked* owner = nullptr;
            for (Parked& q : pk_) for (Point& p : q.pts) { tot += p.st ? p.st->size() : 0; if (!lru || p.used < lru->used) { lru = &p; owner = &q; } }
            if (tot <= pts_budget_ || !lru) return;
            owner->pts.erase(owner->pts.begin() + (lru - owner->pts.data()));
        }
    }
    // ------------------------------------------------ parked-state store: pinned pool (engine) + record files (SSD tier)
    std::string cache_dir_;          // empty: no SSD tier (the pool evicts least recently used records)
    size_t disk_budget_ = (size_t) 100 << 30;
    uint64_t file_seq_ = 0;
    bool alive(const Parked& q) const { return (q.id && engp->parked_alive(q.id)) || !q.file.empty(); }
    void prune() {
        for (Parked& q : pk_) if (q.id && !engp->parked_alive(q.id)) q.id = 0;
        pk_.erase(std::remove_if(pk_.begin(), pk_.end(), [&](const Parked& q) { return !alive(q); }), pk_.end());
    }
    void drop(Parked& q) {
        if (q.id) engp->drop_parked(q.id);
        rm_rec(q.file);
        q.id = 0; q.file.clear();
    }
    std::string new_file() { return cache_dir_ + "/rec-" + std::to_string(++file_seq_) + ".bin"; }
    static void rm_rec(const std::string& f) { if (!f.empty()) { ::unlink((f + ".meta").c_str()); ::unlink(f.c_str()); } }
    // a record file is described by FILE.meta ("DUETREC2", identity, pos, bytes, flags, steering key, toks, logits; the
    // older "DUETREC1" has no steering key: unsteered), written (atomically)
    // once the data is complete, so the SSD tier survives a crash; the data file's mtime is the record's last use
    bool write_meta(const Parked& q, bool sync) {
        if (sync) { const int fd = ::open(q.file.c_str(), O_RDONLY); if (fd >= 0) { ::fdatasync(fd); ::close(fd); } }
        const std::string m = q.file + ".meta", tmp = m + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        bool ok = true;
        auto W = [&](const void* p, size_t n) { if (ok && n && std::fwrite(p, 1, n, f) != n) ok = false; };
        auto W32 = [&](uint32_t v) { W(&v, 4); };
        W("DUETREC2", 8);
        W32((uint32_t) cache_id.size()); W(cache_id.data(), cache_id.size());
        W32((uint32_t) q.pos); const uint64_t b = q.bytes; W(&b, 8); W32(q.prefix ? 1u : 0u);
        W(&q.sk, 8);
        W32((uint32_t) q.toks.size()); W(q.toks.data(), q.toks.size() * 4);
        W32((uint32_t) q.logits.size()); W(q.logits.data(), q.logits.size() * 4);
        if (std::fclose(f) != 0) ok = false;
        if (ok && sync) { const int fd = ::open(tmp.c_str(), O_RDONLY); if (fd >= 0) { ::fdatasync(fd); ::close(fd); } }
        if (!ok || std::rename(tmp.c_str(), m.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
        if (sync) {
            const int dfd = ::open(cache_dir_.c_str(), O_RDONLY | O_DIRECTORY);
            if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
        }
        return true;
    }
    bool sync_meta_ = false;   // fdatasync records before their .meta (shutdown saves; spills during requests skip it)
    // write a pool record to its file (kept in the pool too)
    bool persist(Parked& q) {
        if (!q.file.empty() || !q.id) return true;
        const void* d = nullptr; size_t n = 0; int pos = 0;
        if (!engp->parked_data(q.id, d, n, pos)) return false;
        const std::string f = new_file();
        FILE* fp = std::fopen(f.c_str(), "wb");
        bool ok = fp && std::fwrite(d, 1, n, fp) == n;
        if (fp && std::fclose(fp) != 0) ok = false;
        q.file = f; q.pos = pos; q.bytes = n;
        if (!ok || !write_meta(q, sync_meta_)) {
            rm_rec(f); q.file.clear();
            std::fprintf(stderr, "[duet-server] cannot write %s (disk full?)\n", f.c_str());
            return false;
        }
        return true;
    }
    void disk_budget() {   // drop least recently used files beyond the budget (records still in the pool keep their pool copy)
        for (;;) {
            size_t tot = 0; Parked* lru = nullptr;
            for (Parked& q : pk_) if (!q.file.empty()) { tot += q.bytes; if (!lru || q.used < lru->used) lru = &q; }
            if (tot <= disk_budget_ || !lru) break;
            rm_rec(lru->file); lru->file.clear();
        }
        prune();
    }
    // park checkpoint `slot` as a new record: into the pool, spilling least recently used pool records to disk to make
    // room; straight to a file when it cannot fit the pool
    bool park_slot(int slot, const std::vector<int32_t>& toks, const std::vector<float>& logits, bool prefix, uint64_t sk) {
        std::string err;
        Parked r; r.toks = toks; r.logits = logits; r.prefix = prefix; r.used = ++tick_; r.sk = sk;
        r.id = engp->park_checkpoint(slot, err);
        while (!r.id && !cache_dir_.empty()) {
            Parked* lru = nullptr;
            for (Parked& q : pk_) if (q.id && engp->parked_alive(q.id) && (!lru || q.used < lru->used)) lru = &q;
            if (!lru) break;
            if (!persist(*lru)) break;
            engp->drop_parked(lru->id); lru->id = 0;
            r.id = engp->park_checkpoint(slot, err);
        }
        if (!r.id && !cache_dir_.empty()) {
            r.file = new_file();
            if (!engp->park_checkpoint_file(slot, r.file, r.pos, r.bytes, err) || !write_meta(r, sync_meta_)) {
                if (err.empty()) err = "cannot write " + r.file + ".meta";
                rm_rec(r.file);
                std::fprintf(stderr, "[duet-server] park to disk: %s\n", err.c_str());
                return false;
            }
        }
        if (r.id) {
            const void* d = nullptr;
            engp->parked_data(r.id, d, r.bytes, r.pos);
        }
        if (!r.id && r.file.empty()) { if (!err.empty()) std::fprintf(stderr, "[duet-server] park: %s\n", err.c_str()); return false; }
        pk_.push_back(std::move(r));
        if (!cache_dir_.empty()) disk_budget();
        return true;
    }
    bool restore(Parked& q, int& pos, std::string& err) {
        q.used = ++tick_;
        if (q.id && engp->parked_alive(q.id)) return engp->restore_parked(q.id, pos, err);
        if (q.file.empty()) { err = "parked sequence no longer available"; return false; }
        ::utimensat(AT_FDCWD, q.file.c_str(), nullptr, 0);
        if (!engp->restore_file(q.file, q.pos, q.bytes, err)) return false;
        pos = q.pos;
        return true;
    }
    // Stream checkpoint `slot` directly from GPU to SSD (zero pinned-RAM pool eviction) with fdatasync + dir fsync,
    // then drop older superseded non-prefix disk records of the same conversation so growing chats don't bloat disk.
    bool park_slot_to_disk(int slot, const std::vector<int32_t>& toks, const std::vector<float>& logits,
                           bool prefix, uint64_t sk, size_t& written) {
        if (cache_dir_.empty()) return false;
        std::string err;
        Parked r; r.toks = toks; r.logits = logits; r.prefix = prefix; r.used = ++tick_; r.sk = sk;
        r.file = new_file();
        if (!engp->park_checkpoint_file(slot, r.file, r.pos, r.bytes, err) || !write_meta(r, /*sync=*/true)) {
            if (err.empty()) err = "cannot write " + r.file + ".meta";
            rm_rec(r.file);
            std::fprintf(stderr, "[duet-server] auto-save to disk: %s\n", err.c_str());
            return false;
        }
        written += r.bytes;
        const size_t new_len = r.toks.size();
        pk_.push_back(std::move(r));
        const size_t ni = pk_.size() - 1;
        // Now that the new snapshot is durably fsync'd, remove older strict-prefix snapshots of the same conversation
        // (preserving shared system-prompt prefix records and any restore points).
        if (!prefix) {
            for (size_t i = 0; i < pk_.size(); ++i) {
                if (i == ni) continue;
                Parked& q = pk_[i];
                if (q.prefix || q.sk != sk || q.toks.size() >= new_len) continue;
                if (lcp(q.toks, pk_[ni].toks) != q.toks.size()) continue;
                for (Point& pt : q.pts) pk_[ni].pts.push_back(std::move(pt));
                drop(q);
            }
            prune();
            points_budget();
        }
        disk_budget();
        return true;
    }
    // Mid-prefill periodic snapshot during very long cold prefills (e.g. 128k+ tokens): resumes from `reached` after power loss.
    void auto_save_partial(const std::vector<int32_t>& prompt, int reached, int exclude_slot) {
        if (cache_dir_.empty() || reached < park_min_) return;
        std::vector<int32_t> pt(prompt.begin(), prompt.begin() + reached);
        for (const Parked& q : pk_) {
            if (q.sk == cur_sk_ && !q.file.empty() && q.toks.size() >= pt.size() && lcp(pt, q.toks) == pt.size()) return;
        }
        const double t0 = now_s();
        const int slot = alloc_slot(exclude_slot);
        std::string e;
        if (!engp->save_checkpoint(slot, reached, e)) {
            std::fprintf(stderr, "[duet-server] mid-prefill checkpoint: %s\n", e.c_str());
            return;
        }
        register_ckpt(slot, pt, {});
        size_t written = 0;
        if (park_slot_to_disk(slot, pt, {}, false, cur_sk_, written)) {
            last_save_s_ = now_s(); last_save_atomic.store(last_save_s_);
            clear_live_line();
            std::fprintf(stderr, "[duet-server] auto-save (mid-prefill %d/%zu tokens): %.2f GiB written in %.1f s\n",
                         reached, prompt.size(), written / 1073741824.0, now_s() - t0);
        }
    }
    bool ckpt_matches_live(const Ckpt& c) const {
        return !c.toks.empty() && c.sk == live_sk_ && c.toks.size() <= live_.size() && lcp(c.toks, live_) == c.toks.size();
    }
    bool on_disk(const std::vector<int32_t>& toks, uint64_t sk) const {
        for (const Parked& q : pk_) if (!q.file.empty() && q.sk == sk && q.toks == toks) return true;
        return false;
    }
public:
    int park_min_ = 1024;
    // ------------------------------------------------ prompt-cache persistence (model switches, restarts, crashes)
    // --cache-dir DIR: parked records spill to DIR/rec-N.bin (+ .meta) when the pinned pool is full. auto_save_cache
    // periodically flushes unsaved state to disk (idle / periodic / mid-prefill) with fdatasync + dir fsync so a sudden
    // power loss loses at most a few minutes of work. save_cache (shutdown / POST /admin/save) saves everything cleanly.
    std::string cache_id;
    void set_cache_dir(const std::string& d, size_t budget) {
        cache_dir_ = d; disk_budget_ = budget;
        ::mkdir(d.c_str(), 0755);
        engp->set_park_evict(false);
        last_save_s_ = now_s();
        last_save_atomic.store(last_save_s_);
    }
    // Crash-safe incremental auto-save (caller holds S.mu). Silent no-op when nothing new needs writing.
    void auto_save_cache(const char* reason) {
        if (cache_dir_.empty()) return;
        const double t0 = now_s();
        sync_meta_ = true;
        size_t written = 0;
        uint32_t saved = 0;
        // 1. Flush any pinned-pool records not yet backed by a file on disk
        for (Parked& q : pk_) {
            if (q.id && engp->parked_alive(q.id) && q.file.empty()) {
                if (persist(q)) {
                    written += q.bytes; ++saved;
                    ::utimensat(AT_FDCWD, q.file.c_str(), nullptr, 0);
                }
            }
        }
        // 2. Stream the longest valid GPU checkpoint of the live sequence directly to SSD if not already on disk
        Ckpt* best = nullptr;
        for (Ckpt& c : ck_) {
            if ((int) c.toks.size() < park_min_ || !ckpt_matches_live(c)) continue;
            if (!best || c.toks.size() > best->toks.size()) best = &c;
        }
        if (best && !on_disk(best->toks, best->sk)) {
            if (park_slot_to_disk(best->slot, best->toks, best->logits, false, best->sk, written)) ++saved;
        }
        disk_budget();
        sync_meta_ = false;
        last_save_s_ = now_s();
        last_save_atomic.store(last_save_s_);
        if (saved > 0) {
            size_t total = 0; uint32_t n = 0;
            for (const Parked& q : pk_) if (!q.file.empty()) { ++n; total += q.bytes; }
            std::fprintf(stderr, "[duet-server] auto-save (%s): %u sequence%s written (%.2f GiB in %.1f s; %u sequences, %.2f GiB total on disk)\n",
                         reason, saved, saved > 1 ? "s" : "", written / 1073741824.0, now_s() - t0, n, total / 1073741824.0);
        }
    }
    void maybe_periodic_save() {
        if (cache_dir_.empty() || auto_save_max <= 0) return;
        if ((now_s() - last_save_s_) >= auto_save_max) auto_save_cache("periodic");
    }
    bool save_cache(std::string& err) {
        if (cache_dir_.empty()) { err = "no --cache-dir"; return false; }
        sync_meta_ = true;
        size_t written = 0;
        Ckpt* best = nullptr;
        for (Ckpt& c : ck_) {
            if ((int) c.toks.size() < park_min_ || !ckpt_matches_live(c)) continue;
            if (!best || c.toks.size() > best->toks.size()) best = &c;
        }
        if (best && !on_disk(best->toks, best->sk)) {
            bool in_pool = false;
            for (const Parked& q : pk_) if (q.toks == best->toks && q.sk == best->sk && alive(q)) in_pool = true;
            if (!in_pool) park_slot_to_disk(best->slot, best->toks, best->logits, false, best->sk, written);
        }
        prune();
        size_t total = 0;
        uint32_t n = 0, failed = 0;
        for (Parked& q : pk_) {
            const bool had = !q.file.empty();
            if (!persist(q)) { ++failed; continue; }
            if (!had) { written += q.bytes; ::utimensat(AT_FDCWD, q.file.c_str(), nullptr, 0); }
        }
        disk_budget();
        for (const Parked& q : pk_) if (!q.file.empty()) { ++n; total += q.bytes; }
        sync_meta_ = false;
        last_save_s_ = now_s();
        last_save_atomic.store(last_save_s_);
        std::fprintf(stderr, "[duet-server] prompt cache saved: %u sequences, %.1f GiB on disk (%.1f GiB written) in %s\n", n,
                     total / 1073741824.0, written / 1073741824.0, cache_dir_.c_str());
        if (failed) { err = std::to_string(failed) + " sequences could not be written"; return false; }
        return true;
    }
    bool load_cache() {
        struct Found { Parked q; timespec mt; };
        std::vector<Found> got;
        int other = 0, broken = 0;
        DIR* dp = ::opendir(cache_dir_.c_str());
        if (!dp) return false;
        std::vector<std::string> names;
        while (dirent* de = ::readdir(dp)) names.push_back(de->d_name);
        ::closedir(dp);
        auto ends = [](const std::string& a, const char* b) { const size_t n = std::strlen(b); return a.size() >= n && a.compare(a.size() - n, n, b) == 0; };
        for (const std::string& nm : names) {
            if (nm.compare(0, 4, "rec-") != 0 || !ends(nm, ".bin.meta")) continue;
            const std::string meta = cache_dir_ + "/" + nm, bin = meta.substr(0, meta.size() - 5);
            FILE* f = std::fopen(meta.c_str(), "rb");
            bool ok = f != nullptr;
            auto R = [&](void* p, size_t n) { if (ok && n && std::fread(p, 1, n, f) != n) ok = false; };
            auto R32 = [&]() { uint32_t v = 0; R(&v, 4); return v; };
            char magic[8] = {};
            R(magic, 8);
            const uint32_t il = R32();
            std::string id(il < 4096 ? il : 0, '\0');
            if (il >= 4096) ok = false;
            R(id.data(), id.size());
            const bool v2 = std::memcmp(magic, "DUETREC2", 8) == 0;
            ok = ok && (v2 || std::memcmp(magic, "DUETREC1", 8) == 0);
            const bool mine = ok && id == cache_id;
            Found F;
            Parked& q = F.q;
            if (mine) {
                q.file = bin;
                q.pos = (int) R32(); uint64_t b = 0; R(&b, 8); q.bytes = b; q.prefix = (R32() & 1u) != 0;
                if (v2) R(&q.sk, 8);
                const uint32_t nt = R32(); if (nt > (1u << 24)) ok = false;
                if (ok) { q.toks.resize(nt); R(q.toks.data(), nt * 4); }
                const uint32_t nl = R32(); if (nl > (1u << 24)) ok = false;
                if (ok) { q.logits.resize(nl); R(q.logits.data(), nl * 4); }
            }
            if (f) std::fclose(f);
            struct stat st{};
            if (mine && ok && q.bytes == engp->park_record_bytes(q.pos) && ::stat(bin.c_str(), &st) == 0 && (size_t) st.st_size == q.bytes) {
                F.mt = st.st_mtim;
                got.push_back(std::move(F));
            } else {
                (mine || !ok ? broken : other)++;
                rm_rec(bin);
            }
        }
        // oldest use first, so the least recently used records are the first dropped
        std::sort(got.begin(), got.end(), [](const Found& a, const Found& b) {
            return a.mt.tv_sec != b.mt.tv_sec ? a.mt.tv_sec < b.mt.tv_sec : a.mt.tv_nsec < b.mt.tv_nsec;
        });
        size_t total = 0;
        for (Found& F : got) { F.q.used = ++tick_; total += F.q.bytes; pk_.push_back(std::move(F.q)); }
        // data files without a .meta (an interrupted write), leftovers, the old index format
        for (const std::string& nm : names) {
            const std::string full = cache_dir_ + "/" + nm;
            if (nm.compare(0, 4, "rec-") == 0) {
                const uint64_t seq = std::strtoull(nm.c_str() + 4, nullptr, 10);
                if (seq > file_seq_) file_seq_ = seq;
                bool used = false;
                for (const Parked& q : pk_) if (q.file == full || q.file + ".meta" == full) used = true;
                if (!used) ::unlink(full.c_str());
            } else if (nm == "index" || nm == "index.tmp") ::unlink(full.c_str());
        }
        if (other) std::fprintf(stderr, "[duet-server] %d cached sequences in %s were for a different model or settings; cleared\n", other, cache_dir_.c_str());
        if (broken) std::fprintf(stderr, "[duet-server] %d damaged cached sequences in %s; cleared\n", broken, cache_dir_.c_str());
        std::fprintf(stderr, "[duet-server] prompt cache: %zu sequences (%.1f GiB) on disk in %s\n", got.size(), total / 1073741824.0, cache_dir_.c_str());
        disk_budget();
        return true;
    }
private:
    uint64_t tick_ = 0;
    uint64_t cur_sk_ = 0, live_sk_ = 0;   // steering key of the running request / of the live sequence
    int nslots_ = 4;
    // slot for a new checkpoint: a free one, else the least recently used (its record is cleared)
    int alloc_slot(int exclude = -1) {
        int slot = -1;
        if ((int) ck_.size() < nslots_) { slot = (int) ck_.size(); ck_.push_back(Ckpt{slot, {}, {}, 0}); }
        else {
            Ckpt* v = nullptr;
            for (Ckpt& c : ck_) {
                if (c.slot == exclude) continue;
                if (!v || c.used < v->used) v = &c;
            }
            if (!v) v = &ck_[0];
            slot = v->slot;
        }
        for (Ckpt& c : ck_) if (c.slot == slot) { c.toks.clear(); c.logits.clear(); c.used = ++tick_; }
        return slot;
    }
    void register_ckpt(int slot, std::vector<int32_t> toks, std::vector<float> logits) {
        for (Ckpt& c : ck_) if (c.slot == slot) { c.toks = std::move(toks); c.logits = std::move(logits); c.used = ++tick_; c.sk = cur_sk_; }
    }
    void save_ckpt(const std::vector<int32_t>& prompt, const std::vector<float>& logits) {
        for (Ckpt& c : ck_) if (c.toks == prompt && c.sk == cur_sk_) { c.used = ++tick_; return; }
        const int slot = alloc_slot();
        std::string err;
        if (!engp->save_checkpoint(slot, (int) prompt.size(), err)) { std::fprintf(stderr, "[duet-server] checkpoint: %s\n", err.c_str()); return; }
        register_ckpt(slot, prompt, logits);
    }
public:
    void set_slots(int n) { nslots_ = n; }
};

bool g_cache_on = false;
std::atomic<bool> g_ready{false};
Service* g_svc = nullptr;

std::string rand_id(const char* prefix) {
    static std::mt19937_64 r(std::random_device{}());
    static const char* cs = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s = prefix;
    for (int i = 0; i < 24; ++i) s += cs[r() % 62];
    return s;
}

SampleParams parse_sampling(const JV& req) {
    SampleParams sp = g_svc->defaults;
    if (req["temperature"].is_num()) sp.temperature = req["temperature"].as_num();
    if (req["top_p"].is_num()) sp.top_p = req["top_p"].as_num();
    if (req["min_p"].is_num()) sp.min_p = req["min_p"].as_num();
    if (req["top_k"].is_num()) sp.top_k = (int) req["top_k"].as_int();
    if (req["seed"].is_num()) { sp.seed = (uint64_t) req["seed"].as_int(); sp.has_seed = true; }
    if (req["presence_penalty"].is_num()) sp.presence = std::max(-2.0, std::min(2.0, req["presence_penalty"].as_num()));
    if (req["frequency_penalty"].is_num()) sp.frequency = std::max(-2.0, std::min(2.0, req["frequency_penalty"].as_num()));
    if (const JV* st = req.get("steer"); st && !st->is_null()) sp.steer = st->is_num() ? st->as_num() : std::nan("");   // non-number: rejected in prepare
    return sp;
}
std::vector<std::string> parse_stop(const JV& req) {
    std::vector<std::string> st;
    const JV& s = req["stop"];
    if (s.is_str() && !s.s.empty()) st.push_back(s.s);
    else if (s.is_arr()) for (const JV& x : s.a) if (x.is_str() && !x.s.empty()) st.push_back(x.s);
    return st;
}
JV usage_json(const PrepStats& ps, int completion, double gen_ms) {
    JV u = JV::obj();
    u.set("prompt_tokens", JV::num(ps.prompt));
    u.set("completion_tokens", JV::num(completion));
    u.set("total_tokens", JV::num(ps.prompt + completion));
    JV d = JV::obj(); d.set("cached_tokens", JV::num(ps.cached));
    u.set("prompt_tokens_details", d);
    (void) gen_ms;
    return u;
}
JV timings_json(const PrepStats& ps, int completion, double gen_ms, int drafted, int accepted) {
    JV t = JV::obj();
    t.set("cache_n", JV::num(ps.cached));
    t.set("prompt_n", JV::num(ps.prefilled));
    t.set("prompt_ms", JV::real(ps.ms));
    t.set("prompt_per_second", JV::real(ps.prefilled > 0 && ps.ms > 0 ? ps.prefilled / (ps.ms / 1e3) : 0.0));
    t.set("prefill_delegated", JV::boolean(ps.remote_delegated));
    if (ps.remote_delegated) {
        t.set("prefill_protocol", JV::str(ps.remote_v2 ? "kv15_v2" : "kv15_v1"));
        t.set("prefill_remote_n", JV::num(ps.remote_tokens));
        t.set("prefill_remote_ms", JV::real(ps.remote_ms));
        if (ps.remote_dflash_ms > 0.0) t.set("prefill_dflash_ms", JV::real(ps.remote_dflash_ms));
        t.set("prefill_tail_n", JV::num(ps.local_tail_tokens));
        t.set("prefill_tail_ms", JV::real(ps.tail_ms));
    } else if (!ps.remote_fallback.empty()) {
        t.set("prefill_fallback", JV::str(ps.remote_fallback));
    }
    t.set("predicted_n", JV::num(completion));
    t.set("predicted_ms", JV::real(gen_ms));
    t.set("predicted_per_second", JV::real(completion > 0 && gen_ms > 0 ? completion / (gen_ms / 1e3) : 0.0));
    t.set("draft_n", JV::num(drafted));
    t.set("draft_n_accepted", JV::num(accepted));
    return t;
}

// ---------------------------------------------------------------- reasoning guard
// Qwen4 can get stuck inside <think> on long agent conversations: it says it will answer ("Making the call.", "I'm
// providing the answer now.") and repeats that for tens of thousands of tokens without emitting </think> (65k tokens
// until the context was full; 2 of 3 samples of that prompt within 16k). The engine follows llama.cpp there (KLD vs
// llama.cpp 0.005 at 168k), so this is the model. The guard ends such reasoning the way Qwen's thinking-budget recipe
// does (an early-exit sentence and </think>), and the model writes its answer. A loop, checked every 64 tokens once the
// reasoning has 2048: in the last 6000 characters, >= 20 % of the text is in lines that already occurred twice in the
// reasoning, or in the last 2048 tokens >= 35 % of the 16-token spans occur for the third time or more. Third
// occurrences, so that rewriting a draft once does not count. Measured on 25 samples of those prompts: ordinary
// reasoning <= 0.08 / 0.18, a long but progressing deliberation 0.14 / 0.18, loops 0.27-1.0 / 0.12-0.80.
// --reasoning-budget N ends any reasoning the same way after N tokens.
struct ThinkGuard {
    static constexpr int MIN_TOK = 2048, EVERY = 64, NG = 16, NG_W = 2048;
    static constexpr size_t LINE_W = 6000;
    static constexpr double LINE_FRAC = 0.20, NG_FRAC = 0.35;
    const Tokenizer& tk;
    int32_t open = -1, close = -1;
    bool in_think = false, pending = false, fired = false, loop_on = true;
    int budget = -1;
    std::vector<int32_t> think;    // reasoning tokens so far
    std::string text;              // and their text
    std::vector<int32_t> inject;   // the closing tokens
    std::string why;               // "loop" / "budget" once fired
    int fired_at = 0;
    ThinkGuard(const Tokenizer& tk_, const std::vector<int32_t>& prompt, bool loop, int budget_) : tk(tk_), loop_on(loop), budget(budget_) {
        open = tk.special("<think>"); close = tk.special("</think>");
        if (open < 0 || close < 0 || (!loop_on && budget < 0)) return;
        // thinking: the prompt ends with <think> (Qwen4: "<think>reasoning</think>answer") or "<think>\n" (Qwen3.5 / 3.8:
        // "<think>\nreasoning\n</think>\n\nanswer"); not with "<think></think>" (reasoning off)
        bool glued = false;
        for (size_t k = prompt.size(); k > 0 && k + 3 > prompt.size(); --k) {
            if (prompt[k - 1] == close) break;
            if (prompt[k - 1] == open) { in_think = true; glued = k == prompt.size(); break; }
        }
        const char* exit = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.";
        inject = encode_with_specials(tk, std::string(exit) + (glued ? "</think>" : "\n</think>\n\n"));
    }
    static std::string_view trim(std::string_view l) {
        while (!l.empty() && (l.front() == ' ' || l.front() == '\t' || l.front() == '\r')) l.remove_prefix(1);
        while (!l.empty() && (l.back() == ' ' || l.back() == '\t' || l.back() == '\r')) l.remove_suffix(1);
        return l;
    }
    template <class F> static void lines(std::string_view t, F f) {
        size_t a = 0;
        while (a < t.size()) {
            size_t b = t.find('\n', a);
            if (b == std::string_view::npos) b = t.size();
            const std::string_view l = trim(t.substr(a, b - a));
            if (!l.empty()) f(l);
            a = b + 1;
        }
    }
    // share of the last LINE_W characters in lines seen at least twice before
    double line_frac() const {
        if (text.size() < LINE_W) return 0;
        const std::string_view all(text), head = all.substr(0, text.size() - LINE_W), win = all.substr(text.size() - LINE_W);
        std::unordered_map<std::string_view, int> cnt;
        lines(head, [&](std::string_view l) { ++cnt[l]; });
        size_t tot = 0, rep = 0;
        lines(win, [&](std::string_view l) { tot += l.size(); if (cnt[l]++ >= 2) rep += l.size(); });
        return tot ? (double) rep / tot : 0;
    }
    // share of the NG-token spans of the last NG_W tokens that occur for the third time or more in that window
    double ngram_frac() const {
        const size_t n0 = think.size() - NG_W;
        std::unordered_map<uint64_t, int> cnt;
        cnt.reserve(NG_W * 2);
        int rep = 0;
        for (size_t i = n0; i + NG <= think.size(); ++i) {
            uint64_t h = 1469598103934665603ull;
            for (int j = 0; j < NG; ++j) { h ^= (uint32_t) think[i + j]; h *= 1099511628211ull; }
            if (cnt[h]++ >= 2) ++rep;
        }
        return (double) rep / (NG_W - NG + 1);
    }
    // an emitted token
    void after(int32_t t) {
        if (!in_think) return;
        if (t == close) { in_think = false; pending = false; return; }
        think.push_back(t);
        if (fired || pending) return;
        if (loop_on) text += tk.decode(t);
        const int n = (int) think.size();
        if (budget >= 0 && n >= budget) { pending = true; why = "budget"; }
        else if (loop_on && n >= MIN_TOK && n % EVERY == 0 && (line_frac() >= LINE_FRAC || ngram_frac() >= NG_FRAC)) { pending = true; why = "loop"; }
    }
    // the closing tokens, once, when due
    bool take(std::vector<int32_t>& out) {
        if (!pending || fired || !in_think) return false;
        pending = false; fired = true; fired_at = (int) think.size();
        out = inject;
        return true;
    }
};

// generation loop shared by both endpoints. on_token(tok) returns false to stop (client gone / stop string).
struct GenResult { int n = 0; std::string finish = "stop"; double ms = 0; std::string err; int drafted = 0, accepted = 0; };
template <class F>
GenResult generate(Service& S, std::vector<float>& logits, int max_tokens, const SampleParams& sp_req, F on_token, ThinkGuard* guard = nullptr) {
    GenResult R;
    Penalties pen;
    SampleParams sp = sp_req;
    sp.pen = &pen;
    std::mt19937_64 rng(sp.has_seed ? sp.seed : std::random_device{}());
    S.gumbel_key = sp.has_seed ? gumbel_mix64(sp.seed) : rng();
    const bool greedy = sp.temperature <= 0.0 && !sp.penalized();   // penalties need the logits, also for argmax
    int32_t tok = (S.gumbel_spec_on && sp.temperature > 0.0)
                      ? sample_gumbel_logits(logits.data(), S.vocab, sp, S.gumbel_key, 0)
                      : sample(logits.data(), S.vocab, sp, rng);
    S.smode = greedy ? 0 : 1;
    S.pol().soften(0.25); S.tpol.soften(0.25); S.lpol[0].soften(0.25); S.lpol[1].soften(0.25);
    const double t0 = now_s();
    Service::PhaseGuard pg{S};
    S.prog.decode_done.store(0, std::memory_order_relaxed);
    S.prog.decode_max.store(max_tokens, std::memory_order_relaxed);
    S.prog.live_ctx.store((int) S.live_size(), std::memory_order_relaxed);
    S.prog.t_phase.store(t0, std::memory_order_relaxed);
    S.prog.last_log_s = t0;
    S.prog.phase.store(3, std::memory_order_relaxed);
    int last_prog_n = 0;
    auto report_decode = [&]() {
        S.prog.decode_done.store(R.n, std::memory_order_relaxed);
        S.prog.live_ctx.store((int) S.live_size(), std::memory_order_relaxed);
        if (!S.tty_err && R.n - last_prog_n >= 16) {
            last_prog_n = R.n;
            const double now = now_s();
            if (now - S.prog.last_log_s >= 15.0) {
                const double el = std::max(1e-6, now - t0);
                std::fprintf(stderr, "[duet-server] decode: %d tokens (%.1f t/s, elapsed %.0fs, ctx %zu)\n",
                             R.n, R.n / el, el, S.live_size());
                std::fflush(stderr);
                S.prog.last_log_s = now;
            }
        }
    };
    std::vector<int32_t> em, forced;
    size_t nforced = 0;
    for (;;) {
        ++R.n;
        report_decode();
        pen.add(tok);
        if (guard) guard->after(tok);
        if (!on_token(tok)) break;
        if ((R.n & 15) == 0 && S.req_fd >= 0 && !client_alive(S.req_fd)) { R.finish = "aborted"; break; }
        if (R.n >= max_tokens || g_stopping) { R.finish = "length"; break; }
        if ((int) S.live_size() + 1 >= S.max_ctx) { R.finish = "length"; break; }
        // the reasoning guard: tok (emitted, not decoded yet) is followed by the closing tokens, one plain step each
        if (guard && nforced == forced.size() && guard->take(forced)) nforced = 0;
        if (nforced < forced.size()) {
            int32_t am = -1;
            if (!S.step(tok, nullptr, am, R.err)) break;
            tok = forced[nforced++];
            continue;
        }
        // draft length: bounded by the remaining budget and context (the drafter block needs 8 free positions)
        const int room = std::min(max_tokens - R.n, S.max_ctx - (int) S.live_size() - 8);
        int32_t lk[SpecPolicy::ND_MAX + 1]; bool lookup = false;
        const int nd = S.plan(tok, room, lk, lookup);
        if (nd > 0) {
            if (!S.spec_step(tok, nd, lookup ? lk : nullptr, sp, rng, (uint64_t) R.n, em, R.err)) break;
            R.drafted += S.last_nd; R.accepted += (int) em.size() - 1;
            bool go = true;
            for (size_t i = 0; i + 1 < em.size(); ++i) {
                ++R.n;
                report_decode();
                pen.add(em[i]);
                if (guard) guard->after(em[i]);
                if (!on_token(em[i])) { go = false; break; }
                if (R.n >= max_tokens) { R.finish = "length"; go = false; break; }
            }
            if (!go) break;
            tok = em.back();
            continue;
        }
        int tk_k = 0; float tk_temp = 0.f;
        if (!greedy && S.use_topk_gpu(sp, tk_k, tk_temp)) {
            if (!S.step_sample(tok, sp, rng, (uint64_t) R.n, tok, R.err)) break;
        } else {
            int32_t am = -1;
            if (!S.step(tok, greedy ? nullptr : &logits, am, R.err)) break;
            tok = greedy ? am : (S.gumbel_spec_on ? sample_gumbel_logits(logits.data(), S.vocab, sp, S.gumbel_key, (uint64_t) R.n)
                                                  : sample(logits.data(), S.vocab, sp, rng));
        }
    }
    R.ms = (now_s() - t0) * 1e3;
    return R;
}

// ---------------------------------------------------------------- chat generation core (both chat endpoints)
struct ToolCallOut { std::string name, args, id; };
struct ChatSink {   // callbacks during generation; returning false stops it (client gone)
    std::function<void()> start = [] {};
    std::function<bool(const std::string&)> reasoning = [](const std::string&) { return true; };
    std::function<bool(const std::string&)> content = [](const std::string&) { return true; };
    std::function<bool(const ToolCallOut&, int)> tool = [](const ToolCallOut&, int) { return true; };
};
struct ChatOut { std::string content, reasoning, finish; std::vector<ToolCallOut> tcs; PrepStats ps; GenResult R; };
// prefill `prompt` and generate; stop strings are removed from the content. The caller holds S.mu. Returns false (with
// err) only when the prompt cannot be prepared (before sink.start()).
bool run_chat(const std::vector<int32_t>& prompt, const JV& tools, int max_tokens, const SampleParams& sp, const std::vector<std::string>& stops,
              ChatSink& sink, ChatOut& out, std::string& err, const char* label) {
    Service& S = *g_svc;
    std::vector<float> logits;
    if (!S.prepare(prompt, logits, out.ps, err, sp.steer)) return false;
    max_tokens = std::max(1, std::min(max_tokens, S.max_ctx - (int) prompt.size() - 1));
    sink.start();
    std::unique_ptr<ChatParser> csp = S.fmt->parser(S.tk, prompt, tools);
    ChatParser& cs = *csp;
    bool stopped_by_string = false;
    std::vector<ChatEvent> ev;
    std::string held;   // content held back while it could be the start of a stop string
    auto emit_content = [&](const std::string& txt, bool final) -> bool {
        held += txt;
        if (!stops.empty()) {
            for (const std::string& s : stops) {
                const size_t at = held.find(s);
                if (at != std::string::npos) { held.resize(at); stopped_by_string = true; }
            }
        }
        size_t safe = held.size();
        if (!stopped_by_string && !final && !stops.empty()) {
            size_t keep = 0;
            for (const std::string& s : stops)
                for (size_t k = std::min(s.size() - 1, held.size()); k > keep; --k)
                    if (held.compare(held.size() - k, k, s, 0, k) == 0) { keep = k; break; }
            safe = held.size() - keep;
        }
        if (safe > 0) {
            const std::string o = held.substr(0, safe);
            held.erase(0, safe);
            out.content += o;
            if (!sink.content(o)) return false;
        }
        return !stopped_by_string;
    };
    auto handle_events = [&]() -> bool {
        bool go = true;
        for (const ChatEvent& e : ev) {
            if (e.kind == ChatEvent::Reasoning) {
                out.reasoning += e.text;
                if (!sink.reasoning(e.text)) go = false;
            } else if (e.kind == ChatEvent::Content) {
                if (!emit_content(e.text, false)) go = false;
            } else if (e.kind == ChatEvent::ToolCall) {
                ToolCallOut tc{e.text, e.args_json, rand_id("call_")};
                if (!sink.tool(tc, (int) out.tcs.size())) go = false;
                out.tcs.push_back(tc);
            }
        }
        ev.clear();
        return go;
    };
    ThinkGuard guard(S.tk, prompt, S.loop_guard, S.reasoning_budget);
    out.R = generate(S, logits, max_tokens, sp, [&](int32_t tok) {
        const bool more = cs.feed(tok, ev);
        const bool go = handle_events();
        return more && go;
    }, &guard);
    if (guard.fired) std::fprintf(stderr, "[duet-server] %s: reasoning ended after %d tokens (%s)\n", label, guard.fired_at,
                                  guard.why == "loop" ? "it had turned into a loop" : "reasoning budget");
    cs.flush(ev);
    handle_events();
    emit_content("", true);
    out.finish = stopped_by_string ? "stop" : out.R.finish;
    if (!out.tcs.empty() && out.finish == "stop") out.finish = "tool_calls";
    const PrepStats& ps = out.ps; const GenResult& R = out.R;
    char pic[160] = "";
    if (ps.pics) std::snprintf(pic, sizeof pic, " [%d picture%s, %d tokens; %d encoded in %.0f ms]", ps.pics, ps.pics > 1 ? "s" : "", ps.pic_tokens, ps.encoded, ps.enc_ms);
    // the sampling settings when the request changed the defaults
    std::string smp;
    {
        const SampleParams& d = g_svc->defaults;
        char b[160];
        if (sp.temperature != d.temperature || sp.top_p != d.top_p || sp.top_k != d.top_k || sp.min_p != d.min_p || sp.presence != d.presence ||
            sp.frequency != d.frequency) {
            std::snprintf(b, sizeof b, " [temp %.2f top_p %.2f top_k %d min_p %.2f presence %.2f frequency %.2f]", sp.temperature, sp.top_p, sp.top_k,
                          sp.min_p, sp.presence, sp.frequency);
            smp = b;
        }
    }
    std::string pf_desc;
    if (ps.prefilled > 0) {
        const double eff_tps = ps.ms > 0.0 ? ps.prefilled / (ps.ms / 1e3) : 0.0;
        char pfb[256];
        if (ps.remote_delegated) {
            if (ps.remote_dflash_ms > 0.0) {
                std::snprintf(pfb, sizeof pfb, ", %.1f t/s [delegated %s: remote %d in %.0f ms (df %.0f ms) + local tail %d in %.0f ms]",
                              eff_tps, ps.remote_v2 ? "v2" : "v1", ps.remote_tokens, ps.remote_ms, ps.remote_dflash_ms,
                              ps.local_tail_tokens, ps.tail_ms);
            } else {
                std::snprintf(pfb, sizeof pfb, ", %.1f t/s [delegated %s: remote %d in %.0f ms + local tail %d in %.0f ms]",
                              eff_tps, ps.remote_v2 ? "v2" : "v1", ps.remote_tokens, ps.remote_ms,
                              ps.local_tail_tokens, ps.tail_ms);
            }
        } else if (!ps.remote_fallback.empty()) {
            std::snprintf(pfb, sizeof pfb, ", %.1f t/s [local; remote fallback: %s]",
                          eff_tps, ps.remote_fallback.c_str());
        } else if (!ps.remote_skip.empty() && S.remote_prefill.cfg.enabled()) {
            std::snprintf(pfb, sizeof pfb, ", %.1f t/s [local; remote skipped: %s]",
                          eff_tps, ps.remote_skip.c_str());
        } else {
            std::snprintf(pfb, sizeof pfb, ", %.1f t/s [local]", eff_tps);
        }
        pf_desc = pfb;
    }
    std::fprintf(stderr, "[duet-server] %s: prompt %d (cached %d%s, prefilled %d in %.0f ms%s)%s%s | gen %d in %.0f ms (%.1f t/s)%s | %s\n",
                 label, ps.prompt, ps.cached, ps.unparked ? (ps.point ? (ps.from_disk ? " from disk, restore point" : " from host, restore point") : ps.from_disk ? " from disk" : " from host") : "", ps.prefilled, ps.ms, pf_desc.c_str(), ps.parked ? " [previous sequence parked]" : "",
                 pic, R.n, R.ms, R.n / std::max(1e-9, R.ms / 1e3), smp.c_str(), out.finish.c_str());
    return true;
}
// ---------------------------------------------------------------- pictures in requests
// the picture parts of the messages, in prompt order (OpenAI image_url / Responses input_image / {"image": ...} /
// Anthropic-style {"source": {"data": ...}}): their bytes. Only data: URLs (base64) are read.
bool picture_bytes(const JV& part, std::vector<uint8_t>& out, std::string& err) {
    std::string url;
    const JV& iu = part["image_url"];
    if (iu.is_str()) url = iu.s;
    else if (iu.is_obj() && iu["url"].is_str()) url = iu["url"].s;
    else if (part["image"].is_str()) url = part["image"].s;
    else if (part["source"].is_obj() && part["source"]["data"].is_str()) url = "data:;base64," + part["source"]["data"].s;
    if (url.empty()) { err = "a picture part has no image_url"; return false; }
    if (url.compare(0, 5, "data:") != 0) { err = "pictures must be sent inline as data: URLs (base64); this server does not fetch " + url.substr(0, 60); return false; }
    const size_t comma = url.find(',');
    if (comma == std::string::npos || url.rfind(";base64", comma) == std::string::npos) { err = "a picture data: URL is not base64"; return false; }
    if (!base64_decode(url.substr(comma + 1), out) || out.empty()) { err = "a picture's base64 data is invalid"; return false; }
    return true;
}
void collect_picture_parts(const JV& messages, std::vector<const JV*>& parts) {
    if (!messages.is_arr()) return;
    for (const JV& m : messages.a) {
        const JV& c = m["content"];
        if (!c.is_arr()) continue;
        for (const JV& part : c.a) {
            if (!part.is_obj()) continue;
            const std::string ty = part["type"].str_or("");
            if (ty == "image" || ty == "image_url" || ty == "input_image" || (ty.empty() && (part.get("image") || part.get("image_url")))) parts.push_back(&part);
        }
    }
}
uint64_t fnv1a(const uint8_t* p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
uint64_t mix64(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33; return x; }
std::mutex g_dims_mu;
std::map<uint64_t, std::pair<int, int>> g_dims;   // picture bytes hash -> token grid (this tower and limit)
// expand the rendered prompt's placeholders into the pictures' image tokens (keys), and the M-RoPE positions
bool attach_pictures(Service& S, const JV& messages, std::vector<int32_t>& prompt, PicSet& ps, std::string& err) {
    std::vector<const JV*> parts;
    collect_picture_parts(messages, parts);
    size_t pads = 0;
    if (S.image_pad >= 0) for (int32_t t : prompt) pads += t == S.image_pad;
    if (parts.empty() && pads == 0) return true;
    if (!S.vision) { err = "this model was started without a vision tower (--vision); it cannot read pictures"; return false; }
    if (parts.size() != pads) { err = std::to_string(parts.size()) + " pictures for " + std::to_string(pads) + " picture places in the prompt"; return false; }
    for (const JV* part : parts) {
        Pic p;
        if (!picture_bytes(*part, p.bytes, err)) return false;
        const uint64_t h = fnv1a(p.bytes.data(), p.bytes.size());
        bool known = false;
        {
            std::lock_guard<std::mutex> lk(g_dims_mu);
            auto it = g_dims.find(h);
            if (it != g_dims.end()) { p.nx = it->second.first; p.ny = it->second.second; known = true; }
        }
        if (!known) {
            p.in = std::make_shared<VisionInput>();
            if (!S.vision->prepare(p.bytes.data(), p.bytes.size(), *p.in, err)) return false;
            p.nx = p.in->nx; p.ny = p.in->ny;
            std::lock_guard<std::mutex> lk(g_dims_mu);
            if (g_dims.size() > 100000) g_dims.clear();
            g_dims[h] = {p.nx, p.ny};
        }
        p.hash = mix64(h ^ mix64(((uint64_t) p.nx << 32) | (uint64_t) p.ny));
        ps.pics.push_back(std::move(p));
    }
    std::vector<int32_t> out;
    size_t k = 0;
    for (int32_t t : prompt) {
        if (t != S.image_pad) { out.push_back(t); continue; }
        Pic& p = ps.pics[k++];
        p.start = (int) out.size();
        for (int i = 0; i < p.ntok(); ++i) out.push_back(-1 - (int32_t) (mix64(p.hash + (uint64_t) i * 0x9E3779B97F4A7C15ull) & 0x3FFFFFFF));
    }
    prompt.swap(out);
    if ((int) prompt.size() >= S.max_ctx) { err = "prompt with its pictures exceeds the context size (" + std::to_string(S.max_ctx) + ")"; return false; }
    if (S.engp->uses_mrope()) {
        // text: (p, p, p); a picture's token (row y, column x): (p0, p0 + y, p0 + x), then p = p0 + max(nx, ny)
        ps.rpos.resize(prompt.size() * 3);
        int p = 0;
        size_t i = 0;
        for (const Pic& pc : ps.pics) {
            for (; i < (size_t) pc.start; ++i, ++p) { ps.rpos[3 * i] = ps.rpos[3 * i + 1] = ps.rpos[3 * i + 2] = p; }
            for (int j = 0; j < pc.ntok(); ++j, ++i) { ps.rpos[3 * i] = p; ps.rpos[3 * i + 1] = p + j / pc.nx; ps.rpos[3 * i + 2] = p + j % pc.nx; }
            p += std::max(pc.nx, pc.ny);
        }
        for (; i < prompt.size(); ++i, ++p) { ps.rpos[3 * i] = ps.rpos[3 * i + 1] = ps.rpos[3 * i + 2] = p; }
        ps.delta = p - (int) prompt.size();
    }
    return true;
}
struct PicScope {   // the request's pictures for the engine while S.mu is held
    Service& S;
    PicScope(Service& s, const PicSet& p) : S(s) { S.pics = p.pics.empty() ? nullptr : &p; }
    ~PicScope() { S.pics = nullptr; }
};
struct ReqScope {   // tracks request activity and triggers periodic SSD auto-save after response is sent
    Service& S;
    ReqScope(Service& s, int fd = -1) : S(s) { S.req_fd = fd; S.req_busy.store(true); S.last_activity_s.store(now_s()); }
    ~ReqScope() {
        S.req_fd = -1;
        S.last_activity_s.store(now_s());
        if (!g_stopping) S.maybe_periodic_save();
        S.req_busy.store(false);
    }
};

JV effort_of(const JV& req) {
    JV effort = req["reasoning_effort"];
    if (effort.is_null() && req["reasoning"].is_obj()) effort = req["reasoning"]["effort"];
    return effort;
}

// ---------------------------------------------------------------- /v1/chat/completions
void handle_chat(int fd, const JV& req) {
    Service& S = *g_svc;
    std::vector<int32_t> prompt;
    std::string err;
    if (!S.fmt->render(S.tk, req["messages"], req["tools"], effort_of(req), prompt, err)) { respond_error(fd, 400, err); return; }
    PicSet pics;
    if (!attach_pictures(S, req["messages"], prompt, pics, err)) { respond_error(fd, 400, err); return; }
    const bool stream = req["stream"].truthy();
    const bool include_usage = req["stream_options"]["include_usage"].truthy();
    const int max_tokens = (int) (req["max_completion_tokens"].is_num() ? req["max_completion_tokens"].as_int()
                                                                        : req["max_tokens"].is_num() ? req["max_tokens"].as_int() : 1 << 30);
    const SampleParams sp = parse_sampling(req);
    const std::vector<std::string> stops = parse_stop(req);
    const std::string id = rand_id("chatcmpl-");
    const long long created = unix_time();
    Sse sse{fd};
    auto chunk_json = [&](const JV& delta, const char* finish) {
        JV c = JV::obj();
        c.set("id", JV::str(id)); c.set("object", JV::str("chat.completion.chunk")); c.set("created", JV::num(created));
        c.set("model", JV::str(S.model_name));
        JV ch = JV::obj(); ch.set("index", JV::num(0)); ch.set("delta", delta);
        ch.set("finish_reason", finish ? JV::str(finish) : JV());
        JV arr = JV::arr(); arr.push(ch);
        c.set("choices", arr);
        return c.dump();
    };
    ChatSink sink;
    if (stream) {
        sink.start = [&] {
            sse.begin();
            JV d = JV::obj(); d.set("role", JV::str("assistant")); d.set("content", JV::str(""));
            sse.event(chunk_json(d, nullptr));
        };
        sink.reasoning = [&](const std::string& t) { JV d = JV::obj(); d.set("reasoning_content", JV::str(t)); return sse.event(chunk_json(d, nullptr)); };
        sink.content = [&](const std::string& t) { JV d = JV::obj(); d.set("content", JV::str(t)); return sse.event(chunk_json(d, nullptr)); };
        sink.tool = [&](const ToolCallOut& tc, int index) {
            JV fnj = JV::obj(); fnj.set("name", JV::str(tc.name)); fnj.set("arguments", JV::str(tc.args));
            JV t = JV::obj(); t.set("index", JV::num(index)); t.set("id", JV::str(tc.id));
            t.set("type", JV::str("function")); t.set("function", fnj);
            JV arr = JV::arr(); arr.push(t);
            JV d = JV::obj(); d.set("tool_calls", arr);
            return sse.event(chunk_json(d, nullptr));
        };
    }
    std::lock_guard<std::mutex> lock(S.mu);
    ReqScope req_scope(S, fd);
    PicScope pic_scope(S, pics);
    ChatOut out;
    if (!run_chat(prompt, req["tools"], max_tokens, sp, stops, sink, out, err, "chat")) { if (client_alive(fd)) respond_error(fd, g_stopping ? 503 : 400, err); return; }
    const PrepStats& ps = out.ps; const GenResult& R = out.R;
    if (stream) {
        JV d = JV::obj();
        JV c = JV::parse(chunk_json(d, out.finish.c_str()));
        c.set("timings", timings_json(ps, R.n, R.ms, R.drafted, R.accepted));
        sse.event(c.dump());
        if (include_usage) {
            JV u = JV::obj();
            u.set("id", JV::str(id)); u.set("object", JV::str("chat.completion.chunk")); u.set("created", JV::num(created));
            u.set("model", JV::str(S.model_name)); u.set("choices", JV::arr()); u.set("usage", usage_json(ps, R.n, R.ms));
            sse.event(u.dump());
        }
        sse.end();
        return;
    }
    JV msg = JV::obj();
    msg.set("role", JV::str("assistant"));
    msg.set("content", out.content.empty() && !out.tcs.empty() ? JV() : JV::str(out.content));
    if (!out.reasoning.empty()) msg.set("reasoning_content", JV::str(out.reasoning));
    if (!out.tcs.empty()) {
        JV arr = JV::arr();
        for (const ToolCallOut& tc : out.tcs) {
            JV fnj = JV::obj(); fnj.set("name", JV::str(tc.name)); fnj.set("arguments", JV::str(tc.args));
            JV t = JV::obj(); t.set("id", JV::str(tc.id)); t.set("type", JV::str("function")); t.set("function", fnj);
            arr.push(t);
        }
        msg.set("tool_calls", arr);
    }
    JV ch = JV::obj(); ch.set("index", JV::num(0)); ch.set("message", msg); ch.set("finish_reason", JV::str(out.finish));
    JV choices = JV::arr(); choices.push(ch);
    JV o = JV::obj();
    o.set("id", JV::str(id)); o.set("object", JV::str("chat.completion")); o.set("created", JV::num(created));
    o.set("model", JV::str(S.model_name)); o.set("choices", choices);
    o.set("usage", usage_json(ps, R.n, R.ms)); o.set("timings", timings_json(ps, R.n, R.ms, R.drafted, R.accepted));
    respond(fd, 200, o.dump());
}

// ---------------------------------------------------------------- /v1/responses (OpenAI Responses API)
// Converted to chat messages: `instructions` -> system message; input items: messages (input_text / output_text parts),
// function_call (-> assistant tool_calls), function_call_output (-> tool message), reasoning (-> reasoning_content of the
// following assistant turn; its text is carried in summary / content / encrypted_content). previous_response_id replays
// a stored conversation (kept in memory for the last 256 responses unless store is false). Output: reasoning, message
// and function_call items; streaming uses the Responses SSE events.
std::string parts_text(const JV& c) {
    if (c.is_str()) return c.s;
    std::string t;
    if (c.is_arr())
        for (const JV& p : c.a) {
            if (p.is_str()) { t += p.s; continue; }
            const std::string ty = p["type"].str_or("");
            if (ty == "input_image" || ty == "image_url" || ty == "input_file") throw std::runtime_error("picture and file input is only supported in user and tool messages");
            if (p["text"].is_str()) t += p["text"].s;
        }
    return t;
}
// user / system / tool content: plain text, or the parts array when it holds pictures (rendered with them)
JV parts_content(const JV& c) {
    if (c.is_arr())
        for (const JV& p : c.a) {
            const std::string ty = p.is_obj() ? p["type"].str_or("") : "";
            if (ty == "input_image" || ty == "image_url" || ty == "image") {
                JV arr = JV::arr();
                for (const JV& q : c.a) {
                    const std::string t = q.is_obj() ? q["type"].str_or("") : "";
                    if (t == "input_file") throw std::runtime_error("file input is not supported by this server");
                    if (q.is_str()) { JV x = JV::obj(); x.set("type", JV::str("text")); x.set("text", q); arr.push(x); }
                    else arr.push(q);
                }
                return arr;
            }
        }
    return JV::str(parts_text(c));
}
struct RespStore {
    std::mutex mu;
    std::deque<std::pair<std::string, JV>> items;   // response id -> chat messages up to and including that response
    void put(const std::string& id, JV msgs) {
        std::lock_guard<std::mutex> l(mu);
        items.emplace_back(id, std::move(msgs));
        while (items.size() > 256) items.pop_front();
    }
    bool get(const std::string& id, JV& msgs) {
        std::lock_guard<std::mutex> l(mu);
        for (auto& kv : items) if (kv.first == id) { msgs = kv.second; return true; }
        return false;
    }
};
RespStore g_resp_store;
JV responses_to_messages(const JV& req, std::string& err) {
    JV msgs = JV::arr();
    if (req["previous_response_id"].is_str()) {
        if (!g_resp_store.get(req["previous_response_id"].s, msgs)) { err = "previous_response_id not found: " + req["previous_response_id"].s; return JV(); }
        // the stored conversation starts with the earlier request's instructions; this request's replace them
        if (!msgs.a.empty() && msgs.a[0]["role"].str_or("") == "system" && msgs.a[0]["_instructions"].truthy()) msgs.a.erase(msgs.a.begin());
    }
    if (req["instructions"].is_str() && !req["instructions"].s.empty()) {
        JV m = JV::obj(); m.set("role", JV::str("system")); m.set("content", JV::str(req["instructions"].s)); m.set("_instructions", JV::boolean(true));
        msgs.a.insert(msgs.a.begin(), m);
    }
    std::string pending_reasoning;
    JV* open_asst = nullptr;   // assistant message receiving function_calls / text of the same turn
    auto asst = [&]() -> JV& {
        if (!open_asst) {
            JV m = JV::obj(); m.set("role", JV::str("assistant")); m.set("content", JV::str(""));
            if (!pending_reasoning.empty()) { m.set("reasoning_content", JV::str(pending_reasoning)); pending_reasoning.clear(); }
            msgs.push(m);
            open_asst = &msgs.a.back();
        }
        return *open_asst;
    };
    const JV& input = req["input"];
    if (input.is_str()) {
        JV m = JV::obj(); m.set("role", JV::str("user")); m.set("content", JV::str(input.s)); msgs.push(m);
    } else if (input.is_arr()) {
        for (const JV& it : input.a) {
            const std::string type = it["type"].str_or(it.get("role") ? "message" : "");
            if (type == "message") {
                std::string role = it["role"].str_or("user");
                if (role == "developer") role = "system";
                const std::string text = role == "assistant" || role == "system" ? parts_text(it["content"]) : std::string();
                if (role == "assistant") {
                    JV& a = asst();
                    a.set("content", JV::str(a["content"].str_or("") + text));
                    continue;
                }
                open_asst = nullptr;
                JV m = JV::obj(); m.set("role", JV::str(role)); m.set("content", role == "system" ? JV::str(text) : parts_content(it["content"])); msgs.push(m);
            } else if (type == "function_call") {
                JV& a = asst();
                JV fn = JV::obj(); fn.set("name", JV::str(it["name"].str_or(""))); fn.set("arguments", JV::str(it["arguments"].str_or("{}")));
                JV tc = JV::obj(); tc.set("id", JV::str(it["call_id"].str_or(it["id"].str_or("")))); tc.set("type", JV::str("function")); tc.set("function", fn);
                if (!a["tool_calls"].is_arr()) a.set("tool_calls", JV::arr());
                for (auto& kv : a.o) if (kv.first == "tool_calls") kv.second.push(tc);
            } else if (type == "function_call_output") {
                open_asst = nullptr;
                JV m = JV::obj(); m.set("role", JV::str("tool")); m.set("tool_call_id", JV::str(it["call_id"].str_or("")));
                m.set("content", parts_content(it["output"])); msgs.push(m);
            } else if (type == "reasoning") {
                std::string t;
                if (it["content"].is_arr()) t = parts_text(it["content"]);
                if (t.empty() && it["summary"].is_arr()) t = parts_text(it["summary"]);
                if (t.empty() && it["encrypted_content"].is_str()) t = it["encrypted_content"].s;
                if (open_asst) open_asst = nullptr;
                pending_reasoning += t;
            } else if (type == "item_reference" || type.empty()) {
                continue;
            } else { err = "unsupported input item type: " + type; return JV(); }
        }
    }
    return msgs;
}
JV tools_from_responses(const JV& tools) {
    JV out = JV::arr();
    if (!tools.is_arr()) return out;
    for (const JV& t : tools.a) {
        if (t["type"].str_or("") != "function") continue;   // hosted tools (web_search, ...) are not available
        if (t["function"].is_obj()) { out.push(t); continue; }   // already in chat format
        JV fn = JV::obj();
        fn.set("name", JV::str(t["name"].str_or("")));
        if (t["description"].is_str()) fn.set("description", t["description"]);
        fn.set("parameters", t["parameters"].is_obj() ? t["parameters"] : JV::obj());
        JV c = JV::obj(); c.set("type", JV::str("function")); c.set("function", fn);
        out.push(c);
    }
    return out;
}
void handle_responses(int fd, const JV& req) {
    Service& S = *g_svc;
    std::string err;
    JV msgs;
    try { msgs = responses_to_messages(req, err); } catch (const std::exception& e) { err = e.what(); }
    if (!err.empty()) { respond_error(fd, 400, err); return; }
    const JV tools = tools_from_responses(req["tools"]);
    JV clean = JV::arr();   // without our bookkeeping fields
    for (const JV& m : msgs.a) { JV c = JV::obj(); for (const auto& kv : m.o) if (kv.first[0] != '_') c.set(kv.first, kv.second); clean.push(c); }
    std::vector<int32_t> prompt;
    if (!S.fmt->render(S.tk, clean, tools, effort_of(req), prompt, err)) { respond_error(fd, 400, err); return; }
    PicSet pics;
    if (!attach_pictures(S, clean, prompt, pics, err)) { respond_error(fd, 400, err); return; }
    const bool stream = req["stream"].truthy();
    const int max_tokens = (int) (req["max_output_tokens"].is_num() ? req["max_output_tokens"].as_int() : 1 << 30);
    const SampleParams sp = parse_sampling(req);
    const bool want_enc = [&] { if (req["include"].is_arr()) for (const JV& x : req["include"].a) if (x.str_or("") == "reasoning.encrypted_content") return true; return false; }();
    const std::string id = rand_id("resp_");
    const long long created = unix_time();
    Sse sse{fd};
    long long seq = 0;
    auto send = [&](const char* type, JV ev) {
        ev.set("type", JV::str(type)); ev.set("sequence_number", JV::num(seq++));
        return sse.chunk(std::string("event: ") + type + "\ndata: " + ev.dump() + "\n\n");
    };
    auto response_obj = [&](const char* status, const JV& output, const JV& usage, const JV& incomplete) {
        JV r = JV::obj();
        r.set("id", JV::str(id)); r.set("object", JV::str("response")); r.set("created_at", JV::num(created));
        r.set("status", JV::str(status)); r.set("error", JV()); r.set("incomplete_details", incomplete);
        r.set("instructions", req["instructions"]); r.set("max_output_tokens", req["max_output_tokens"]);
        r.set("model", JV::str(S.model_name)); r.set("output", output);
        r.set("parallel_tool_calls", JV::boolean(true)); r.set("previous_response_id", req["previous_response_id"]);
        JV rs = JV::obj(); rs.set("effort", req["reasoning"]["effort"]); rs.set("summary", req["reasoning"]["summary"]); r.set("reasoning", rs);
        r.set("store", JV::boolean(!req.get("store") || req["store"].truthy()));
        r.set("temperature", JV::real(sp.temperature)); r.set("top_p", JV::real(sp.top_p));
        r.set("tool_choice", req.get("tool_choice") ? req["tool_choice"] : JV::str("auto"));
        r.set("tools", req["tools"].is_arr() ? req["tools"] : JV::arr());
        JV tf = JV::obj(); JV fm = JV::obj(); fm.set("type", JV::str("text")); tf.set("format", fm); r.set("text", tf);
        r.set("truncation", JV::str("disabled")); r.set("usage", usage); r.set("metadata", req["metadata"].is_obj() ? req["metadata"] : JV::obj());
        return r;
    };
    // output items, built as generation proceeds
    JV output = JV::arr();
    enum Open { None, Reason, Msg } open = None;
    std::string rtext, mtext, rid, mid;
    auto reasoning_item = [&](bool done) {
        JV it = JV::obj(); it.set("type", JV::str("reasoning")); it.set("id", JV::str(rid));
        JV sum = JV::arr();
        if (done) { JV p = JV::obj(); p.set("type", JV::str("summary_text")); p.set("text", JV::str(rtext)); sum.push(p); }
        it.set("summary", sum);
        if (done) {
            JV ct = JV::arr(); JV p = JV::obj(); p.set("type", JV::str("reasoning_text")); p.set("text", JV::str(rtext)); ct.push(p);
            it.set("content", ct);
            if (want_enc) it.set("encrypted_content", JV::str(rtext));
        }
        return it;
    };
    auto message_item = [&](bool done) {
        JV it = JV::obj(); it.set("type", JV::str("message")); it.set("id", JV::str(mid));
        it.set("status", JV::str(done ? "completed" : "in_progress")); it.set("role", JV::str("assistant"));
        JV ct = JV::arr();
        if (done) { JV p = JV::obj(); p.set("type", JV::str("output_text")); p.set("text", JV::str(mtext)); p.set("annotations", JV::arr()); ct.push(p); }
        it.set("content", ct);
        return it;
    };
    auto text_part = [&](const std::string& t) { JV p = JV::obj(); p.set("type", JV::str("output_text")); p.set("text", JV::str(t)); p.set("annotations", JV::arr()); return p; };
    bool ok = true;
    auto close_open = [&]() {
        const int oi = (int) output.a.size();
        if (open == Reason) {
            if (stream) {
                JV e = JV::obj(); e.set("item_id", JV::str(rid)); e.set("output_index", JV::num(oi)); e.set("summary_index", JV::num(0));
                JV e2 = e; e.set("text", JV::str(rtext)); ok = ok && send("response.reasoning_summary_text.done", e);
                JV p = JV::obj(); p.set("type", JV::str("summary_text")); p.set("text", JV::str(rtext)); e2.set("part", p);
                ok = ok && send("response.reasoning_summary_part.done", e2);
                JV d = JV::obj(); d.set("output_index", JV::num(oi)); d.set("item", reasoning_item(true)); ok = ok && send("response.output_item.done", d);
            }
            output.push(reasoning_item(true));
        } else if (open == Msg) {
            if (stream) {
                JV e = JV::obj(); e.set("item_id", JV::str(mid)); e.set("output_index", JV::num(oi)); e.set("content_index", JV::num(0));
                JV e2 = e; e.set("text", JV::str(mtext)); ok = ok && send("response.output_text.done", e);
                e2.set("part", text_part(mtext)); ok = ok && send("response.content_part.done", e2);
                JV d = JV::obj(); d.set("output_index", JV::num(oi)); d.set("item", message_item(true)); ok = ok && send("response.output_item.done", d);
            }
            output.push(message_item(true));
        }
        open = None;
    };
    ChatSink sink;
    sink.start = [&] {
        if (!stream) return;
        sse.begin();
        JV e = JV::obj(); e.set("response", response_obj("in_progress", JV::arr(), JV(), JV()));
        send("response.created", e);
        send("response.in_progress", e);
    };
    sink.reasoning = [&](const std::string& t) {
        if (open != Reason) {
            close_open();
            open = Reason; rid = rand_id("rs_"); rtext.clear();
            if (stream) {
                const int oi = (int) output.a.size();
                JV a = JV::obj(); a.set("output_index", JV::num(oi)); a.set("item", reasoning_item(false)); ok = ok && send("response.output_item.added", a);
                JV p = JV::obj(); p.set("item_id", JV::str(rid)); p.set("output_index", JV::num(oi)); p.set("summary_index", JV::num(0));
                JV pt = JV::obj(); pt.set("type", JV::str("summary_text")); pt.set("text", JV::str("")); p.set("part", pt);
                ok = ok && send("response.reasoning_summary_part.added", p);
            }
        }
        rtext += t;
        if (stream) {
            JV d = JV::obj(); d.set("item_id", JV::str(rid)); d.set("output_index", JV::num((int) output.a.size())); d.set("summary_index", JV::num(0));
            d.set("delta", JV::str(t)); ok = ok && send("response.reasoning_summary_text.delta", d);
        }
        return ok;
    };
    sink.content = [&](const std::string& t) {
        if (open != Msg) {
            close_open();
            open = Msg; mid = rand_id("msg_"); mtext.clear();
            if (stream) {
                const int oi = (int) output.a.size();
                JV a = JV::obj(); a.set("output_index", JV::num(oi)); a.set("item", message_item(false)); ok = ok && send("response.output_item.added", a);
                JV p = JV::obj(); p.set("item_id", JV::str(mid)); p.set("output_index", JV::num(oi)); p.set("content_index", JV::num(0));
                p.set("part", text_part("")); ok = ok && send("response.content_part.added", p);
            }
        }
        mtext += t;
        if (stream) {
            JV d = JV::obj(); d.set("item_id", JV::str(mid)); d.set("output_index", JV::num((int) output.a.size())); d.set("content_index", JV::num(0));
            d.set("delta", JV::str(t)); d.set("logprobs", JV::arr()); ok = ok && send("response.output_text.delta", d);
        }
        return ok;
    };
    sink.tool = [&](const ToolCallOut& tc, int) {
        close_open();
        const int oi = (int) output.a.size();
        JV it = JV::obj(); it.set("type", JV::str("function_call")); it.set("id", JV::str(rand_id("fc_")));
        it.set("call_id", JV::str(tc.id)); it.set("name", JV::str(tc.name)); it.set("arguments", JV::str(tc.args)); it.set("status", JV::str("completed"));
        if (stream) {
            JV added = it; added.set("arguments", JV::str("")); added.set("status", JV::str("in_progress"));
            JV a = JV::obj(); a.set("output_index", JV::num(oi)); a.set("item", added); ok = ok && send("response.output_item.added", a);
            JV d = JV::obj(); d.set("item_id", it["id"]); d.set("output_index", JV::num(oi)); d.set("delta", JV::str(tc.args));
            ok = ok && send("response.function_call_arguments.delta", d);
            JV dn = JV::obj(); dn.set("item_id", it["id"]); dn.set("output_index", JV::num(oi)); dn.set("name", JV::str(tc.name)); dn.set("arguments", JV::str(tc.args));
            ok = ok && send("response.function_call_arguments.done", dn);
            JV f = JV::obj(); f.set("output_index", JV::num(oi)); f.set("item", it); ok = ok && send("response.output_item.done", f);
        }
        output.push(it);
        return ok;
    };
    std::lock_guard<std::mutex> lock(S.mu);
    ReqScope req_scope(S, fd);
    PicScope pic_scope(S, pics);
    ChatOut out;
    if (!run_chat(prompt, tools, max_tokens, sp, {}, sink, out, err, "responses")) { if (client_alive(fd)) respond_error(fd, g_stopping ? 503 : 400, err); return; }
    close_open();
    const PrepStats& ps = out.ps; const GenResult& R = out.R;
    JV usage = JV::obj();
    usage.set("input_tokens", JV::num(ps.prompt));
    JV itd = JV::obj(); itd.set("cached_tokens", JV::num(ps.cached)); usage.set("input_tokens_details", itd);
    usage.set("output_tokens", JV::num(R.n));
    JV otd = JV::obj(); otd.set("reasoning_tokens", JV::num(0)); usage.set("output_tokens_details", otd);
    usage.set("total_tokens", JV::num(ps.prompt + R.n));
    JV incomplete;
    if (out.finish == "length") { incomplete = JV::obj(); incomplete.set("reason", JV::str("max_output_tokens")); }
    JV resp = response_obj(out.finish == "length" ? "incomplete" : "completed", output, usage, incomplete);
    resp.set("output_text", JV::str(out.content));
    resp.set("timings", timings_json(ps, R.n, R.ms, R.drafted, R.accepted));
    if (!req.get("store") || req["store"].truthy()) {   // keep the conversation for previous_response_id
        JV m = msgs;
        JV a = JV::obj(); a.set("role", JV::str("assistant")); a.set("content", JV::str(out.content));
        if (!out.reasoning.empty()) a.set("reasoning_content", JV::str(out.reasoning));
        if (!out.tcs.empty()) {
            JV arr = JV::arr();
            for (const ToolCallOut& tc : out.tcs) {
                JV fnj = JV::obj(); fnj.set("name", JV::str(tc.name)); fnj.set("arguments", JV::str(tc.args));
                JV t = JV::obj(); t.set("id", JV::str(tc.id)); t.set("type", JV::str("function")); t.set("function", fnj); arr.push(t);
            }
            a.set("tool_calls", arr);
        }
        m.push(a);
        g_resp_store.put(id, m);
    }
    if (stream) {
        JV e = JV::obj(); e.set("response", resp);
        send(out.finish == "length" ? "response.incomplete" : "response.completed", e);
        if (sse.ok) send_all(fd, "0\r\n\r\n");
        return;
    }
    respond(fd, 200, resp.dump());
}

// ---------------------------------------------------------------- /v1/completions (raw prompt)
void handle_completion(int fd, const JV& req) {
    Service& S = *g_svc;
    // a string (special-token strings recognised) or an array of token ids
    std::vector<int32_t> prompt;
    if (req["prompt"].is_str()) prompt = encode_with_specials(S.tk, req["prompt"].s);
    else if (req["prompt"].is_arr() && !req["prompt"].a.empty()) {
        for (const JV& x : req["prompt"].a) {
            if (!x.is_num() || x.as_int() < 0 || x.as_int() >= S.vocab) { respond_error(fd, 400, "prompt: token ids must be in [0, vocab)"); return; }
            prompt.push_back((int32_t) x.as_int());
        }
    } else { respond_error(fd, 400, "prompt must be a string or an array of token ids"); return; }
    const bool stream = req["stream"].truthy();
    int max_tokens = req["max_tokens"].is_num() ? (int) req["max_tokens"].as_int() : 256;
    const SampleParams sp = parse_sampling(req);
    const std::vector<std::string> stops = parse_stop(req);
    const std::string id = rand_id("cmpl-");
    const long long created = unix_time();
    std::lock_guard<std::mutex> lock(S.mu);
    ReqScope req_scope(S, fd);
    std::vector<float> logits;
    PrepStats ps;
    std::string err;
    if (!S.prepare(prompt, logits, ps, err, sp.steer)) { if (client_alive(fd)) respond_error(fd, 400, err); return; }
    max_tokens = std::max(1, std::min(max_tokens, S.max_ctx - (int) prompt.size() - 1));
    Sse sse{fd};
    if (stream) sse.begin();
    std::string text, pending;
    bool stopped = false;
    auto chunk = [&](const std::string& t, const char* finish) {
        JV c = JV::obj();
        c.set("id", JV::str(id)); c.set("object", JV::str("text_completion")); c.set("created", JV::num(created));
        c.set("model", JV::str(S.model_name));
        JV ch = JV::obj(); ch.set("index", JV::num(0)); ch.set("text", JV::str(t));
        ch.set("finish_reason", finish ? JV::str(finish) : JV());
        JV arr = JV::arr(); arr.push(ch); c.set("choices", arr);
        return c;
    };
    ThinkGuard guard(S.tk, prompt, S.loop_guard, S.reasoning_budget);   // a prompt that ends inside <think>
    const bool want_toks = !stream && req["return_tokens"].truthy();   // the generated ids, for offline analysis
    std::vector<int32_t> toks;
    GenResult R = generate(S, logits, max_tokens, sp, [&](int32_t tok) {
        if (S.fmt->is_end(S.tk, tok)) return false;
        if (want_toks) toks.push_back(tok);
        pending += S.tk.decode(tok);
        // emit complete UTF-8 only
        size_t n = pending.size(), i = n;
        while (i > 0 && ((uint8_t) pending[i - 1] & 0xC0) == 0x80) --i;
        if (i > 0) {
            const uint8_t c0 = (uint8_t) pending[i - 1];
            const size_t need = c0 < 0x80 ? 1 : (c0 >> 5) == 6 ? 2 : (c0 >> 4) == 14 ? 3 : 4;
            if (n - (i - 1) < need) n = i - 1;
        }
        std::string out = pending.substr(0, n);
        pending.erase(0, n);
        text += out;
        for (const std::string& s : stops) {
            const size_t at = text.find(s);
            if (at != std::string::npos) { out.resize(out.size() - (text.size() - at)); text.resize(at); stopped = true; }
        }
        if (stream && !out.empty() && !sse.event(chunk(out, nullptr).dump())) return false;
        return !stopped;
    }, &guard);
    if (guard.fired) std::fprintf(stderr, "[duet-server] completion: reasoning ended after %d tokens (%s)\n", guard.fired_at,
                                  guard.why == "loop" ? "it had turned into a loop" : "reasoning budget");
    const std::string finish = stopped ? "stop" : R.finish;
    if (stream) {
        JV c = chunk("", finish.c_str()); c.set("usage", usage_json(ps, R.n, R.ms)); c.set("timings", timings_json(ps, R.n, R.ms, R.drafted, R.accepted));
        sse.event(c.dump()); sse.end();
        return;
    }
    JV c = chunk(text, finish.c_str()); c.set("usage", usage_json(ps, R.n, R.ms)); c.set("timings", timings_json(ps, R.n, R.ms, R.drafted, R.accepted));
    if (want_toks) {
        JV ta = JV::arr();
        for (int32_t t : toks) ta.push(JV::num(t));
        JV ch = c["choices"].a[0];
        ch.set("tokens", ta);
        JV arr = JV::arr(); arr.push(ch); c.set("choices", arr);
    }
    respond(fd, 200, c.dump());
}

void handle_conn(int fd) {
    HttpReq r;
    if (!read_request(fd, r)) { ::close(fd); return; }
    try {
        if (r.method == "OPTIONS") respond(fd, 204, "");
        else if (r.method == "GET" && (r.path == "/health" || r.path == "/v1/health")) respond(fd, 200, "{\"status\":\"ok\"}");
        else if (r.method == "GET" && r.path == "/status") {
            const auto& p = g_svc->prog;
            const int ph = p.phase.load(std::memory_order_relaxed);
            static const char* kPhase[] = {"idle", "restore", "prefill", "decode"};
            JV o = JV::obj();
            o.set("model", JV::str(g_svc->model_name));
            o.set("phase", JV::str(ph >= 0 && ph <= 3 ? kPhase[ph] : "idle"));
            o.set("live_ctx", JV::num(p.live_ctx.load(std::memory_order_relaxed)));
            const double tph = p.t_phase.load(std::memory_order_relaxed);
            const double el = ph > 0 && tph > 0 ? std::max(0.0, now_s() - tph) : 0.0;
            if (ph == 1) {
                o.set("prompt_tokens", JV::num(p.prompt_tokens.load(std::memory_order_relaxed)));
                o.set("cached_tokens", JV::num(p.cached_tokens.load(std::memory_order_relaxed)));
                o.set("elapsed_s", JV::real(std::round(el * 10.0) / 10.0));
            } else if (ph == 2) {
                const int done = p.prefill_done.load(std::memory_order_relaxed);
                const int tot = p.prefill_total.load(std::memory_order_relaxed);
                const int pm = p.prefill_mode.load(std::memory_order_relaxed);
                const double tps = el > 0.05 ? done / el : 0.0;
                const double eta = tps > 0.0 && tot > done ? (tot - done) / tps : 0.0;
                if (pm == 1) o.set("phase", JV::str("remote_prefill"));
                else if (pm == 2) o.set("phase", JV::str("remote_prefill_tail"));
                o.set("prefill_delegated", JV::boolean(pm != 0));
                o.set("prompt_tokens", JV::num(p.prompt_tokens.load(std::memory_order_relaxed)));
                o.set("cached_tokens", JV::num(p.cached_tokens.load(std::memory_order_relaxed)));
                o.set("prefill_done", JV::num(done));
                o.set("prefill_total", JV::num(tot));
                o.set("pct", JV::real(tot > 0 ? std::round(1000.0 * done / tot) / 10.0 : 100.0));
                o.set("tps", JV::real(std::round(tps * 10.0) / 10.0));
                o.set("elapsed_s", JV::real(std::round(el * 10.0) / 10.0));
                o.set("eta_s", JV::real(std::round(eta * 10.0) / 10.0));
            } else if (ph == 3) {
                const int done = p.decode_done.load(std::memory_order_relaxed);
                const double tps = el > 0.05 ? done / el : 0.0;
                o.set("prompt_tokens", JV::num(p.prompt_tokens.load(std::memory_order_relaxed)));
                o.set("decode_done", JV::num(done));
                o.set("decode_max", JV::num(p.decode_max.load(std::memory_order_relaxed)));
                o.set("tps", JV::real(std::round(tps * 10.0) / 10.0));
                o.set("elapsed_s", JV::real(std::round(el * 10.0) / 10.0));
            }
            respond(fd, 200, o.dump());
        }
        else if (r.method == "POST" && r.path == "/admin/save") {
            std::lock_guard<std::mutex> lock(g_svc->mu);
            std::string e;
            if (!g_cache_on) respond(fd, 400, "{\"error\":\"no --cache-dir\"}");
            else if (!g_svc->save_cache(e)) respond(fd, 500, "{\"error\":\"" + e + "\"}");
            else respond(fd, 200, "{\"status\":\"saved\"}");
        }
        else if (r.method == "GET" && r.path == "/v1/models") {
            JV m = JV::obj(); m.set("id", JV::str(g_svc->model_name)); m.set("object", JV::str("model"));
            m.set("created", JV::num(unix_time())); m.set("owned_by", JV::str("duet"));
            // the served window (--ctx); clients such as Hermes read these instead of guessing from the model name
            m.set("context_length", JV::num(g_svc->max_ctx)); m.set("max_model_len", JV::num(g_svc->max_ctx));
            if (g_svc->engp->has_steer()) {   // requests may set "steer" (scale of the steering file; this default otherwise)
                JV st = JV::obj(); st.set("default", JV::real(g_svc->defaults.steer)); m.set("steer", st);
            }
            JV data = JV::arr(); data.push(m);
            JV out = JV::obj(); out.set("object", JV::str("list")); out.set("data", data);
            respond(fd, 200, out.dump());
        } else if (r.method == "POST" && (r.path == "/v1/chat/completions" || r.path == "/chat/completions")) {
            handle_chat(fd, JV::parse(r.body));
        } else if (r.method == "POST" && (r.path == "/v1/responses" || r.path == "/responses")) {
            handle_responses(fd, JV::parse(r.body));
        } else if (r.method == "POST" && (r.path == "/v1/completions" || r.path == "/completions")) {
            handle_completion(fd, JV::parse(r.body));
        } else respond_error(fd, 404, "unknown endpoint " + r.method + " " + r.path, "not_found");
    } catch (const std::exception& e) {
        respond_error(fd, 400, std::string("bad request: ") + e.what());
    }
    ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
    // SIGTERM / SIGINT / SIGHUP: blocked in every thread (set before CUDA starts its own threads) and handled by one
    // waiter: while loading, exit at once; once serving, stop the running request (generation ends, a prefill stops at
    // the next chunk and parks its progress), save the prompt cache (--cache-dir), exit
    {
        sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGTERM); sigaddset(&ss, SIGINT); sigaddset(&ss, SIGHUP);
        pthread_sigmask(SIG_BLOCK, &ss, nullptr);
        std::thread([ss] {
            int sig = 0;
            sigwait(&ss, &sig);
            std::fprintf(stderr, "[duet-server] signal %d: shutting down\n", sig);
            g_stopping = true;
            if (g_ready) {
                std::lock_guard<std::mutex> lock(g_svc->mu);
                std::string e;
                if (g_cache_on && !g_svc->save_cache(e)) std::fprintf(stderr, "[duet-server] cache save: %s\n", e.c_str());
            }
            std::fflush(stderr);
            _exit(0);
        }).detach();
    }
    std::string pack, tok_path, host = "127.0.0.1", name, cache_dir, vision_path;
    int vision_max = 0;
    double disk_gb = 100;
    int port = 8080, ctx = 0, batch = 0, ckpts = 4, park_mb = 4096;
    bool spec = true;
    std::string mtp_path;   // Qwen4: the MTP GGUF (default: the one mtp-*.gguf next to the model)
    std::string dflash_path;// Muse Glimmer: the DFlash-2 GGUF (default: the one dflash-*.gguf next to the model)
    std::string steer_path; // Qwen4: steering file (requests set "steer"; --steer-scale the default)
    Service* svc = new Service();
    bool user_temp = false, user_topp = false, user_topk = false, user_minp = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--pack" || a == "--model" || a == "-m") pack = next();
        else if (a == "--tokenizer") tok_path = next();
        else if (a == "--cache-dir") cache_dir = next();
        else if (a == "--park-disk-gb") disk_gb = std::atof(next().c_str());
        else if (a == "--auto-save-idle") svc->auto_save_idle = std::max(0.0, std::atof(next().c_str()));
        else if (a == "--auto-save-max")  svc->auto_save_max  = std::max(0.0, std::atof(next().c_str()));
        else if (a == "--vision") vision_path = next();
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--dflash") dflash_path = next();
        else if (a == "--steer") steer_path = next();
        else if (a == "--steer-scale") svc->defaults.steer = std::atof(next().c_str());
        else if (a == "--vision-max-tokens") vision_max = std::atoi(next().c_str());
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--batch") batch = std::atoi(next().c_str());
        else if (a == "--checkpoints") ckpts = std::atoi(next().c_str());
        else if (a == "--park-mb") park_mb = std::atoi(next().c_str());
        else if (a == "--park-min") svc->park_min_ = std::atoi(next().c_str());
        else if (a == "--points-mb") svc->pts_budget_ = (size_t) std::max(0, std::atoi(next().c_str())) << 20;
        else if (a == "--name") name = next();
        else if (a == "--temp") { svc->defaults.temperature = std::atof(next().c_str()); user_temp = true; }
        else if (a == "--top-p") { svc->defaults.top_p = std::atof(next().c_str()); user_topp = true; }
        else if (a == "--top-k") { svc->defaults.top_k = std::atoi(next().c_str()); user_topk = true; }
        else if (a == "--min-p") { svc->defaults.min_p = std::atof(next().c_str()); user_minp = true; }
        else if (a == "--presence-penalty") svc->defaults.presence = std::atof(next().c_str());
        else if (a == "--no-loop-guard") svc->loop_guard = false;
        else if (a == "--reasoning-budget") svc->reasoning_budget = std::atoi(next().c_str());
        else if (a == "--frequency-penalty") svc->defaults.frequency = std::atof(next().c_str());
        else if (a == "--no-spec") spec = false;
        else if (a == "--prefill-worker") {
            const std::string ep = next();
            if (!kv15::parse_host_port(ep, svc->remote_prefill.cfg.host, svc->remote_prefill.cfg.port)) {
                std::fprintf(stderr, "bad --prefill-worker %s (expected HOST:PORT)\n", ep.c_str()); return 2;
            }
        }
        else if (a == "--prefill-min-tokens") svc->remote_prefill.cfg.min_tokens = std::max(0, std::atoi(next().c_str()));
        else if (a == "--prefill-min-delta")  svc->remote_prefill.cfg.min_delta  = std::max(0, std::atoi(next().c_str()));
        else if (a == "--prefill-tail")       svc->remote_prefill.cfg.tail_tokens = std::max(1, std::atoi(next().c_str()));
        else if (a == "--prefill-cooldown-s") svc->remote_prefill.cfg.cooldown_s = std::max(0.0, std::atof(next().c_str()));
        else if (a == "--prefill-no-crc")     svc->remote_prefill.cfg.enable_crc = false;
        else if (a == "--prefill-dtype") {
            const std::string dt = next();
            if (dt == "fp16") svc->remote_prefill.cfg.preferred_dtype = kv15::DTYPE_FP16;
            else if (dt == "bf16") svc->remote_prefill.cfg.preferred_dtype = kv15::DTYPE_BF16;
            else if (dt == "q8" || dt == "gl_q8") svc->remote_prefill.cfg.preferred_dtype = kv15::DTYPE_GL_Q8_PLANAR;
            else { std::fprintf(stderr, "bad --prefill-dtype %s (expected fp16|bf16|q8)\n", dt.c_str()); return 2; }
        }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    const bool is_strata = pack.size() > 7 && pack.compare(pack.size() - 7, 7, ".strata") == 0;
    bool is_q4 = false, is_gl = false;
    if (pack.empty() || (is_strata && tok_path.empty())) {
        std::fprintf(stderr, "usage: duet-server --model MODEL.strata --tokenizer MODEL.gguf   (Inkling-2)\n"
                             "       duet-server --model MODEL.gguf                              (Qwen3.5 / 3.8, arch qwen35)\n"
                             "                   [--host H] [--port P] [--ctx N] [--batch N] [--checkpoints N] [--park-mb MB] [--park-min TOKENS] [--points-mb MB] [--cache-dir DIR] [--park-disk-gb N] [--auto-save-idle SEC] [--auto-save-max SEC]\n"
                             "                   [--vision Inkling-2-Mini-Vision.strata | mmproj.gguf] [--vision-max-tokens N]\n"
                             "                   [--name NAME] [--temp T] [--top-p P] [--top-k K] [--min-p P]\n"
                             "                   [--presence-penalty X] [--frequency-penalty X] [--reasoning-budget N] [--no-loop-guard]\n"
                             "                   [--no-spec]\n"
                             "                   [--prefill-worker HOST:PORT [--prefill-min-tokens N] [--prefill-min-delta N] [--prefill-tail N] [--prefill-dtype fp16|bf16|q8] [--prefill-cooldown-s SEC] [--prefill-no-crc]]\n"
                             "                   [--steer EDIT.safetensors [--steer-scale S]]   (Qwen4: per-request \"steer\")\n");
        return 2;
    }
    std::string err;
    std::fprintf(stderr, "[duet-server] model: %s\n", pack.c_str());
    if (is_strata) {
        if (!svc->tk.load_gguf(tok_path, err)) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
        if (ctx <= 0) ctx = 32768;
        if (batch <= 0) batch = 2048;
        if (name.empty()) name = "inkling-2-mini";
        auto* ink = new InkLlm();
        svc->engp.reset(ink);
        EngineOpts o;
        o.max_ctx = ctx; o.max_batch = batch; o.max_checkpoints = ckpts; o.drafter = spec; o.park_bytes = (size_t) std::max(0, park_mb) << 20;
        if (!ink->e.load(pack, o, err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
        svc->fmt = make_inkling_format();
    } else {
        Gguf meta;
        if (!meta.open(pack, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const std::string arch = meta.get_str("general.architecture");
        if (arch != "qwen35" && arch != "qwen4exp" && arch != "muse-glimmer") { std::fprintf(stderr, "unsupported GGUF architecture '%s'\n", arch.c_str()); return 1; }
        is_q4 = arch == "qwen4exp";
        is_gl = arch == "muse-glimmer";
        if (!svc->tk.load_gguf(tok_path.empty() ? pack : tok_path, err)) { std::fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
        if (ctx <= 0) ctx = 32768;
        if (batch <= 0) batch = (is_q4 || is_gl) ? 2048 : 1024;
        if (name.empty()) name = is_gl ? "muse-glimmer-1.5" : is_q4 ? "qwen4-35b-a3b" : "qwen3.8-27b";
        // the model card's sampling defaults (general.sampling.*) unless given on the command line
        if (!user_temp) svc->defaults.temperature = meta.get_float("general.sampling.temp", svc->defaults.temperature);
        if (!user_topp) svc->defaults.top_p = meta.get_float("general.sampling.top_p", svc->defaults.top_p);
        if (!user_topk) svc->defaults.top_k = (int) meta.get_int("general.sampling.top_k", svc->defaults.top_k);
        if (!user_minp) svc->defaults.min_p = meta.get_float("general.sampling.min_p", svc->defaults.min_p);
        if (is_gl) {
            auto* gl = new GlLlm();
            svc->engp.reset(gl);
            GlOpts o;
            o.max_ctx = ctx; o.max_batch = batch; o.max_checkpoints = ckpts; o.park_bytes = (size_t) std::max(0, park_mb) << 20;
            if (spec && dflash_path.empty()) {
                const size_t sl = pack.find_last_of('/');
                const std::string dir = sl == std::string::npos ? "." : pack.substr(0, sl);
                std::vector<std::string> found;
                if (DIR* dd = opendir(dir.c_str())) {
                    while (dirent* de = readdir(dd)) {
                        const std::string f = de->d_name;
                        if (f.size() > 12 && f.compare(0, 7, "dflash-") == 0 && f.compare(f.size() - 5, 5, ".gguf") == 0) found.push_back(dir + "/" + f);
                    }
                    closedir(dd);
                }
                if (found.size() == 1) dflash_path = found[0];
                else if (found.size() > 1) std::fprintf(stderr, "[duet-server] several dflash-*.gguf next to the model: pass --dflash FILE\n");
            }
            if (spec) o.dflash_path = dflash_path;
            if (!gl->e.load(pack, o, err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
            svc->fmt = make_glimmer_format();
        } else if (is_q4) {
            auto* q4 = new Q4Llm();
            svc->engp.reset(q4);
            Q4Opts o;
            o.max_ctx = ctx; o.max_batch = batch; o.max_checkpoints = ckpts; o.park_bytes = (size_t) std::max(0, park_mb) << 20;
            if (spec && mtp_path.empty()) {   // the MTP file ships separately (mtp-<name>.gguf): take the one in the model's folder
                const size_t sl = pack.find_last_of('/');
                const std::string dir = sl == std::string::npos ? "." : pack.substr(0, sl);
                std::vector<std::string> found;
                if (DIR* dd = opendir(dir.c_str())) {
                    while (dirent* de = readdir(dd)) {
                        const std::string f = de->d_name;
                        if (f.size() > 9 && f.compare(0, 4, "mtp-") == 0 && f.compare(f.size() - 5, 5, ".gguf") == 0) found.push_back(dir + "/" + f);
                    }
                    closedir(dd);
                }
                if (found.size() == 1) mtp_path = found[0];
                else if (found.size() > 1) std::fprintf(stderr, "[duet-server] several mtp-*.gguf next to the model: pass --mtp FILE\n");
                // none: a model that carries its MTP layer (blk.<n_layer>.nextn.*, e.g. unsloth's quants) is its own MTP file
                else if (meta.get_int("qwen4exp.nextn_predict_layers", 0) > 0) mtp_path = pack;
            }
            if (spec) o.mtp_path = mtp_path;
            o.steer_path = steer_path;
            if (!q4->e.load(pack, o, err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
            svc->fmt = make_qwen4_format();
        } else {
            auto* qw = new QwLlm();
            svc->engp.reset(qw);
            QwOpts o;
            o.max_ctx = ctx; o.max_batch = batch; o.max_checkpoints = ckpts; o.park_bytes = (size_t) std::max(0, park_mb) << 20;
            if (!qw->e.load(pack, o, err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
            svc->fmt = make_qwen_format();
        }
    }
    if (!steer_path.empty() && !svc->engp->has_steer()) { std::fprintf(stderr, "--steer: Qwen4 models only\n"); return 2; }
    if (svc->defaults.steer != 0 && !svc->engp->has_steer()) { std::fprintf(stderr, "--steer-scale needs --steer\n"); return 2; }
    svc->max_ctx = ctx; svc->vocab = svc->engp->vocab(); svc->model_name = name;
    svc->set_slots(ckpts);
    svc->spec_on = spec && svc->engp->has_drafter();
    svc->dpol[0].max_nd = svc->dpol[1].max_nd = std::max(1, svc->engp->max_draft());
    if (is_gl) {
        // DFlash-2 always runs a 16-token block forward (~0.5 plain-token units) regardless of nd, so probing with nd=1
        // always loses; probe at nd=7 so the policy measures true block-draft acceptance.
        svc->dpol[0].draft_cost = svc->dpol[1].draft_cost = 0.45;
        svc->dpol[0].probe_nd   = svc->dpol[1].probe_nd   = 7;
    }
    if (svc->remote_prefill.cfg.enabled()) {
        if (!svc->engp->can_ingest_global_kv()) {
            std::fprintf(stderr, "[duet-server] warning: --prefill-worker ignored (model does not support KV15 global KV ingest)\n");
            svc->remote_prefill.cfg.host.clear();
            svc->remote_prefill.cfg.port = 0;
        } else {
            std::string fperr;
            svc->remote_prefill.model_fingerprint = kv15::compute_model_fingerprint(pack, &fperr);
            const char* dts = svc->remote_prefill.cfg.preferred_dtype == kv15::DTYPE_GL_Q8_PLANAR ? "gl_q8" :
                              (svc->remote_prefill.cfg.preferred_dtype == kv15::DTYPE_BF16 ? "bf16" : "fp16");
            const bool eng_v2 = svc->remote_prefill.engine_supports_v2(*svc->engp);
            const bool use_v2 = svc->remote_prefill.will_try_v2(svc->engp->swa_window(), eng_v2);
            std::fprintf(stderr, "[duet-server] remote prefill: %s (mode=%s, min_tokens=%d, min_delta=%d, tail=%d, dtype=%s, cooldown=%.0fs, crc=%s, fp=0x%016llx, df_mask=0x%016llx)\n",
                         svc->remote_prefill.cfg.endpoint().c_str(), use_v2 ? "kv15_v2" : "kv15_v1",
                         svc->remote_prefill.cfg.min_tokens, svc->remote_prefill.cfg.min_delta,
                         svc->remote_prefill.planned_tail(svc->engp->swa_window(), eng_v2), dts,
                         svc->remote_prefill.cfg.cooldown_s, svc->remote_prefill.cfg.enable_crc ? "on" : "off",
                         (unsigned long long) svc->remote_prefill.model_fingerprint,
                         (unsigned long long) svc->engp->dflash_tap_mask());
        }
    }
    g_svc = svc;
    // warm up (graph capture, first-launch costs)
    { std::vector<float> lg; PrepStats ps; std::vector<int32_t> w = svc->tk.encode("Hello"); svc->prepare(w, lg, ps, err); int32_t am; svc->step(w[0], nullptr, am, err);
      if (svc->spec_on && !svc->engp->prepare_speculative(err)) { std::fprintf(stderr, "spec graphs: %s\n", err.c_str()); svc->spec_on = false; }
      // the speculation policy compares against the plain-decode time: seed it with the median of a few warm steps
      // (the first step above includes graph capture)
      std::vector<double> ts;
      for (int i = 0; i < 9; ++i) { const double t = now_s(); if (!svc->step(am, nullptr, am, err)) break; ts.push_back(now_s() - t); }
      if (!ts.empty()) { std::sort(ts.begin(), ts.end()); svc->dpol[0].t_plain = svc->dpol[1].t_plain = ts[ts.size() / 2]; } }
    std::fprintf(stderr, "[duet-server] sampling defaults: temp %.2f top_p %.2f top_k %d min_p %.2f presence %.2f frequency %.2f, chat format %s\n",
                 svc->defaults.temperature, svc->defaults.top_p, svc->defaults.top_k, svc->defaults.min_p, svc->defaults.presence, svc->defaults.frequency,
                 svc->fmt->name());

    svc->batch_ = batch;
    // pictures: the vision tower (weights in pinned host memory, encoded on a GPU per picture)
    if (!vision_path.empty()) {
        const double tv = now_s();
        auto vt = std::make_unique<VisionTower>();
        if (!vt->load(vision_path, vision_max, err)) { std::fprintf(stderr, "[duet-server] vision: %s\n", err.c_str()); return 1; }
        const bool ink_tower = std::string(vt->kind()) == "inkling";
        const bool gl_tower = std::string(vt->kind()) == "muse-glimmer";
        if (ink_tower != is_strata || gl_tower != is_gl || vt->out_dim() != svc->engp->embed_width()) {
            std::fprintf(stderr, "[duet-server] vision: %s does not belong to this model (%s tower, %d wide; the model is %d wide)\n",
                         vision_path.c_str(), vt->kind(), vt->out_dim(), svc->engp->embed_width());
            return 1;
        }
        svc->image_pad = svc->tk.special(is_strata ? "<|unused_200054|>" : is_gl ? "<|patch|>" : "<|image_pad|>");
        if (svc->image_pad < 0) { std::fprintf(stderr, "[duet-server] vision: the tokenizer has no picture placeholder token\n"); return 1; }
        std::fprintf(stderr, "[duet-server] vision: %s tower from %s (up to %d tokens a picture, loaded in %.1f s)\n", vt->kind(),
                     vision_path.substr(vision_path.find_last_of('/') + 1).c_str(), vt->max_tokens(), now_s() - tv);
        svc->vision = std::move(vt);
    } else {
        svc->image_pad = svc->tk.special(is_strata ? "<|unused_200054|>" : is_gl ? "<|patch|>" : "<|image_pad|>");
    }
    // prompt cache persistence: restore now, save on SIGTERM / SIGINT / SIGHUP and on POST /admin/save
    {
        struct stat st{};
        if (::stat(pack.c_str(), &st) == 0)
            svc->cache_id = std::string(is_strata ? "inkling " : is_gl ? "glimmer " : is_q4 ? "qwen4 " : "qwen ") + pack + " " + std::to_string((long long) st.st_size) + " " +
                            std::to_string((long long) st.st_mtime) + " ctx " + std::to_string(ctx);
        if (!cache_dir.empty()) { svc->set_cache_dir(cache_dir, (size_t) (disk_gb * 1073741824.0)); svc->load_cache(); }
        g_cache_on = !cache_dir.empty();
        g_ready = true;
        if (svc->tty_err) {
            std::thread([] {
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    if (g_stopping) { g_svc->clear_live_line(); return; }
                    if (g_ready && g_svc->prog.phase.load(std::memory_order_relaxed) != 0) g_svc->draw_live_line();
                }
            }).detach();
        }
        if (g_cache_on && (svc->auto_save_idle > 0 || svc->auto_save_max > 0)) {
            std::thread([] {
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(2));
                    if (g_stopping) return;
                    if (!g_ready || !g_cache_on || g_svc->req_busy.load()) continue;
                    const double now = now_s();
                    const double last_act = g_svc->last_activity_s.load();
                    const double last_sv  = g_svc->last_save_atomic.load();
                    const bool idle_due = g_svc->auto_save_idle > 0 && last_act > 0 && last_act > last_sv && (now - last_act) >= g_svc->auto_save_idle;
                    const bool max_due  = g_svc->auto_save_max  > 0 && last_act > 0 && last_act > last_sv && (now - last_sv)  >= g_svc->auto_save_max;
                    if (!idle_due && !max_due) continue;
                    std::unique_lock<std::mutex> lock(g_svc->mu, std::try_to_lock);
                    if (!lock.owns_lock() || g_stopping) continue;
                    g_svc->auto_save_cache(idle_due ? "idle" : "periodic");
                }
            }).detach();
        }
    }
    signal(SIGPIPE, SIG_IGN);
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) { std::fprintf(stderr, "bad host %s\n", host.c_str()); return 1; }
    if (::bind(srv, (sockaddr*) &addr, sizeof addr) != 0 || ::listen(srv, 64) != 0) { std::perror("bind/listen"); return 1; }
    char as_info[96] = "";
    if (g_cache_on && (svc->auto_save_idle > 0 || svc->auto_save_max > 0))
        std::snprintf(as_info, sizeof as_info, ", auto-save idle %.0fs/max %.0fs", svc->auto_save_idle, svc->auto_save_max);
    std::fprintf(stderr, "[duet-server] %s ready on http://%s:%d (pack %s, ctx %d, batch %d, %d checkpoints, %d MiB parking, speculative %s%s)\n",
                 name.c_str(), host.c_str(), port, pack.substr(pack.find_last_of('/') + 1).c_str(), ctx, batch, ckpts, park_mb, svc->spec_on ? "on" : "off", as_info);
    for (;;) {
        const int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;
        set_client_timeouts(fd, 15);
        std::thread(handle_conn, fd).detach();
    }
}
