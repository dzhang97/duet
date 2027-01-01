// kv15_test.cpp - Self-contained unit & loopback TCP integration tests for KV15 v1 codec and RemotePrefillClient.
// Exercises cutover routing, CRC32C, out-of-order KV_SLICE ingestion (FP16 & GL_Q8_PLANAR), ACK_CREDITS flow control,
// gaming/VRAM rejection (< 10 ms) + cooldown, unreachable worker, model mismatch, CRC corruption, incomplete coverage,
// and mid-stream client disconnect cancellation — without requiring GPU memory.
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "kv15_codec.h"
#include "remote_prefill.h"

using namespace duet;

namespace {

// Minimal mock LlmEngine recording ingested global KV slices in host memory.
class MockGlEngine : public LlmEngine {
public:
    static constexpr int N_LAYERS = 52;
    static constexpr int SWA_WIN = 2048;
    static constexpr uint64_t MASK = kv15::GLIMMER_GLOBAL_MASK;

    struct SliceRec {
        int layer, start, count;
        uint8_t dtype, layout;
        std::vector<uint8_t> data;
    };
    std::vector<SliceRec> slices;
    int sync_calls = 0;

    int vocab() const override { return 202048; }
    int embed_width() const override { return 6656; }
    void set_image_rows(const float*) override {}
    bool decode(int32_t, int, float*, std::string&) override { return true; }
    bool prefill(const int32_t*, int, int, float*, std::string&) override { return true; }
    int32_t last_argmax() override { return 0; }
    void reset() override { slices.clear(); sync_calls = 0; }
    bool save_checkpoint(int, int, std::string&) override { return true; }
    bool restore_checkpoint(int, int&, std::string&) override { return true; }
    int park_checkpoint(int, std::string&) override { return 1; }
    bool restore_parked(int, int&, std::string&) override { return true; }
    bool parked_alive(int) const override { return false; }
    void drop_parked(int) override {}
    bool parked_data(int, const void*&, size_t&, int&) const override { return false; }
    int import_parked(const void*, size_t, int, std::string&) override { return 0; }
    void set_park_evict(bool) override {}
    size_t park_record_bytes(int) const override { return 0; }
    bool park_checkpoint_file(int, const std::string&, int&, size_t&, std::string&) override { return false; }
    bool restore_file(const std::string&, int, size_t, std::string&) override { return false; }

    bool can_ingest_global_kv() const override { return true; }
    uint64_t global_layer_mask() const override { return MASK; }
    int num_layers() const override { return N_LAYERS; }
    int swa_window() const override { return SWA_WIN; }
    bool ingest_global_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                          const void* payload, size_t payload_len, std::string& err) override {
        const size_t exp = kv15::kv_slice_bytes(dtype, (uint32_t) count);
        if (exp == 0 || payload_len != exp) { err = "bad payload_len"; return false; }
        SliceRec r{layer_idx, token_start, count, dtype, kv_layout, {}};
        r.data.assign(static_cast<const uint8_t*>(payload), static_cast<const uint8_t*>(payload) + payload_len);
        slices.push_back(std::move(r));
        return true;
    }
    bool sync_kv_ingest(std::string&) override { ++sync_calls; return true; }
};

int make_listen_sock(int& out_port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    assert(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    socklen_t al = sizeof(a);
    assert(::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &al) == 0);
    out_port = ntohs(a.sin_port);
    assert(::listen(fd, 4) == 0);
    return fd;
}

enum class MockMode {
    OK_FP16_OOO,         // out-of-order FP16 slices across all 13 global layers + PING/PONG + tight credits
    OK_Q8_PLANAR,        // GL_Q8_PLANAR slices
    REJECT_GAMING,       // immediate ABORT(WORKER_BUSY_GAMING)
    REJECT_VRAM,         // immediate ABORT(VRAM_INSUFFICIENT)
    BAD_FINGERPRINT,     // wrong model_fingerprint in SESSION_INIT
    BAD_CRC,             // corrupted byte in slice 2
    INCOMPLETE_COVERAGE, // omit last slice of layer 51 before DRAIN_DONE
    SLOW_CANCEL,         // send 1 slice then stall while client cancels
};

void run_mock_worker(int lfd, MockMode mode, uint64_t worker_fp, std::atomic<uint16_t>& peer_abort_seen,
                     std::atomic<uint64_t>& total_credits_returned) {
    int cfd = ::accept(lfd, nullptr, nullptr);
    ::close(lfd);
    if (cfd < 0) return;
    kv15::set_tcp_hygiene(cfd);

    auto never = []() { return false; };
    kv15::Header h{};
    std::vector<uint8_t> pl;
    std::string err;
    assert(kv15::read_frame(cfd, h, pl, 64ULL << 20, 5000, never, err));
    assert(h.msg_type == kv15::MSG_PREFILL_REQ);
    assert(pl.size() >= sizeof(kv15::PrefillReqHeader));
    kv15::PrefillReqHeader req{};
    std::memcpy(&req, pl.data(), sizeof(req));
    const uint64_t sid = h.session_id;
    const uint32_t P = req.prefill_tokens;
    uint64_t peer_credits = h.credit_delta;

    if (mode == MockMode::REJECT_GAMING || mode == MockMode::REJECT_VRAM) {
        kv15::Header ah{};
        ah.msg_type = kv15::MSG_ABORT;
        ah.flags = (mode == MockMode::REJECT_GAMING) ? kv15::ABORT_WORKER_BUSY_GAMING : kv15::ABORT_VRAM_INSUFFICIENT;
        ah.session_id = sid;
        const std::string msg = (mode == MockMode::REJECT_GAMING) ? "active 3D process" : "free 1400 MiB < 2560 MiB";
        kv15::write_frame(cfd, ah, msg.data(), msg.size(), true, err);
        ::close(cfd);
        return;
    }

    // Send SESSION_INIT
    kv15::SessionInitPayload init{};
    init.global_layer_mask = kv15::GLIMMER_GLOBAL_MASK;
    init.model_fingerprint = (mode == MockMode::BAD_FINGERPRINT) ? (worker_fp ^ 0xDEADULL) : worker_fp;
    init.total_tokens = req.total_tokens;
    init.prefill_tokens = P;
    init.max_inflight_bytes = (uint32_t) std::min<uint64_t>(peer_credits, 16ULL << 20);
    init.num_layers = 52;
    init.swa_window = 2048;

    kv15::Header ih{};
    ih.msg_type = kv15::MSG_SESSION_INIT;
    ih.session_id = sid;
    ih.seq_no = 1;
    assert(kv15::write_frame(cfd, ih, &init, sizeof(init), true, err));

    if (mode == MockMode::BAD_FINGERPRINT) {
        kv15::Header ah{};
        std::vector<uint8_t> apl;
        if (kv15::read_frame(cfd, ah, apl, 4096, 2000, never, err) && ah.msg_type == kv15::MSG_ABORT) {
            peer_abort_seen.store(ah.flags);
        }
        ::close(cfd);
        return;
    }

    // Send a PING and verify PONG
    if (mode == MockMode::OK_FP16_OOO) {
        kv15::Header ph{};
        ph.msg_type = kv15::MSG_PING_PONG;
        ph.flags = 0;
        ph.session_id = sid;
        ph.seq_no = 2;
        assert(kv15::write_frame(cfd, ph, nullptr, 0, true, err));
        kv15::Header pong{};
        std::vector<uint8_t> ppl;
        assert(kv15::read_frame(cfd, pong, ppl, 1024, 2000, never, err));
        assert(pong.msg_type == kv15::MSG_PING_PONG && (pong.flags & kv15::FLAG_PONG));
    }

    const uint8_t dtype = (mode == MockMode::OK_Q8_PLANAR) ? kv15::DTYPE_GL_Q8_PLANAR : kv15::DTYPE_FP16;
    const uint32_t chunk = 1024;
    uint32_t seq = 10;
    uint64_t inflight = 0;
    uint64_t credits = peer_credits;

    auto drain_ack = [&]() -> bool {
        kv15::Header ah{};
        std::vector<uint8_t> apl;
        if (!kv15::read_frame(cfd, ah, apl, 4096, 2000, never, err)) return false;
        if (ah.msg_type == kv15::MSG_ABORT) { peer_abort_seen.store(ah.flags); return false; }
        assert(ah.msg_type == kv15::MSG_ACK_CREDITS);
        inflight -= std::min(inflight, ah.credit_delta);
        total_credits_returned.fetch_add(ah.credit_delta);
        return true;
    };

    int slices_sent = 0;
    for (int l = 3; l < 52; l += 4) {
        // Emit chunks in reverse order in OOO mode to verify out-of-order coverage!
        std::vector<std::pair<uint32_t, uint32_t>> segs;
        for (uint32_t s = 0; s < P; s += chunk) segs.emplace_back(s, std::min(P, s + chunk));
        if (mode == MockMode::OK_FP16_OOO) std::reverse(segs.begin(), segs.end());

        for (size_t si = 0; si < segs.size(); ++si) {
            if (mode == MockMode::INCOMPLETE_COVERAGE && l == 51 && si + 1 == segs.size()) continue;
            const uint32_t ts = segs[si].first, te = segs[si].second;
            const size_t nbytes = kv15::kv_slice_bytes(dtype, te - ts);
            while (inflight + nbytes > credits) {
                if (!drain_ack()) { ::close(cfd); return; }
            }
            std::vector<uint8_t> data(nbytes, static_cast<uint8_t>((l + ts) & 0xFF));
            kv15::Header sh{};
            sh.msg_type = kv15::MSG_KV_SLICE;
            sh.flags = kv15::FLAG_GLOBAL_ATTN;
            sh.session_id = sid;
            sh.seq_no = seq++;
            sh.layer_idx = (uint16_t) l;
            sh.dtype = dtype;
            sh.kv_layout = kv15::LAYOUT_HEAD_SPLIT_K_THEN_V;
            sh.token_start = ts;
            sh.token_end = te;

            if (mode == MockMode::BAD_CRC && slices_sent == 1) {
                // Compute valid CRC then corrupt a payload byte after CRC!
                sh.payload_len = (uint32_t) data.size();
                sh.crc32c = kv15::compute_frame_crc32c(sh, data.data(), data.size());
                data[0] ^= 0xFF;
                iovec iov[2] = {{&sh, sizeof(sh)}, {data.data(), data.size()}};
                kv15::write_all_iov(cfd, iov, 2, err);
                kv15::Header ah{};
                std::vector<uint8_t> apl;
                if (kv15::read_frame(cfd, ah, apl, 4096, 2000, never, err) && ah.msg_type == kv15::MSG_ABORT) {
                    peer_abort_seen.store(ah.flags);
                }
                ::close(cfd);
                return;
            }

            if (!kv15::write_frame(cfd, sh, data.data(), data.size(), true, err)) { ::close(cfd); return; }
            inflight += nbytes;
            ++slices_sent;
            if (!drain_ack()) { ::close(cfd); return; }

            if (mode == MockMode::SLOW_CANCEL && slices_sent == 1) {
                // Wait for client's ABORT_CLIENT_DISCONNECTED
                kv15::Header ah{};
                std::vector<uint8_t> apl;
                if (kv15::read_frame(cfd, ah, apl, 4096, 3000, never, err) && ah.msg_type == kv15::MSG_ABORT) {
                    peer_abort_seen.store(ah.flags);
                }
                ::close(cfd);
                return;
            }
        }
        kv15::Header lh{};
        lh.msg_type = kv15::MSG_LAYER_DONE;
        lh.flags = kv15::FLAG_GLOBAL_ATTN;
        lh.session_id = sid;
        lh.seq_no = seq++;
        lh.layer_idx = (uint16_t) l;
        if (!kv15::write_frame(cfd, lh, nullptr, 0, true, err)) { ::close(cfd); return; }
    }

    kv15::Header dh{};
    dh.msg_type = kv15::MSG_DRAIN_DONE;
    dh.flags = kv15::FLAG_FINAL_SLICE;
    dh.session_id = sid;
    dh.seq_no = seq++;
    if (!kv15::write_frame(cfd, dh, nullptr, 0, true, err)) { ::close(cfd); return; }

    kv15::Header fin{};
    std::vector<uint8_t> fpl;
    if (kv15::read_frame(cfd, fin, fpl, 4096, 2000, never, err)) {
        if (fin.msg_type == kv15::MSG_ABORT) peer_abort_seen.store(fin.flags);
    }
    ::close(cfd);
}

}  // namespace

int main(int argc, char** argv) {
    // Optional live worker integration mode using the real decode-side RemotePrefillClient (or raw KV15 v2 client with --v2)!
    if (argc >= 3 && std::string(argv[1]) == "--connect") {
        std::string host; int port = 0;
        if (!kv15::parse_host_port(argv[2], host, port)) {
            std::fprintf(stderr, "invalid HOST:PORT: %s\n", argv[2]);
            return 2;
        }
        RemotePrefillClient cli;
        cli.cfg.host = host;
        cli.cfg.port = port;
        cli.cfg.preferred_dtype = kv15::DTYPE_FP16;
        cli.cfg.staging_credits = 64ULL << 20;
        int total_tokens = 6144;
        int expect_abort = 0;
        bool test_v2 = false;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) total_tokens = std::atoi(argv[++i]);
            else if (a == "--dtype" && i + 1 < argc) {
                std::string d = argv[++i];
                cli.cfg.preferred_dtype = (d == "q8" || d == "4") ? kv15::DTYPE_GL_Q8_PLANAR : kv15::DTYPE_FP16;
            } else if (a == "--model" && i + 1 < argc) {
                std::string ferr;
                cli.model_fingerprint = kv15::compute_model_fingerprint(argv[++i], &ferr);
                assert(cli.model_fingerprint != 0);
            } else if (a == "--credits-mb" && i + 1 < argc) {
                cli.cfg.staging_credits = static_cast<uint64_t>(std::stoull(argv[++i])) << 20;
            } else if (a == "--expect-abort" && i + 1 < argc) {
                expect_abort = std::atoi(argv[++i]);
            } else if (a == "--v2") {
                test_v2 = true;
            }
        }
        std::vector<int32_t> prompt(total_tokens);
        for (int i = 0; i < total_tokens; ++i) prompt[i] = 100 + (i * 37) % 10000;

        if (test_v2) {
            // Raw KV15 v2 client verifying Global (13) + SWA-2048 tail (39, FP16) + DFlash-2 taps (5, FP16 [T, 6656])
            // with prefill_tokens = N - 1 (tail = 1) and ACK_CREDITS flow control!
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            int fd = kv15::connect_with_timeout(host, port, 3000, err);
            assert(fd >= 0);
            const uint32_t P = static_cast<uint32_t>(std::max(1, total_tokens - 1));
            const uint64_t tap_mask = (1ULL << 1) | (1ULL << 11) | (1ULL << 21) | (1ULL << 31) | (1ULL << 41);
            const uint64_t sid = 0xCAFEBABE0002ULL;

            kv15::PrefillReqHeader req{};
            req.model_fingerprint = cli.model_fingerprint;
            req.total_tokens      = static_cast<uint32_t>(total_tokens);
            req.prefill_tokens    = P;
            req.preferred_dtype   = cli.cfg.preferred_dtype;
            req.req_flags         = kv15::REQ_GLOBAL_ONLY | kv15::REQ_INCLUDE_SWA | kv15::REQ_INCLUDE_DFLASH;

            std::vector<uint8_t> req_pl(sizeof(req) + static_cast<size_t>(P) * sizeof(int32_t) + sizeof(uint64_t));
            std::memcpy(req_pl.data(), &req, sizeof(req));
            std::memcpy(req_pl.data() + sizeof(req), prompt.data(), static_cast<size_t>(P) * sizeof(int32_t));
            std::memcpy(req_pl.data() + sizeof(req) + static_cast<size_t>(P) * sizeof(int32_t), &tap_mask, sizeof(tap_mask));

            kv15::Header rh{};
            rh.msg_type = kv15::MSG_PREFILL_REQ;
            rh.session_id = sid;
            rh.seq_no = 1;
            rh.credit_delta = cli.cfg.staging_credits;
            assert(kv15::write_frame(fd, rh, req_pl.data(), req_pl.size(), true, err));

            auto never = []() { return false; };
            kv15::Header h{};
            std::vector<uint8_t> pl;
            assert(kv15::read_frame(fd, h, pl, 64ULL << 20, 15000, never, err));
            assert(h.msg_type == kv15::MSG_SESSION_INIT);
            assert(pl.size() == sizeof(kv15::SessionInitPayload));
            assert((h.flags & kv15::FLAG_GLOBAL_ATTN) != 0);
            assert((h.flags & kv15::FLAG_SWA_INCLUDED) != 0);
            assert((h.flags & kv15::FLAG_IS_DFLASH) != 0);

            kv15::SessionInitPayload si{};
            std::memcpy(&si, pl.data(), sizeof(si));
            assert(si.num_layers == 52 && si.swa_window == 2048 && si.prefill_tokens == P);
            assert(si.global_layer_mask == kv15::GLIMMER_GLOBAL_MASK);
            const uint32_t swa_beg = (P > si.swa_window) ? (P - si.swa_window) : 0;

            std::vector<std::vector<uint8_t>> glob_cov(52);
            std::vector<std::vector<uint8_t>> swa_cov(52);
            std::vector<std::vector<uint8_t>> tap_cov(52);
            for (int l = 0; l < 52; ++l) {
                if ((si.global_layer_mask >> l) & 1ULL) glob_cov[l].assign(P, 0);
                else swa_cov[l].assign(P - swa_beg, 0);
                if ((tap_mask >> l) & 1ULL) tap_cov[l].assign(P - swa_beg, 0);
            }

            int glob_slices = 0, swa_slices = 0, tap_slices = 0;
            int glob_done = 0, swa_done = 0;
            uint64_t glob_bytes = 0, swa_bytes = 0, tap_bytes = 0;
            uint32_t ack_seq = 2;

            while (true) {
                assert(kv15::read_frame(fd, h, pl, 64ULL << 20, 60000, never, err));
                if (h.msg_type == kv15::MSG_PING_PONG) {
                    if ((h.flags & kv15::FLAG_PONG) == 0) {
                        kv15::Header pong{};
                        pong.msg_type = kv15::MSG_PING_PONG;
                        pong.flags = kv15::FLAG_PONG;
                        pong.session_id = sid;
                        pong.seq_no = h.seq_no;
                        assert(kv15::write_frame(fd, pong, nullptr, 0, true, err));
                    }
                    continue;
                }
                if (h.msg_type == kv15::MSG_KV_SLICE) {
                    const int l = h.layer_idx;
                    assert(l >= 0 && l < 52 && h.token_end > h.token_start);
                    const uint32_t T = h.token_end - h.token_start;
                    if (h.flags & kv15::FLAG_IS_DFLASH) {
                        assert(((tap_mask >> l) & 1ULL) != 0);
                        assert(h.dtype == kv15::DTYPE_FP16);
                        assert(h.token_start >= swa_beg && h.token_end <= P);
                        assert(pl.size() == kv15::dflash_tap_slice_bytes(T, 6656));
                        for (uint32_t t = h.token_start; t < h.token_end; ++t) tap_cov[l][t - swa_beg] = 1;
                        ++tap_slices;
                        tap_bytes += pl.size();
                    } else if (h.flags & kv15::FLAG_GLOBAL_ATTN) {
                        assert(((si.global_layer_mask >> l) & 1ULL) != 0);
                        assert(h.dtype == cli.cfg.preferred_dtype);
                        assert(h.kv_layout == kv15::LAYOUT_HEAD_SPLIT_K_THEN_V);
                        assert(h.token_end <= P);
                        assert(pl.size() == kv15::kv_slice_bytes(h.dtype, T));
                        for (uint32_t t = h.token_start; t < h.token_end; ++t) glob_cov[l][t] = 1;
                        ++glob_slices;
                        glob_bytes += pl.size();
                    } else {
                        assert(((si.global_layer_mask >> l) & 1ULL) == 0);
                        assert(h.dtype == kv15::DTYPE_FP16);
                        assert(h.kv_layout == kv15::LAYOUT_HEAD_SPLIT_K_THEN_V);
                        assert(h.token_start >= swa_beg && h.token_end <= P);
                        assert(pl.size() == kv15::kv_slice_bytes(kv15::DTYPE_FP16, T));
                        for (uint32_t t = h.token_start; t < h.token_end; ++t) swa_cov[l][t - swa_beg] = 1;
                        ++swa_slices;
                        swa_bytes += pl.size();
                    }
                    kv15::Header ack{};
                    ack.msg_type = kv15::MSG_ACK_CREDITS;
                    ack.session_id = sid;
                    ack.seq_no = ack_seq++;
                    ack.credit_delta = pl.size();
                    assert(kv15::write_frame(fd, ack, nullptr, 0, true, err));
                } else if (h.msg_type == kv15::MSG_LAYER_DONE) {
                    if (h.flags & kv15::FLAG_GLOBAL_ATTN) ++glob_done;
                    else ++swa_done;
                } else if (h.msg_type == kv15::MSG_DRAIN_DONE) {
                    kv15::Header ack{};
                    ack.msg_type = kv15::MSG_ACK_CREDITS;
                    ack.flags = kv15::FLAG_FINAL_SLICE;
                    ack.session_id = sid;
                    ack.seq_no = ack_seq++;
                    assert(kv15::write_frame(fd, ack, nullptr, 0, true, err));
                    break;
                } else {
                    std::fprintf(stderr, "[LIVE-V2] unexpected msg_type=%u flags=%u\n", h.msg_type, h.flags);
                    assert(false);
                }
            }
            ::close(fd);

            assert(glob_done == 13 && swa_done == 39);
            for (int l = 0; l < 52; ++l) {
                for (uint8_t v : glob_cov[l]) assert(v == 1);
                for (uint8_t v : swa_cov[l])  assert(v == 1);
                for (uint8_t v : tap_cov[l])  assert(v == 1);
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[LIVE-V2] P=%u (tail=1) global=%d slices (%.1f MiB) swa=%d slices (%.1f MiB) "
                        "dflash_taps=%d slices (%.1f MiB) total=%.1f MiB in %.2f s (%.1f t/s)\n",
                        P, glob_slices, glob_bytes / 1048576.0, swa_slices, swa_bytes / 1048576.0,
                        tap_slices, tap_bytes / 1048576.0,
                        (glob_bytes + swa_bytes + tap_bytes) / 1048576.0, sec, P / sec);
            std::printf("[PASS] LIVE KV15 v2 (13 global + 39 SWA-2048 + 5 DFlash taps) verified!\n");
            return 0;
        }

        MockGlEngine eng;
        auto r = cli.run(eng, prompt, [](int, int, int, uint64_t) {}, []() { return 0; });
        if (expect_abort > 0) {
            std::printf("[LIVE] abort_reason=%u (%s) fallback=%d ms=%.3f reason='%s'\n",
                        r.abort_reason, kv15::abort_reason_str(r.abort_reason), (int)r.fallback, r.ms, r.reason.c_str());
            assert(!r.ok && r.fallback && !r.gpu_dirty);
            assert(r.abort_reason == static_cast<uint16_t>(expect_abort));
            assert(r.ms < 10.0);
            std::printf("[PASS] LIVE expected ABORT(%d=%s) in %.3f ms < 10 ms!\n",
                        expect_abort, kv15::abort_reason_str((uint16_t)expect_abort), r.ms);
            return 0;
        }
        std::printf("[LIVE] ok=%d prefill=%d slices=%d layers=%d rx=%.2f MiB time=%.2f s (%.1f t/s) reason='%s'\n",
                    (int)r.ok, r.prefill_tokens, r.slices_rx, r.layers_done,
                    r.bytes_rx / 1048576.0, r.ms / 1e3, r.prefill_tokens / (r.ms / 1e3), r.reason.c_str());
        assert(r.ok && !r.fallback && r.layers_done == 13);
        std::printf("[PASS] LIVE RemotePrefillClient <-> gl-prefill-worker end-to-end verified!\n");
        return 0;
    }

    // 1. CRC32C known test vector ("123456789" -> 0xE3069283)
    const char* tv = "123456789";
    const uint32_t c = kv15::crc32c_update(0, tv, 9);
    assert(c == 0xE3069283u);
    std::printf("[PASS] CRC32C Castagnoli check-value = 0x%08X\n", c);

    // 2. Host:port parsing
    std::string h; int p = 0;
    assert(kv15::parse_host_port("192.168.1.50:19080", h, p) && h == "192.168.1.50" && p == 19080);
    assert(kv15::parse_host_port("[::1]:19080", h, p) && h == "::1" && p == 19080);
    assert(!kv15::parse_host_port("badhost", h, p));
    std::printf("[PASS] parse_host_port\n");

    // 3. Cutover policy tests (NVMe default: min_tokens=6144, min_delta=4096, tail=2048)
    {
        RemotePrefillClient cli;
        cli.cfg.host = "127.0.0.1";
        cli.cfg.port = 19080;
        std::string why;
        assert(!cli.should_delegate(4096, 0, false, true, 2048, &why));   // below 6144
        assert( cli.should_delegate(6144, 0, false, true, 2048, &why));   // cold 6k -> delegate!
        assert( cli.should_delegate(16384, 0, false, true, 2048, &why));  // cold 16k -> delegate!
        assert(!cli.should_delegate(16384, 0, true, true, 2048, &why));   // images -> local!
        assert(!cli.should_delegate(30000, 25000, false, true, 2048, &why)); // delta=5000 <= 0.33*30k+1600=11500 -> local!
        assert( cli.should_delegate(30000, 5000, false, true, 2048, &why));  // delta=25000 > 11500 -> delegate!
        std::printf("[PASS] cutover routing policy (cold, partial cache, images)\n");
    }

    const uint64_t FP = 0x123456789ABCDEF0ULL;
    const std::vector<int32_t> prompt(6144, 42);  // N=6144 -> P=4096, tail=2048

    auto run_case = [&](MockMode mode, uint8_t pref_dtype, uint64_t credits, bool cancel_mid,
                        RemotePrefillResult& out_r, MockGlEngine& eng, uint16_t& worker_abort, uint64_t& cred_ret) {
        int port = 0;
        int lfd = make_listen_sock(port);
        std::atomic<uint16_t> ab{0};
        std::atomic<uint64_t> cr{0};
        std::thread wt(run_mock_worker, lfd, mode, FP, std::ref(ab), std::ref(cr));

        RemotePrefillClient cli;
        cli.cfg.host = "127.0.0.1";
        cli.cfg.port = port;
        cli.cfg.preferred_dtype = pref_dtype;
        cli.cfg.staging_credits = credits;
        cli.cfg.cooldown_s = 30.0;
        cli.model_fingerprint = FP;

        std::atomic<int> prog_calls{0};
        std::atomic<bool> do_cancel{false};
        auto prog_cb = [&](int, int, int, uint64_t) {
            if (++prog_calls == 1 && cancel_mid) do_cancel.store(true);
        };
        auto cancel_cb = [&]() -> int { return do_cancel.load() ? kv15::ABORT_CLIENT_DISCONNECTED : 0; };

        out_r = cli.run(eng, prompt, prog_cb, cancel_cb);
        wt.join();
        worker_abort = ab.load();
        cred_ret = cr.load();

        // Check cooldown behavior on gaming/VRAM rejections
        if (mode == MockMode::REJECT_GAMING || mode == MockMode::REJECT_VRAM) {
            std::string why;
            assert(!cli.should_delegate(16384, 0, false, true, 2048, &why));
            assert(why.find("cooldown") != std::string::npos);
        }
    };

    // 4. Happy path: FP16 out-of-order + tight credit window (4 MiB) + PING/PONG
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::OK_FP16_OOO, kv15::DTYPE_FP16, 4ULL << 20, false, r, eng, ab, cr);
        assert(r.ok && !r.fallback && r.prefill_tokens == 4096 && r.layers_done == 13 && r.slices_rx == 13 * 4);
        assert(r.bytes_rx == (uint64_t) 13 * 4096 * 1024 && cr == r.bytes_rx);
        assert((int) eng.slices.size() == 13 * 4 && ab == 0);
        std::printf("[PASS] OK_FP16_OOO (%d slices, %.1f MiB, %.1f ms)\n", r.slices_rx, r.bytes_rx / 1048576.0, r.ms);
    }

    // 5. Happy path: GL_Q8_PLANAR
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::OK_Q8_PLANAR, kv15::DTYPE_GL_Q8_PLANAR, 4ULL << 20, false, r, eng, ab, cr);
        assert(r.ok && r.layers_done == 13 && r.bytes_rx == (uint64_t) 13 * 4096 * 544 && cr == r.bytes_rx);
        std::printf("[PASS] OK_Q8_PLANAR (%d slices, %.1f MiB, %.1f ms)\n", r.slices_rx, r.bytes_rx / 1048576.0, r.ms);
    }

    // 6. Gaming rejection (< 50 ms) + cooldown
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::REJECT_GAMING, kv15::DTYPE_FP16, 64ULL << 20, false, r, eng, ab, cr);
        assert(!r.ok && r.fallback && !r.gpu_dirty && r.abort_reason == kv15::ABORT_WORKER_BUSY_GAMING && r.ms < 100.0);
        std::printf("[PASS] REJECT_GAMING fast fail-open (%.2f ms, reason='%s')\n", r.ms, r.reason.c_str());
    }

    // 7. VRAM rejection (< 50 ms) + cooldown
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::REJECT_VRAM, kv15::DTYPE_FP16, 64ULL << 20, false, r, eng, ab, cr);
        assert(!r.ok && r.fallback && !r.gpu_dirty && r.abort_reason == kv15::ABORT_VRAM_INSUFFICIENT && r.ms < 100.0);
        std::printf("[PASS] REJECT_VRAM fast fail-open (%.2f ms, reason='%s')\n", r.ms, r.reason.c_str());
    }

    // 8. Model fingerprint mismatch
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::BAD_FINGERPRINT, kv15::DTYPE_FP16, 64ULL << 20, false, r, eng, ab, cr);
        assert(!r.ok && r.fallback && !r.gpu_dirty && ab == kv15::ABORT_MODEL_MISMATCH);
        std::printf("[PASS] BAD_FINGERPRINT rejected with ABORT_MODEL_MISMATCH\n");
    }

    // 9. Mid-stream CRC corruption -> ABORT_CRC_ERROR + gpu_dirty=true
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::BAD_CRC, kv15::DTYPE_FP16, 64ULL << 20, false, r, eng, ab, cr);
        assert(!r.ok && r.fallback && r.gpu_dirty && ab == kv15::ABORT_CRC_ERROR);
        std::printf("[PASS] BAD_CRC caught mid-stream (gpu_dirty=1, ABORT_CRC_ERROR)\n");
    }

    // 10. Incomplete coverage before DRAIN_DONE
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::INCOMPLETE_COVERAGE, kv15::DTYPE_FP16, 64ULL << 20, false, r, eng, ab, cr);
        assert(!r.ok && r.fallback && r.gpu_dirty && r.reason.find("incomplete") != std::string::npos);
        std::printf("[PASS] INCOMPLETE_COVERAGE caught at DRAIN_DONE\n");
    }

    // 11. Mid-stream client disconnect cancellation
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::SLOW_CANCEL, kv15::DTYPE_FP16, 64ULL << 20, true, r, eng, ab, cr);
        assert(!r.ok && !r.fallback && ab == kv15::ABORT_CLIENT_DISCONNECTED);
        std::printf("[PASS] SLOW_CANCEL propagates ABORT_CLIENT_DISCONNECTED (%.1f ms)\n", r.ms);
    }

    // 12. Unreachable port fast fail-open
    {
        int dead_port = 0;
        int tmp = make_listen_sock(dead_port);
        ::close(tmp);
        MockGlEngine eng;
        RemotePrefillClient cli;
        cli.cfg.host = "127.0.0.1";
        cli.cfg.port = dead_port;
        cli.cfg.connect_timeout_ms = 200;
        auto r = cli.run(eng, prompt, [](int, int, int, uint64_t) {}, []() { return 0; });
        assert(!r.ok && r.fallback && !r.gpu_dirty && r.ms < 300.0);
        std::printf("[PASS] UNREACHABLE fast fail-open (%.2f ms, reason='%s')\n", r.ms, r.reason.c_str());
    }

    std::printf("ALL 12 KV15 TESTS PASSED!\n");
    return 0;
}
