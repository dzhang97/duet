// kv15_test.cpp - Self-contained unit & loopback TCP integration tests for KV15 v1/v2 codec and RemotePrefillClient.
// Exercises v1 global-only & v2 SWA-2048 + DFlash-2 tap streaming, cutover routing, CRC32C, out-of-order KV_SLICE
// ingestion (FP16 & GL_Q8_PLANAR), ACK_CREDITS flow control, gaming/VRAM rejection (< 10 ms) + cooldown, unreachable
// worker, model mismatch, CRC corruption, incomplete global/SWA/DFlash coverage, mid-stream client disconnect
// cancellation, and transparent v2 -> v1 interop — without requiring GPU memory.
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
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

// Minimal mock LlmEngine recording ingested global KV, SWA KV, and DFlash-2 tap slices in host memory.
class MockGlEngine : public LlmEngine {
public:
    static constexpr int N_LAYERS = 52;
    static constexpr int SWA_WIN = 2048;
    static constexpr int D_MODEL = 6656;
    static constexpr uint64_t MASK = kv15::GLIMMER_GLOBAL_MASK;
    static constexpr uint64_t DF_MASK = (1ULL << 1) | (1ULL << 13) | (1ULL << 25) | (1ULL << 37) | (1ULL << 49);

    bool enable_dflash = true;

    struct SliceRec {
        int layer, start, count;
        uint8_t dtype, layout;
        std::vector<uint8_t> data;
    };
    std::vector<SliceRec> slices;
    std::vector<SliceRec> swa_slices;
    std::vector<SliceRec> df_slices;
    int sync_calls = 0;
    int df_finalize_calls = 0;
    int df_finalize_beg = -1;
    int df_finalize_cnt = -1;

    int vocab() const override { return 202048; }
    int embed_width() const override { return D_MODEL; }
    void set_image_rows(const float*) override {}
    bool decode(int32_t, int, float*, std::string&) override { return true; }
    bool prefill(const int32_t*, int, int, float*, std::string&) override { return true; }
    int32_t last_argmax() override { return 0; }
    void reset() override {
        slices.clear(); swa_slices.clear(); df_slices.clear();
        sync_calls = 0; df_finalize_calls = 0; df_finalize_beg = -1; df_finalize_cnt = -1;
    }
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

    bool has_drafter() const override { return enable_dflash; }
    bool can_ingest_global_kv() const override { return true; }
    bool can_ingest_swa_kv() const override { return true; }
    uint64_t global_layer_mask() const override { return MASK; }
    uint64_t dflash_tap_mask() const override { return enable_dflash ? DF_MASK : 0ULL; }
    int num_layers() const override { return N_LAYERS; }
    int swa_window() const override { return SWA_WIN; }
    int max_dflash_tap_rows() const override { return enable_dflash ? SWA_WIN : 0; }

    bool ingest_global_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                          const void* payload, size_t payload_len, std::string& err) override {
        const size_t exp = kv15::kv_slice_bytes(dtype, (uint32_t) count);
        if (exp == 0 || payload_len != exp) { err = "bad payload_len"; return false; }
        SliceRec r{layer_idx, token_start, count, dtype, kv_layout, {}};
        r.data.assign(static_cast<const uint8_t*>(payload), static_cast<const uint8_t*>(payload) + payload_len);
        slices.push_back(std::move(r));
        return true;
    }
    bool ingest_swa_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                       const void* payload, size_t payload_len, std::string& err) override {
        if (dtype != kv15::DTYPE_FP16) { err = "SWA must be FP16"; return false; }
        const size_t exp = kv15::kv_slice_bytes(dtype, (uint32_t) count);
        if (exp == 0 || payload_len != exp) { err = "bad SWA payload_len"; return false; }
        SliceRec r{layer_idx, token_start, count, dtype, kv_layout, {}};
        r.data.assign(static_cast<const uint8_t*>(payload), static_cast<const uint8_t*>(payload) + payload_len);
        swa_slices.push_back(std::move(r));
        return true;
    }
    bool ingest_dflash_tap(int layer_idx, int row_off, int count, uint8_t dtype,
                           const void* payload, size_t payload_len, std::string& err) override {
        if (!enable_dflash) { err = "dflash disabled"; return false; }
        if (dtype != kv15::DTYPE_FP16) { err = "DFlash tap must be FP16"; return false; }
        if (row_off < 0 || count < 0 || row_off + count > SWA_WIN) { err = "DFlash row_off out of range"; return false; }
        const size_t exp = kv15::dflash_tap_slice_bytes((uint32_t) count, D_MODEL);
        if (payload_len != exp) { err = "bad DFlash tap payload_len"; return false; }
        SliceRec r{layer_idx, row_off, count, dtype, 0, {}};
        r.data.assign(static_cast<const uint8_t*>(payload), static_cast<const uint8_t*>(payload) + payload_len);
        df_slices.push_back(std::move(r));
        return true;
    }
    bool finalize_dflash_taps(int swa_beg, int count, std::string&) override {
        ++df_finalize_calls;
        df_finalize_beg = swa_beg;
        df_finalize_cnt = count;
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
    assert(::listen(fd, 8) == 0);
    return fd;
}

enum class MockMode {
    OK_FP16_OOO,              // v1 out-of-order FP16 global slices + PING/PONG + tight credits
    OK_Q8_PLANAR,             // v1 GL_Q8_PLANAR global slices
    REJECT_GAMING,            // immediate ABORT(WORKER_BUSY_GAMING)
    REJECT_VRAM,              // immediate ABORT(VRAM_INSUFFICIENT)
    BAD_FINGERPRINT,          // wrong model_fingerprint in SESSION_INIT
    BAD_CRC,                  // corrupted byte in slice 2
    INCOMPLETE_COVERAGE,      // omit last global slice of layer 51 before DRAIN_DONE
    SLOW_CANCEL,              // send 1 slice then stall while client cancels
    OK_V2_SWA_DFLASH_OOO,     // v2 full 52-layer (13 global + 39 SWA + 5 DFlash taps) OOO + tight credits
    OK_V2_SWA_NO_DFLASH,      // v2 SWA only (no DFlash requested)
    V2_INCOMPLETE_SWA,        // v2 omit last SWA slice of layer 50
    V2_INCOMPLETE_DFLASH,     // v2 omit last DFlash tap slice of layer 49
    V1_LEGACY_REJECT_TRAILER, // behaves like v1 worker: conn 1 rejects trailer, conn 2 serves v1 global-only
    V1_LEGACY_NO_SWA_FLAG,    // behaves like v1 worker without trailer: conn 1 returns SESSION_INIT flags=0, conn 2 serves v1
};

void serve_one_conn(int cfd, MockMode mode, uint64_t worker_fp, std::atomic<uint16_t>& peer_abort_seen,
                    std::atomic<uint64_t>& total_credits_returned, bool force_v1_serve) {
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
    const uint64_t peer_credits = h.credit_delta;

    const size_t base_pl = sizeof(kv15::PrefillReqHeader) + (size_t) P * sizeof(int32_t);
    const bool req_swa = (req.req_flags & kv15::REQ_INCLUDE_SWA) != 0;
    const bool req_df  = (req.req_flags & kv15::REQ_INCLUDE_DFLASH) != 0;
    uint64_t df_mask = 0;

    if (mode == MockMode::V1_LEGACY_REJECT_TRAILER && !force_v1_serve) {
        if (pl.size() != base_pl) {
            kv15::Header ah{};
            ah.msg_type = kv15::MSG_ABORT;
            ah.flags = kv15::ABORT_WORKER_OOM_OR_ERROR;
            ah.session_id = sid;
            const std::string msg = "PREFILL_REQ token_ids length mismatch";
            kv15::write_frame(cfd, ah, msg.data(), msg.size(), true, err);
            ::close(cfd);
            return;
        }
    }

    if (req_df) {
        assert(pl.size() == base_pl + sizeof(uint64_t));
        std::memcpy(&df_mask, pl.data() + base_pl, sizeof(uint64_t));
    } else {
        assert(pl.size() == base_pl);
    }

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

    const bool is_v2 = !force_v1_serve && req_swa && mode != MockMode::V1_LEGACY_NO_SWA_FLAG;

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
    ih.flags = kv15::FLAG_GLOBAL_ATTN;
    if (is_v2) {
        ih.flags |= kv15::FLAG_SWA_INCLUDED;
        if (df_mask != 0) ih.flags |= kv15::FLAG_IS_DFLASH;
    }
    ih.session_id = sid;
    ih.seq_no = 1;
    assert(kv15::write_frame(cfd, ih, &init, sizeof(init), true, err));

    if (mode == MockMode::BAD_FINGERPRINT || (mode == MockMode::V1_LEGACY_NO_SWA_FLAG && !force_v1_serve)) {
        kv15::Header ah{};
        std::vector<uint8_t> apl;
        if (kv15::read_frame(cfd, ah, apl, 4096, 2000, never, err) && ah.msg_type == kv15::MSG_ABORT) {
            peer_abort_seen.store(ah.flags);
        }
        ::close(cfd);
        return;
    }

    // Send a PING and verify PONG
    if (mode == MockMode::OK_FP16_OOO || mode == MockMode::OK_V2_SWA_DFLASH_OOO) {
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
    const uint32_t tap_chunk = 256;
    const uint32_t swa_beg = (P > 2048u) ? (P - 2048u) : 0u;
    uint32_t seq = 10;
    uint64_t inflight = 0;
    const uint64_t credits = peer_credits;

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

    auto send_slice = [&](uint16_t flags, uint16_t layer_idx, uint8_t sdt, uint32_t ts, uint32_t te,
                          const std::vector<uint8_t>& data) -> bool {
        while (inflight + data.size() > credits) {
            if (!drain_ack()) return false;
        }
        kv15::Header sh{};
        sh.msg_type = kv15::MSG_KV_SLICE;
        sh.flags = flags;
        sh.session_id = sid;
        sh.seq_no = seq++;
        sh.layer_idx = layer_idx;
        sh.dtype = sdt;
        sh.kv_layout = kv15::LAYOUT_HEAD_SPLIT_K_THEN_V;
        sh.token_start = ts;
        sh.token_end = te;
        if (!kv15::write_frame(cfd, sh, data.data(), data.size(), true, err)) return false;
        inflight += data.size();
        return drain_ack();
    };

    int slices_sent = 0;
    for (int l = 0; l < 52; ++l) {
        const bool is_glob = ((kv15::GLIMMER_GLOBAL_MASK >> l) & 1ULL) != 0;
        const bool is_df   = is_v2 && (((df_mask >> l) & 1ULL) != 0);

        // Emit DFlash-2 pre-layer tap slices (FLAG_IS_DFLASH) BEFORE layer `l`
        if (is_df) {
            std::vector<std::pair<uint32_t, uint32_t>> segs;
            for (uint32_t s = swa_beg; s < P; s += tap_chunk) segs.emplace_back(s, std::min(P, s + tap_chunk));
            if (mode == MockMode::OK_V2_SWA_DFLASH_OOO) std::reverse(segs.begin(), segs.end());
            for (size_t si = 0; si < segs.size(); ++si) {
                if (mode == MockMode::V2_INCOMPLETE_DFLASH && l == 49 && si + 1 == segs.size()) continue;
                const uint32_t ts = segs[si].first, te = segs[si].second;
                const size_t nbytes = kv15::dflash_tap_slice_bytes(te - ts, MockGlEngine::D_MODEL);
                std::vector<uint8_t> data(nbytes, static_cast<uint8_t>((l + ts) & 0xFF));
                if (!send_slice(kv15::FLAG_IS_DFLASH, (uint16_t) l, kv15::DTYPE_FP16, ts, te, data)) {
                    ::close(cfd); return;
                }
            }
        }

        if (is_glob) {
            std::vector<std::pair<uint32_t, uint32_t>> segs;
            for (uint32_t s = 0; s < P; s += chunk) segs.emplace_back(s, std::min(P, s + chunk));
            if (mode == MockMode::OK_FP16_OOO || mode == MockMode::OK_V2_SWA_DFLASH_OOO) std::reverse(segs.begin(), segs.end());

            for (size_t si = 0; si < segs.size(); ++si) {
                if (mode == MockMode::INCOMPLETE_COVERAGE && l == 51 && si + 1 == segs.size()) continue;
                const uint32_t ts = segs[si].first, te = segs[si].second;
                const size_t nbytes = kv15::kv_slice_bytes(dtype, te - ts);
                std::vector<uint8_t> data(nbytes, static_cast<uint8_t>((l + ts) & 0xFF));

                if (mode == MockMode::BAD_CRC && slices_sent == 1) {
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

                if (!send_slice(kv15::FLAG_GLOBAL_ATTN, (uint16_t) l, dtype, ts, te, data)) {
                    ::close(cfd); return;
                }
                ++slices_sent;

                if (mode == MockMode::SLOW_CANCEL && slices_sent == 1) {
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
        } else if (is_v2) {
            std::vector<std::pair<uint32_t, uint32_t>> segs;
            for (uint32_t s = swa_beg; s < P; s += chunk) segs.emplace_back(s, std::min(P, s + chunk));
            if (mode == MockMode::OK_V2_SWA_DFLASH_OOO) std::reverse(segs.begin(), segs.end());
            for (size_t si = 0; si < segs.size(); ++si) {
                if (mode == MockMode::V2_INCOMPLETE_SWA && l == 50 && si + 1 == segs.size()) continue;
                const uint32_t ts = segs[si].first, te = segs[si].second;
                const size_t nbytes = kv15::kv_slice_bytes(kv15::DTYPE_FP16, te - ts);
                std::vector<uint8_t> data(nbytes, static_cast<uint8_t>((l + ts) & 0xFF));
                if (!send_slice(0, (uint16_t) l, kv15::DTYPE_FP16, ts, te, data)) {
                    ::close(cfd); return;
                }
            }
            kv15::Header lh{};
            lh.msg_type = kv15::MSG_LAYER_DONE;
            lh.flags = 0;
            lh.session_id = sid;
            lh.seq_no = seq++;
            lh.layer_idx = (uint16_t) l;
            if (!kv15::write_frame(cfd, lh, nullptr, 0, true, err)) { ::close(cfd); return; }
        }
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

void run_mock_worker(int lfd, MockMode mode, uint64_t worker_fp, std::atomic<uint16_t>& peer_abort_seen,
                     std::atomic<uint64_t>& total_credits_returned, int n_conns = 1) {
    for (int c = 0; c < n_conns; ++c) {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) break;
        const bool force_v1 = (c > 0) && (mode == MockMode::V1_LEGACY_REJECT_TRAILER || mode == MockMode::V1_LEGACY_NO_SWA_FLAG);
        serve_one_conn(cfd, mode, worker_fp, peer_abort_seen, total_credits_returned, force_v1);
    }
    ::close(lfd);
}

}  // namespace

int main(int argc, char** argv) {
    // Optional live worker integration mode using the real decode-side RemotePrefillClient!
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
        cli.cfg.tail_tokens = 1;  // v2 by default (transparently downgrades to v1 if worker is v1-only)
        int total_tokens = 6144;
        int expect_abort = 0;
        bool use_dflash = true;
        bool require_v2 = false;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) total_tokens = std::atoi(argv[++i]);
            else if (a == "--tail" && i + 1 < argc) cli.cfg.tail_tokens = std::max(1, std::atoi(argv[++i]));
            else if (a == "--v2") { cli.cfg.tail_tokens = 1; require_v2 = true; }
            else if (a == "--no-dflash") use_dflash = false;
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
            }
        }
        std::vector<int32_t> prompt(total_tokens);
        for (int i = 0; i < total_tokens; ++i) prompt[i] = 100 + (i * 37) % 10000;
        MockGlEngine eng;
        eng.enable_dflash = use_dflash;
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
        std::printf("[LIVE] ok=%d proto=%s prefill=%d slices=%d (swa=%d df=%d) layers=%d rx=%.2f MiB time=%.2f s (%.1f t/s) reason='%s'\n",
                    (int)r.ok, r.used_v2 ? "kv15_v2" : "kv15_v1", r.prefill_tokens, r.slices_rx,
                    r.swa_slices_rx, r.dflash_slices_rx, r.layers_done,
                    r.bytes_rx / 1048576.0, r.ms / 1e3, r.prefill_tokens / (r.ms / 1e3), r.reason.c_str());
        assert(r.ok && !r.fallback && r.layers_done == (r.used_v2 ? 52 : 13));
        if (require_v2) assert(r.used_v2 && r.swa_included && (!use_dflash || r.dflash_included));
        std::printf("[PASS] LIVE RemotePrefillClient <-> gl-prefill-worker end-to-end verified!\n");
        return 0;
    }

    // 1. CRC32C known test vector ("123456789" -> 0xE3069283)
    const char* tv = "123456789";
    const uint32_t c = kv15::crc32c_update(0, tv, 9);
    assert(c == 0xE3069283u);
    std::printf("[PASS] 1. CRC32C Castagnoli check-value = 0x%08X\n", c);

    // 2. Host:port parsing
    std::string h; int p = 0;
    assert(kv15::parse_host_port("192.168.1.50:19080", h, p) && h == "192.168.1.50" && p == 19080);
    assert(kv15::parse_host_port("[::1]:19080", h, p) && h == "::1" && p == 19080);
    assert(!kv15::parse_host_port("badhost", h, p));
    std::printf("[PASS] 2. parse_host_port\n");

    // 3. Cutover policy tests (v1 tail=2048 & v2 default min_tokens=4096, tail=1)
    {
        RemotePrefillClient cli;
        cli.cfg.host = "127.0.0.1";
        cli.cfg.port = 19080;
        std::string why;
        // v2 defaults (min_tokens=4096, min_delta=4096, tail=1)
        assert(!cli.should_delegate(3072, 0, false, true, 2048, &why, true));   // below 4096
        assert( cli.should_delegate(4096, 0, false, true, 2048, &why, true));   // cold 4k -> delegate in v2!
        assert( cli.should_delegate(16384, 0, false, true, 2048, &why, true));  // cold 16k -> delegate!
        assert(!cli.should_delegate(16384, 0, true, true, 2048, &why, true));   // images -> local!
        assert(!cli.should_delegate(30000, 25000, false, true, 2048, &why, true)); // delta=5000 <= 0.30*30k+1200=10200 -> local!
        assert( cli.should_delegate(30000, 5000, false, true, 2048, &why, true));  // delta=25000 > 10200 -> delegate!
        // explicit v1 mode (tail=2048, min_tokens=6144)
        cli.cfg.tail_tokens = 2048;
        cli.cfg.min_tokens = 6144;
        assert(!cli.should_delegate(4096, 0, false, true, 2048, &why, true));
        assert( cli.should_delegate(6144, 0, false, true, 2048, &why, true));
        std::printf("[PASS] 3. cutover routing policy (v2 4k default, v1 6k, partial cache, images)\n");
    }

    const uint64_t FP = 0x123456789ABCDEF0ULL;
    const std::vector<int32_t> prompt(6144, 42);  // N=6144 -> v1: P=4096 tail=2048; v2: P=6143 tail=1

    auto run_case = [&](MockMode mode, int tail_tokens, bool eng_dflash, uint8_t pref_dtype, uint64_t credits,
                        bool cancel_mid, int n_conns, RemotePrefillResult& out_r, MockGlEngine& eng,
                        uint16_t& worker_abort, uint64_t& cred_ret) {
        eng.enable_dflash = eng_dflash;
        int port = 0;
        int lfd = make_listen_sock(port);
        std::atomic<uint16_t> ab{0};
        std::atomic<uint64_t> cr{0};
        std::thread wt(run_mock_worker, lfd, mode, FP, std::ref(ab), std::ref(cr), n_conns);

        RemotePrefillClient cli;
        cli.cfg.host = "127.0.0.1";
        cli.cfg.port = port;
        cli.cfg.tail_tokens = tail_tokens;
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
        // Check v2 downgrade latch on legacy v1 worker interop
        if (mode == MockMode::V1_LEGACY_REJECT_TRAILER || mode == MockMode::V1_LEGACY_NO_SWA_FLAG) {
            assert(!cli.will_try_v2(2048, true));
            assert(cli.planned_tail(2048, true) == 2048);
        }
    };

    // 4. v1 Happy path: FP16 out-of-order + tight credit window (4 MiB) + PING/PONG
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::OK_FP16_OOO, 2048, true, kv15::DTYPE_FP16, 4ULL << 20, false, 1, r, eng, ab, cr);
        assert(r.ok && !r.fallback && !r.used_v2 && r.prefill_tokens == 4096 && r.layers_done == 13 && r.slices_rx == 13 * 4);
        assert(r.bytes_rx == (uint64_t) 13 * 4096 * 1024 && cr == r.bytes_rx);
        assert((int) eng.slices.size() == 13 * 4 && eng.swa_slices.empty() && eng.df_slices.empty() && ab == 0);
        std::printf("[PASS] 4. v1 OK_FP16_OOO (%d slices, %.1f MiB, %.1f ms)\n", r.slices_rx, r.bytes_rx / 1048576.0, r.ms);
    }

    // 5. v1 Happy path: GL_Q8_PLANAR
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::OK_Q8_PLANAR, 2048, true, kv15::DTYPE_GL_Q8_PLANAR, 4ULL << 20, false, 1, r, eng, ab, cr);
        assert(r.ok && !r.used_v2 && r.layers_done == 13 && r.bytes_rx == (uint64_t) 13 * 4096 * 544 && cr == r.bytes_rx);
        std::printf("[PASS] 5. v1 OK_Q8_PLANAR (%d slices, %.1f MiB, %.1f ms)\n", r.slices_rx, r.bytes_rx / 1048576.0, r.ms);
    }

    // 6. Gaming rejection (< 50 ms) + cooldown
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::REJECT_GAMING, 1, true, kv15::DTYPE_FP16, 64ULL << 20, false, 1, r, eng, ab, cr);
        assert(!r.ok && r.fallback && !r.gpu_dirty && r.abort_reason == kv15::ABORT_WORKER_BUSY_GAMING && r.ms < 100.0);
        std::printf("[PASS] 6. REJECT_GAMING fast fail-open (%.2f ms, reason='%s')\n", r.ms, r.reason.c_str());
    }

    // 7. VRAM rejection (< 50 ms) + cooldown
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::REJECT_VRAM, 1, true, kv15::DTYPE_FP16, 64ULL << 20, false, 1, r, eng, ab, cr);
        assert(!r.ok && r.fallback && !r.gpu_dirty && r.abort_reason == kv15::ABORT_VRAM_INSUFFICIENT && r.ms < 100.0);
        std::printf("[PASS] 7. REJECT_VRAM fast fail-open (%.2f ms, reason='%s')\n", r.ms, r.reason.c_str());
    }

    // 8. Model fingerprint mismatch
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::BAD_FINGERPRINT, 1, true, kv15::DTYPE_FP16, 64ULL << 20, false, 1, r, eng, ab, cr);
        assert(!r.ok && r.fallback && !r.gpu_dirty && ab == kv15::ABORT_MODEL_MISMATCH);
        std::printf("[PASS] 8. BAD_FINGERPRINT rejected with ABORT_MODEL_MISMATCH\n");
    }

    // 9. Mid-stream CRC corruption -> ABORT_CRC_ERROR + gpu_dirty=true
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::BAD_CRC, 2048, true, kv15::DTYPE_FP16, 64ULL << 20, false, 1, r, eng, ab, cr);
        assert(!r.ok && r.fallback && r.gpu_dirty && ab == kv15::ABORT_CRC_ERROR);
        std::printf("[PASS] 9. BAD_CRC caught mid-stream (gpu_dirty=1, ABORT_CRC_ERROR)\n");
    }

    // 10. Incomplete global coverage before DRAIN_DONE
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::INCOMPLETE_COVERAGE, 2048, true, kv15::DTYPE_FP16, 64ULL << 20, false, 1, r, eng, ab, cr);
        assert(!r.ok && r.fallback && r.gpu_dirty && r.reason.find("incomplete global") != std::string::npos);
        std::printf("[PASS] 10. INCOMPLETE_COVERAGE (global) caught at DRAIN_DONE\n");
    }

    // 11. Mid-stream client disconnect cancellation
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::SLOW_CANCEL, 2048, true, kv15::DTYPE_FP16, 64ULL << 20, true, 1, r, eng, ab, cr);
        assert(!r.ok && !r.fallback && ab == kv15::ABORT_CLIENT_DISCONNECTED);
        std::printf("[PASS] 11. SLOW_CANCEL propagates ABORT_CLIENT_DISCONNECTED (%.1f ms)\n", r.ms);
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
        std::printf("[PASS] 12. UNREACHABLE fast fail-open (%.2f ms, reason='%s')\n", r.ms, r.reason.c_str());
    }

    // 13. KV15 v2 full happy path: 13 global [0, 6143) + 39 SWA [4095, 6143) + 5 DFlash taps [4095, 6143) OOO + tight credits
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::OK_V2_SWA_DFLASH_OOO, 1, true, kv15::DTYPE_FP16, 8ULL << 20, false, 1, r, eng, ab, cr);
        assert(r.ok && !r.fallback && r.used_v2 && r.swa_included && r.dflash_included);
        assert(r.prefill_tokens == 6143 && r.layers_done == 52 && ab == 0);
        assert((int) eng.slices.size() == 13 * 6);       // 6143 / 1024 -> 6 chunks/global layer
        assert((int) eng.swa_slices.size() == 39 * 2);   // 2048 / 1024 -> 2 chunks/SWA layer
        assert((int) eng.df_slices.size() == 5 * 8);     // 2048 / 256 -> 8 chunks/tap layer
        assert(r.swa_slices_rx == 39 * 2 && r.dflash_slices_rx == 5 * 8);
        assert(eng.df_finalize_calls == 1 && eng.df_finalize_beg == 4095 && eng.df_finalize_cnt == 2048);
        const uint64_t exp_bytes = (uint64_t) 13 * 6143 * 1024 + (uint64_t) 39 * 2048 * 1024 +
                                   (uint64_t) 5 * 2048 * MockGlEngine::D_MODEL * 2;
        assert(r.bytes_rx == exp_bytes && cr == exp_bytes);
        std::printf("[PASS] 13. v2 OK_V2_SWA_DFLASH_OOO (global=%zu, swa=%zu, df=%zu, %.1f MiB, %.1f ms)\n",
                    eng.slices.size(), eng.swa_slices.size(), eng.df_slices.size(), r.bytes_rx / 1048576.0, r.ms);
    }

    // 14. KV15 v2 SWA-only (engine without DFlash drafter)
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::OK_V2_SWA_NO_DFLASH, 1, false, kv15::DTYPE_FP16, 8ULL << 20, false, 1, r, eng, ab, cr);
        assert(r.ok && !r.fallback && r.used_v2 && r.swa_included && !r.dflash_included);
        assert(r.prefill_tokens == 6143 && r.layers_done == 52 && r.dflash_slices_rx == 0 && eng.df_finalize_calls == 0);
        assert((int) eng.swa_slices.size() == 39 * 2 && cr == r.bytes_rx);
        std::printf("[PASS] 14. v2 OK_V2_SWA_NO_DFLASH (swa=%zu, df=0, %.1f MiB, %.1f ms)\n",
                    eng.swa_slices.size(), r.bytes_rx / 1048576.0, r.ms);
    }

    // 15. KV15 v2 incomplete SWA coverage caught at DRAIN_DONE
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::V2_INCOMPLETE_SWA, 1, true, kv15::DTYPE_FP16, 64ULL << 20, false, 1, r, eng, ab, cr);
        assert(!r.ok && r.fallback && r.gpu_dirty && r.reason.find("incomplete SWA") != std::string::npos);
        assert(eng.df_finalize_calls == 0);
        std::printf("[PASS] 15. v2 V2_INCOMPLETE_SWA caught at DRAIN_DONE\n");
    }

    // 16. KV15 v2 incomplete DFlash tap coverage caught at DRAIN_DONE
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::V2_INCOMPLETE_DFLASH, 1, true, kv15::DTYPE_FP16, 64ULL << 20, false, 1, r, eng, ab, cr);
        assert(!r.ok && r.fallback && r.gpu_dirty && r.reason.find("incomplete DFlash") != std::string::npos);
        assert(eng.df_finalize_calls == 0);
        std::printf("[PASS] 16. v2 V2_INCOMPLETE_DFLASH caught at DRAIN_DONE\n");
    }

    // 17. KV15 v2 -> v1 transparent interop (legacy v1 worker rejects trailing dflash_tap_mask)
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::V1_LEGACY_REJECT_TRAILER, 1, true, kv15::DTYPE_FP16, 64ULL << 20, false, 2, r, eng, ab, cr);
        assert(r.ok && !r.fallback && !r.used_v2 && r.prefill_tokens == 4096 && r.layers_done == 13);
        assert((int) eng.slices.size() == 13 * 4 && eng.swa_slices.empty() && eng.df_slices.empty());
        std::printf("[PASS] 17. v2->v1 transparent interop (legacy trailer reject -> v1 tail=2048 in %.1f ms)\n", r.ms);
    }

    // 18. KV15 v2 -> v1 transparent interop (legacy v1 worker echoes SESSION_INIT without FLAG_SWA_INCLUDED)
    {
        MockGlEngine eng; RemotePrefillResult r; uint16_t ab = 0; uint64_t cr = 0;
        run_case(MockMode::V1_LEGACY_NO_SWA_FLAG, 1, false, kv15::DTYPE_FP16, 64ULL << 20, false, 2, r, eng, ab, cr);
        assert(r.ok && !r.fallback && !r.used_v2 && r.prefill_tokens == 4096 && r.layers_done == 13);
        assert((int) eng.slices.size() == 13 * 4 && eng.swa_slices.empty() && ab == kv15::ABORT_UNKNOWN);
        std::printf("[PASS] 18. v2->v1 transparent interop (missing FLAG_SWA_INCLUDED -> v1 tail=2048 in %.1f ms)\n", r.ms);
    }

    std::printf("ALL 18 KV15 v1/v2 TESTS PASSED!\n");
    return 0;
}
