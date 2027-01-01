// kv15_codec.h - Shared KV15 v1 binary wire protocol codec & TCP helpers for disaggregated Muse Glimmer 1.5 prefill.
// Matches docs/DISAGGREGATED_PREFILL.md Section 5 byte-for-byte (little-endian, 48-byte 8-byte-aligned header).
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

namespace duet::kv15 {

constexpr uint32_t MAGIC = 0x4B563135u;  // "KV15"
constexpr uint8_t VERSION = 0x01;
constexpr uint64_t GLIMMER_GLOBAL_MASK = 0x0008888888888888ULL;  // layers 3,7,11,...,51 (13 global)

enum MsgType : uint8_t {
    MSG_SESSION_INIT = 0x01,  // Prefill -> Decode (32 B)
    MSG_KV_SLICE     = 0x02,  // Prefill -> Decode
    MSG_LAYER_DONE   = 0x03,  // Prefill -> Decode (0 B)
    MSG_DRAIN_DONE   = 0x04,  // Prefill -> Decode (0 B in v1)
    MSG_ACK_CREDITS  = 0x05,  // Decode -> Prefill (0 B)
    MSG_ABORT        = 0x06,  // Either (0 B or UTF-8 message)
    MSG_PING_PONG    = 0x07,  // Either (0 B; flags bit0: 0=PING, 1=PONG)
    MSG_PREFILL_REQ  = 0x08,  // Decode -> Prefill (24 + 4*P B)
};

enum HeaderFlags : uint16_t {
    FLAG_GLOBAL_ATTN       = 1u << 0,
    FLAG_COMPRESSED        = 1u << 1,
    FLAG_FINAL_SLICE       = 1u << 2,
    FLAG_IS_DFLASH         = 1u << 3,  // On KV_SLICE: FP16 [T, D] pre-layer DFlash tap hidden states; on SESSION_INIT: worker will stream DFlash taps
    FLAG_HAS_FINAL_HIDDEN  = 1u << 4,
    FLAG_SWA_INCLUDED      = 1u << 5,  // On SESSION_INIT: worker will stream 39 SWA layers' tail [max(0, P-swa_window), P)
    FLAG_PONG              = 1u << 0,
};

enum DType : uint8_t {
    DTYPE_FP16         = 0,
    DTYPE_BF16         = 1,
    DTYPE_Q8_0         = 2,
    DTYPE_Q4_0         = 3,
    DTYPE_GL_Q8_PLANAR = 4,  // duet GlEngine exact planar int8[128] + half[4] scales (272 B/tok/head)
};

enum KvLayout : uint8_t {
    LAYOUT_HEAD_SPLIT_K_THEN_V  = 0,  // [K_h0][V_h0][K_h1][V_h1]
    LAYOUT_TOKEN_MAJOR_K_THEN_V = 1,  // [T, nkv, hd] K then [T, nkv, hd] V
};

enum ReqFlags : uint32_t {
    REQ_GLOBAL_ONLY    = 1u << 0,
    REQ_INCLUDE_DFLASH = 1u << 1,  // Append uint64_t dflash_tap_mask after token_ids[]; stream pre-layer FP16 [T, D] taps for [swa_beg, P)
    REQ_INCLUDE_SWA    = 1u << 2,  // Stream FP16 HEAD_SPLIT_K_THEN_V SWA KV for [swa_beg, P) across all 39 SWA layers
};

enum AbortReason : uint16_t {
    ABORT_UNKNOWN             = 0,
    ABORT_CLIENT_DISCONNECTED = 1,
    ABORT_MODEL_MISMATCH      = 2,
    ABORT_CRC_ERROR           = 3,
    ABORT_WORKER_OOM_OR_ERROR = 4,
    ABORT_TIMEOUT             = 5,
    ABORT_SHUTTING_DOWN       = 6,
    ABORT_VRAM_INSUFFICIENT   = 7,
    ABORT_WORKER_BUSY_GAMING  = 8,
};

inline const char* abort_reason_str(uint16_t r) {
    switch (r) {
        case ABORT_CLIENT_DISCONNECTED: return "CLIENT_DISCONNECTED";
        case ABORT_MODEL_MISMATCH:      return "MODEL_MISMATCH";
        case ABORT_CRC_ERROR:           return "CRC_ERROR";
        case ABORT_WORKER_OOM_OR_ERROR: return "WORKER_OOM_OR_ERROR";
        case ABORT_TIMEOUT:             return "TIMEOUT";
        case ABORT_SHUTTING_DOWN:       return "SHUTTING_DOWN";
        case ABORT_VRAM_INSUFFICIENT:   return "VRAM_INSUFFICIENT";
        case ABORT_WORKER_BUSY_GAMING:  return "WORKER_BUSY_GAMING";
        default:                        return "UNKNOWN";
    }
}

struct Header {
    uint32_t magic        = MAGIC;
    uint8_t  version      = VERSION;
    uint8_t  msg_type     = 0;
    uint16_t flags        = 0;
    uint64_t session_id   = 0;
    uint32_t seq_no       = 0;
    uint16_t layer_idx    = 0;
    uint8_t  dtype        = 0;
    uint8_t  kv_layout    = 0;
    uint32_t token_start  = 0;
    uint32_t token_end    = 0;
    uint32_t payload_len  = 0;
    uint32_t crc32c       = 0;
    uint64_t credit_delta = 0;
};
static_assert(sizeof(Header) == 48, "KV15 Header must be exactly 48 bytes");

struct PrefillReqHeader {
    uint64_t model_fingerprint = 0;
    uint32_t total_tokens      = 0;
    uint32_t prefill_tokens    = 0;
    uint32_t preferred_dtype   = DTYPE_FP16;
    uint32_t req_flags         = REQ_GLOBAL_ONLY;
};
static_assert(sizeof(PrefillReqHeader) == 24, "KV15 PrefillReqHeader must be 24 bytes");

struct SessionInitPayload {
    uint64_t global_layer_mask  = 0;
    uint64_t model_fingerprint  = 0;
    uint32_t total_tokens       = 0;
    uint32_t prefill_tokens     = 0;
    uint32_t max_inflight_bytes = 0;
    uint16_t num_layers         = 0;
    uint16_t swa_window         = 0;
};
static_assert(sizeof(SessionInitPayload) == 32, "KV15 SessionInitPayload must be 32 bytes");

// Castagnoli CRC32C (polynomial 0x82F63B78), hardware SSE4.2 when available.
inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    crc = ~crc;
#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
    uint64_t c = crc;
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = _mm_crc32_u64(c, v);
        p += 8;
        len -= 8;
    }
    crc = static_cast<uint32_t>(c);
    while (len--) crc = _mm_crc32_u8(crc, *p++);
#else
    static const uint32_t* tab = []() {
        static uint32_t t[256];
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t x = i;
            for (int b = 0; b < 8; ++b) x = (x & 1u) ? (0x82F63B78u ^ (x >> 1)) : (x >> 1);
            t[i] = x;
        }
        return t;
    }();
    while (len--) crc = tab[(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
#endif
    return ~crc;
}

inline uint32_t compute_frame_crc32c(Header h, const void* payload, size_t payload_len) {
    h.crc32c = 0;
    uint32_t c = crc32c_update(0, &h, sizeof(h));
    if (payload && payload_len > 0) c = crc32c_update(c, payload, payload_len);
    return c;
}

inline bool verify_frame_crc32c(const Header& h, const void* payload, size_t payload_len) {
    if (h.crc32c == 0) return true;  // disabled per spec
    return compute_frame_crc32c(h, payload, payload_len) == h.crc32c;
}

// Expected payload byte size for a 2-KV-head, hd=128 KV_SLICE (global or SWA).
inline size_t kv_slice_bytes(uint8_t dtype, uint32_t count, int nkv = 2, int hd = 128) {
    if (dtype == DTYPE_FP16 || dtype == DTYPE_BF16) {
        return (size_t) count * (size_t) nkv * (size_t) hd * 2u * 2u;  // K + V in 16-bit
    }
    if (dtype == DTYPE_GL_Q8_PLANAR) {
        const size_t per_vec = (size_t) hd + (size_t) (hd / 32) * 2u;  // int8[hd] + half[hd/32]
        return (size_t) count * (size_t) nkv * per_vec * 2u;           // K + V (272 B/tok/head for hd=128)
    }
    return 0;
}

// Expected payload byte size for a KV15 v2 DFlash tap slice (FLAG_IS_DFLASH, row-major [count, D] FP16).
inline size_t dflash_tap_slice_bytes(uint32_t count, int D = 6656) {
    return (size_t) count * (size_t) D * 2u;
}

// Deterministic cross-machine 64-bit FNV-1a fingerprint of GGUF file:
// hashes little-endian uint64(file_size) followed by the first min(file_size, 65536) bytes.
// Independent of filesystem mtime or path so Linux/Windows nodes produce identical fingerprints.
inline uint64_t compute_model_fingerprint(const std::string& path, std::string* err = nullptr) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        if (err) *err = "stat " + path + ": " + std::strerror(errno);
        return 0;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "open " + path + ": " + std::strerror(errno);
        return 0;
    }
    const size_t nread = std::min<size_t>(static_cast<size_t>(fsz), 65536u);
    std::vector<uint8_t> buf(nread);
    const size_t got = nread ? std::fread(buf.data(), 1, nread, f) : 0;
    std::fclose(f);
    if (got != nread) {
        if (err) *err = "short read " + path;
        return 0;
    }
    uint64_t h = 14695981039346656037ULL;
    auto feed = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
    };
    uint8_t szb[8];
    std::memcpy(szb, &fsz, 8);
    feed(szb, 8);
    feed(buf.data(), buf.size());
    return h ? h : 1ULL;
}

// Parse "HOST:PORT" (supports IPv4, hostname, or "[IPv6]:PORT").
inline bool parse_host_port(const std::string& spec, std::string& host, int& port) {
    if (spec.empty()) return false;
    size_t col = std::string::npos;
    if (spec.front() == '[') {
        const size_t rb = spec.find(']');
        if (rb == std::string::npos || rb + 1 >= spec.size() || spec[rb + 1] != ':') return false;
        host = spec.substr(1, rb - 1);
        col = rb + 1;
    } else {
        col = spec.rfind(':');
        if (col == std::string::npos) return false;
        host = spec.substr(0, col);
    }
    const std::string ps = spec.substr(col + 1);
    if (host.empty() || ps.empty()) return false;
    char* end = nullptr;
    const long p = std::strtol(ps.c_str(), &end, 10);
    if (!end || *end != '\0' || p <= 0 || p > 65535) return false;
    port = static_cast<int>(p);
    return true;
}

inline void set_tcp_hygiene(int fd, int buf_bytes = 4 << 20, int user_timeout_ms = 15000) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_bytes, sizeof(buf_bytes));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_bytes, sizeof(buf_bytes));
#ifdef TCP_KEEPIDLE
    int idle = 5, intvl = 2, cnt = 3;
    ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
    ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
    ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
#ifdef TCP_USER_TIMEOUT
    ::setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_timeout_ms, sizeof(user_timeout_ms));
#endif
}

// Non-blocking TCP connect with strict timeout_ms (returns connected blocking fd, or -1 on error).
inline int connect_with_timeout(const std::string& host, int port, int timeout_ms, std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string pstr = std::to_string(port);
    const int gai = ::getaddrinfo(host.c_str(), pstr.c_str(), &hints, &res);
    if (gai != 0) {
        err = std::string("resolve ") + host + ": " + ::gai_strerror(gai);
        return -1;
    }
    int fd = -1;
    int last_err = ETIMEDOUT;
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, ai->ai_protocol);
        if (fd < 0) { last_err = errno; continue; }
        int rc = ::connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (rc == 0) {
            int fl = ::fcntl(fd, F_GETFL, 0);
            if (fl >= 0) ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
            break;
        }
        if (errno == EINPROGRESS) {
            pollfd pfd{fd, POLLOUT, 0};
            rc = ::poll(&pfd, 1, timeout_ms);
            if (rc > 0) {
                int soe = 0; socklen_t sl = sizeof(soe);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soe, &sl) == 0 && soe == 0) {
                    int fl = ::fcntl(fd, F_GETFL, 0);
                    if (fl >= 0) ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
                    break;
                }
                last_err = soe ? soe : ECONNREFUSED;
            } else if (rc == 0) {
                last_err = ETIMEDOUT;
            } else {
                last_err = errno;
            }
        } else {
            last_err = errno;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        err = (last_err == ETIMEDOUT) ? "connect timeout" : std::strerror(last_err);
        return -1;
    }
    set_tcp_hygiene(fd);
    return fd;
}

// Poll-backed read of exactly `n` bytes within `timeout_ms` total.
// Optional cancel_fn() returns true to abort waiting immediately.
template <class CancelFn>
inline bool read_exact_timeout(int fd, void* dst, size_t n, int timeout_ms, CancelFn&& cancel_fn, std::string& err, bool* timed_out = nullptr) {
    if (timed_out) *timed_out = false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    timespec ts0{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts0);
    auto elapsed_ms = [&]() -> int {
        timespec ts{};
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<int>((ts.tv_sec - ts0.tv_sec) * 1000 + (ts.tv_nsec - ts0.tv_nsec) / 1000000);
    };
    while (got < n) {
        if (cancel_fn()) { err = "cancelled"; return false; }
        const int rem = timeout_ms - elapsed_ms();
        if (rem <= 0) {
            if (timed_out) *timed_out = true;
            err = "read timeout";
            return false;
        }
        pollfd pfd{fd, POLLIN, 0};
        const int step = std::min(rem, 100);  // check cancel_fn at least every 100 ms
        const int pr = ::poll(&pfd, 1, step);
        if (pr < 0) {
            if (errno == EINTR) continue;
            err = std::string("poll: ") + std::strerror(errno);
            return false;
        }
        if (pr == 0) continue;
        const ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("recv: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "peer closed connection";
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

inline bool write_all_iov(int fd, iovec* iov, int iovcnt, std::string& err) {
    int idx = 0;
    while (idx < iovcnt) {
        if (iov[idx].iov_len == 0) { ++idx; continue; }
        const ssize_t w = ::writev(fd, iov + idx, iovcnt - idx);
        if (w < 0) {
            if (errno == EINTR) continue;
            err = std::string("writev: ") + std::strerror(errno);
            return false;
        }
        if (w == 0) { err = "writev returned 0"; return false; }
        size_t rem = static_cast<size_t>(w);
        while (idx < iovcnt && rem > 0) {
            if (rem >= iov[idx].iov_len) {
                rem -= iov[idx].iov_len;
                ++idx;
            } else {
                iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + rem;
                iov[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    return true;
}

// Coalesced frame write via writev (computes CRC32C if enable_crc is true).
inline bool write_frame(int fd, Header h, const void* payload, size_t payload_len, bool enable_crc, std::string& err) {
    h.magic = MAGIC;
    h.version = VERSION;
    h.payload_len = static_cast<uint32_t>(payload_len);
    h.crc32c = enable_crc ? compute_frame_crc32c(h, payload, payload_len) : 0u;
    iovec iov[2];
    iov[0].iov_base = &h;
    iov[0].iov_len = sizeof(h);
    iov[1].iov_base = const_cast<void*>(payload);
    iov[1].iov_len = payload_len;
    return write_all_iov(fd, iov, payload && payload_len > 0 ? 2 : 1, err);
}

// Coalesced 2-part payload write (e.g. PrefillReqHeader + token_ids[]).
inline bool write_frame2(int fd, Header h, const void* p1, size_t n1, const void* p2, size_t n2, bool enable_crc, std::string& err) {
    h.magic = MAGIC;
    h.version = VERSION;
    h.payload_len = static_cast<uint32_t>(n1 + n2);
    if (enable_crc) {
        h.crc32c = 0;
        uint32_t c = crc32c_update(0, &h, sizeof(h));
        if (p1 && n1) c = crc32c_update(c, p1, n1);
        if (p2 && n2) c = crc32c_update(c, p2, n2);
        h.crc32c = c;
    } else {
        h.crc32c = 0;
    }
    iovec iov[3] = {
        {&h, sizeof(h)},
        {const_cast<void*>(p1), n1},
        {const_cast<void*>(p2), n2},
    };
    return write_all_iov(fd, iov, 3, err);
}

// Coalesced 3-part payload write (e.g. KV15 v2 PrefillReqHeader + token_ids[] + uint64_t dflash_tap_mask).
inline bool write_frame3(int fd, Header h, const void* p1, size_t n1, const void* p2, size_t n2,
                         const void* p3, size_t n3, bool enable_crc, std::string& err) {
    h.magic = MAGIC;
    h.version = VERSION;
    h.payload_len = static_cast<uint32_t>(n1 + n2 + n3);
    if (enable_crc) {
        h.crc32c = 0;
        uint32_t c = crc32c_update(0, &h, sizeof(h));
        if (p1 && n1) c = crc32c_update(c, p1, n1);
        if (p2 && n2) c = crc32c_update(c, p2, n2);
        if (p3 && n3) c = crc32c_update(c, p3, n3);
        h.crc32c = c;
    } else {
        h.crc32c = 0;
    }
    iovec iov[4] = {
        {&h, sizeof(h)},
        {const_cast<void*>(p1), n1},
        {const_cast<void*>(p2), n2},
        {const_cast<void*>(p3), n3},
    };
    return write_all_iov(fd, iov, 4, err);
}

template <class CancelFn>
inline bool read_frame(int fd, Header& h, std::vector<uint8_t>& payload, size_t max_payload, int timeout_ms,
                       CancelFn&& cancel_fn, std::string& err, bool* timed_out = nullptr) {
    if (!read_exact_timeout(fd, &h, sizeof(h), timeout_ms, cancel_fn, err, timed_out)) return false;
    if (h.magic != MAGIC) { err = "bad KV15 magic"; return false; }
    if (h.version != VERSION) { err = "unsupported KV15 version " + std::to_string(h.version); return false; }
    if (h.payload_len > max_payload) { err = "KV15 payload exceeds max (" + std::to_string(h.payload_len) + ")"; return false; }
    payload.resize(h.payload_len);
    if (h.payload_len > 0) {
        if (!read_exact_timeout(fd, payload.data(), h.payload_len, timeout_ms, cancel_fn, err, timed_out)) return false;
    }
    if (!verify_frame_crc32c(h, payload.data(), payload.size())) {
        err = "CRC32C mismatch";
        return false;
    }
    return true;
}

}  // namespace duet::kv15
