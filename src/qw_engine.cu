// qw_engine.cu - see qw_engine.h
#include "qw_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "gguf.h"
#include "qw_kernels.cuh"
#include "qw_prefill.cuh"
#include "qw_vgemvh.cuh"
#include "park_io.h"

namespace duet {

namespace {

#define QCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(e_) + " at " __FILE__ ":" + std::to_string(__LINE__)); } } while (0)

constexpr int NG = 2;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { int ee = -1; uint32_t mm = m; do { ++ee; mm <<= 1; } while (!(mm & 0x400)); f = (s << 31) | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3FF) << 13); }
    } else if (e == 31) f = (s << 31) | 0x7F800000u | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}
float bf2f(uint16_t b) { uint32_t f = (uint32_t) b << 16; float r; std::memcpy(&r, &f, 4); return r; }

struct Run { int64_t start, len; };

// device matrix (one GEMV segment)
struct DMat {
    int fmt = -1;      // 0 p3 Q6_K, 1 f32, 2 Q8_0, 3 Q4_0
    int rows = 0, K = 0;
    uint4* A = nullptr; uint2* B = nullptr; uint16_t* S = nullptr; float* Dd = nullptr; float* F = nullptr;
    uint4* Q = nullptr;
    float tsc = 1.f;   // Q8_0 / Q4_0: power-of-two scale of the fp16 prefill weights (max |w| * tsc <= 1)
};

template <class T> T* dalloc(size_t n, size_t& total) {
    T* p; QCK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); QCK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    total += n * sizeof(T); return p;
}
template <class T> T* upload(const std::vector<T>& h, size_t& total) {
    T* p = dalloc<T>(h.size(), total);
    if (!h.empty()) QCK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// unpack one ggml Q6_K block: q[256] in [0, 63], sc[16], d
void q6k_unpack(const uint8_t* B, int* q, int8_t* sc, float& d) {
    const uint8_t* ql = B; const uint8_t* qh = B + 128;
    std::memcpy(sc, B + 192, 16);
    uint16_t dh; std::memcpy(&dh, B + 208, 2); d = h2f(dh);
    for (int n = 0; n < 2; ++n) {
        const uint8_t* qln = ql + 64 * n; const uint8_t* qhn = qh + 32 * n;
        for (int l = 0; l < 32; ++l) {
            const int base = 128 * n;
            q[base + l + 0]  = (qln[l] & 0xF) | (((qhn[l] >> 0) & 3) << 4);
            q[base + l + 32] = (qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4);
            q[base + l + 64] = (qln[l] >> 4) | (((qhn[l] >> 4) & 3) << 4);
            q[base + l + 96] = (qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3) << 4);
        }
    }
}

}  // namespace

struct QwEngine::Impl {
    QwConfig c;
    QwOpts o;
    Gguf gg;

    struct Layer {
        // common
        float *attn_norm = nullptr, *post_norm = nullptr;
        DMat in[4]; int nin = 0;   // input projections sharing x (attention: q|gate, k, v; GDN: qkv, z, alpha, beta)
        DMat out;                   // wo / ssm_out (local columns)
        DMat gu;                    // ffn gate (local rows) then up (local rows)
        DMat down;                  // ffn down (local columns)
        // attention
        float *q_norm = nullptr, *k_norm = nullptr;
        int attn_idx = -1;
        // GDN
        float *conv_w = nullptr, *dt = nullptr, *A = nullptr, *ssm_norm = nullptr;
        int rec_idx = -1;
    };
    struct Shard {
        int dev = 0;
        cudaStream_t st = nullptr;
        size_t bytes = 0;
        std::vector<Layer> L;
        const uint8_t* embed = nullptr;   // raw Q6_K rows (device view of the pinned host table)
        float* out_norm = nullptr;
        DMat head;
        // caches / state
        uint8_t *kc = nullptr, *vc = nullptr;       // 8-bit KV [n_attn][nkv_l][ctx][hd] (q + 128)
        __half *ksc = nullptr, *vsc = nullptr;      // their scales [n_attn][nkv_l][ctx][hd / 32]
        float *conv_hist = nullptr, *ssm = nullptr; // [n_rec][3][C], [n_rec][nvh_l][128][128]
        // activations
        float *x = nullptr, *xn = nullptr, *part = nullptr, *part2 = nullptr;
        float *qg = nullptr, *kk = nullptr, *vv = nullptr, *q = nullptr, *att_out = nullptr;
        float *pm = nullptr, *pl = nullptr, *po = nullptr;
        float *qkv = nullptr, *conv_out = nullptr, *z = nullptr, *al = nullptr, *be = nullptr, *gdn_out = nullptr;
        float *gu_out = nullptr, *h = nullptr, *logits = nullptr;
        float* am_val = nullptr; int* am_idx = nullptr;
        float* tkv = nullptr; int* tki = nullptr;   // draft candidates [TKQ chunks][TKQ_K]
        // all-reduce
        float* recv = nullptr; unsigned* flag = nullptr; unsigned* step_base = nullptr;
        int32_t* tok = nullptr; int* pos = nullptr;
        int* rdelta = nullptr;                      // rope position - cache position (text after a picture)
        int* rpos = nullptr;                        // M-RoPE positions of the prefill chunk [M][3]
        // prefill (M = max_batch rows)
        int32_t* tok_m = nullptr;
        float *X = nullptr, *XN = nullptr, *P = nullptr, *R[2] = {nullptr, nullptr};
        float *QKV = nullptr, *CONV = nullptr, *Z = nullptr, *AL = nullptr, *BE = nullptr, *Y = nullptr;
        float *QG = nullptr, *KK = nullptr, *VV = nullptr, *Q = nullptr, *G = nullptr, *U = nullptr, *H = nullptr;
        __half* XH = nullptr;
        float *QN = nullptr, *KN = nullptr, *DB = nullptr;
        cudaEvent_t ev = nullptr, ev_comp[2] = {nullptr, nullptr}, ev_copy[2] = {nullptr, nullptr};
        cudaStream_t cst = nullptr;
        float* SR = nullptr; unsigned* SF = nullptr;   // small-chunk all-reduce: recv [2][SMALL_M][D], flags [2][SMALL_M]
        std::vector<float*> ck_conv, ck_ssm, ck_h;
        // MTP (nextn) layer: an attention block fed by eh_proj([rmsnorm(emb) * enorm, rmsnorm(h) * hnorm]); eh_proj columns
        // split by halves (GPU0: embedding half, GPU1: hidden half)
        Layer ML; DMat MUP, MEH;
        float *men = nullptr, *mhn = nullptr, *msh = nullptr;
        uint8_t *mkc = nullptr, *mvc = nullptr;     // MTP KV [nkv_l][ctx][hd]
        __half *mksc = nullptr, *mvsc = nullptr;
        float* hlast = nullptr;                    // target hidden (output-normed) at the last processed position
        float *mx = nullptr, *mxn = nullptr, *mtmp = nullptr, *min_ = nullptr, *mg = nullptr;
        float *CIN = nullptr, *CX = nullptr, *CXN = nullptr, *CR = nullptr;   // catch-up rows (max_batch)
        // verify
        int32_t* vtok = nullptr;
        float *Hv = nullptr, *hist0 = nullptr, *ssm0 = nullptr;
        float *RQKV = nullptr, *RCONV = nullptr, *RQN = nullptr, *RKN = nullptr, *RDB = nullptr;   // [n_rec][VMAX][..]
        float* Yp = nullptr; size_t yp_cap = 0;
        uint4* vimg = nullptr; float* vtsc = nullptr;   // fp16 verify: staged x image, per-split token scales
        float* VL = nullptr; float* vam_val = nullptr; int* vam_idx = nullptr;
        float *VPM = nullptr, *VPL = nullptr, *VPO = nullptr;   // verify attention partials [VMAX][nqh_l][NSPLIT](x hd)   // per checkpoint slot
    } sh[NG];
    std::vector<int> ck_pos;
    // parked sequences in a pinned host pool (first fit, least recently used evicted)
    struct ParkRec { int id; int pos; size_t off, size; uint64_t used; };
    uint8_t* park_mem = nullptr; size_t park_cap = 0;
    std::vector<ParkRec> parked;
    bool park_evict = true;   // pool full: drop least recently used records (false: fail, the caller spills them)
    ParkIO pio;
    int park_next = 1; uint64_t park_tick = 0;
    int par_idx = 0;
    static constexpr int VMAX = 8;          // verify: up to 8 tokens (anchor + 7 drafts)
    bool mtp = false;
    int v_pos = -1, v_M = 0; int32_t v_toks[VMAX];
    static constexpr int SMALL_M = 128;   // chunks up to this size use the kernel all-reduce
    unsigned small_seq = 0;
    int nqh_l = 0, nkv_l = 0, nkh_l = 0, nvh_l = 0, F_l = 0, V_l = 0, C_l = 0, Z_l = 0;
    float* h_logits = nullptr;    // pinned [vocab]
    float* h_am = nullptr;        // pinned: val0, idx0, val1, idx1
    uint8_t* h_embed = nullptr;   // pinned, mapped: token embedding rows
    float* h_tk = nullptr;        // pinned: draft candidates, per GPU [vals | ids]
    int tk_nch() const { return (V_l + qk::TKQ_CH - 1) / qk::TKQ_CH; }
    int32_t last_am = -1;
    cudaGraphExec_t gexec[NG] = {nullptr, nullptr};
    bool graph_ready = false;
    int ar_idx = 0;

    // ---------------------------------------------------------------- loading helpers
    const GgufTensor& T(const std::string& name) {
        const GgufTensor* t = gg.tensor(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        return *t;
    }
    std::vector<float> read_f32(const GgufTensor& t) {
        int64_t n = 1; for (int64_t d : t.ne) n *= d;
        std::vector<float> out((size_t) n);
        std::string err;
        if (t.type == GT_F32) {
            if (!gg.read(t, 0, t.nbytes, out.data(), err)) throw std::runtime_error(err);
        } else if (t.type == GT_F16 || t.type == GT_BF16) {
            std::vector<uint16_t> h((size_t) n);
            if (!gg.read(t, 0, t.nbytes, h.data(), err)) throw std::runtime_error(err);
            for (size_t i = 0; i < h.size(); ++i) out[i] = t.type == GT_F16 ? h2f(h[i]) : bf2f(h[i]);
        } else throw std::runtime_error("expected a float tensor: " + t.name + " (" + ggml_type_name(t.type) + ")");
        return out;
    }
    float* f32_dev(Shard& s, const std::vector<float>& v) { return upload(v, s.bytes); }
    std::vector<float> select(const std::vector<float>& v, const std::vector<Run>& runs, int64_t stride) {
        std::vector<float> out;
        for (const Run& r : runs) out.insert(out.end(), v.begin() + r.start * stride, v.begin() + (r.start + r.len) * stride);
        return out;
    }
    // matrix rows `rows` (runs) and columns `cols` (runs, multiples of 256 for Q6_K) of tensor t -> device segment
    DMat load_mat(Shard& s, const GgufTensor& t, const std::vector<Run>& rows, const std::vector<Run>& cols) {
        DMat m;
        int64_t nrows = 0, K = 0;
        for (const Run& r : rows) nrows += r.len;
        for (const Run& r : cols) K += r.len;
        m.rows = (int) nrows; m.K = (int) K;
        const size_t rb = t.row_bytes();
        std::vector<uint8_t> rowbuf(rb);
        std::string err;
        if (t.type == GT_Q6_K) {
            m.fmt = 0;
            const int64_t nch = K / 32, nb = K / 256;
            if (K % 256) throw std::runtime_error("Q6_K column slice not a multiple of 256: " + t.name);
            std::vector<uint4> A((size_t) nrows * nch); std::vector<uint2> B((size_t) nrows * nch);
            std::vector<uint16_t> S((size_t) nrows * nch); std::vector<float> Dv((size_t) nrows * nb);
            int q[256]; int8_t sc[16]; float d;
            int64_t lr = 0;
            for (const Run& rr : rows)
                for (int64_t r = rr.start; r < rr.start + rr.len; ++r, ++lr) {
                    if (!gg.read(t, (size_t) r * rb, rb, rowbuf.data(), err)) throw std::runtime_error(err);
                    int64_t lb = 0;
                    for (const Run& cr : cols)
                        for (int64_t b = cr.start / 256; b < (cr.start + cr.len) / 256; ++b, ++lb) {
                            q6k_unpack(rowbuf.data() + b * 210, q, sc, d);
                            Dv[(size_t) lr * nb + lb] = d;
                            for (int cc = 0; cc < 8; ++cc) {
                                uint32_t wd[6];
                                for (int g2 = 0; g2 < 2; ++g2) {
                                    const int* w = q + cc * 32 + g2 * 16;
                                    uint32_t a = 0, bb = 0, c3 = 0;
                                    for (int k = 0; k < 5; ++k) { a |= (uint32_t) w[k] << (6 * k); bb |= (uint32_t) w[5 + k] << (6 * k); c3 |= (uint32_t) w[10 + k] << (6 * k); }
                                    a |= (uint32_t) (w[15] & 3) << 30; bb |= (uint32_t) ((w[15] >> 2) & 3) << 30; c3 |= (uint32_t) (w[15] >> 4) << 30;
                                    wd[3 * g2] = a; wd[3 * g2 + 1] = bb; wd[3 * g2 + 2] = c3;
                                }
                                const size_t ci = (size_t) lr * nch + lb * 8 + cc;
                                A[ci] = make_uint4(wd[0], wd[1], wd[2], wd[3]); B[ci] = make_uint2(wd[4], wd[5]);
                                S[ci] = (uint16_t) ((uint8_t) sc[cc * 2] | ((uint16_t) (uint8_t) sc[cc * 2 + 1] << 8));
                            }
                        }
                }
            m.A = upload(A, s.bytes); m.B = upload(B, s.bytes); m.S = upload(S, s.bytes); m.Dd = upload(Dv, s.bytes);
        } else if (t.type == GT_Q8_0 || t.type == GT_Q4_0) {
            const bool q8 = t.type == GT_Q8_0;
            m.fmt = q8 ? 2 : 3;
            if (K % 32) throw std::runtime_error("column slice not a multiple of 32: " + t.name);
            const int64_t nch = K / 32;
            const size_t bb = q8 ? 34 : 18;
            std::vector<uint4> A((size_t) nrows * nch), Qv(q8 ? (size_t) nrows * nch : 0);
            std::vector<float> Dv((size_t) nrows * nch);
            float dmax = 0.f;
            int64_t lr = 0;
            for (const Run& rr : rows)
                for (int64_t r = rr.start; r < rr.start + rr.len; ++r, ++lr) {
                    if (!gg.read(t, (size_t) r * rb, rb, rowbuf.data(), err)) throw std::runtime_error(err);
                    int64_t lc = 0;
                    for (const Run& cr : cols)
                        for (int64_t b = cr.start / 32; b < (cr.start + cr.len) / 32; ++b, ++lc) {
                            const uint8_t* B = rowbuf.data() + b * bb;
                            uint16_t dh; std::memcpy(&dh, B, 2);
                            const float d = h2f(dh);
                            dmax = std::max(dmax, std::fabs(d));
                            const size_t ci = (size_t) lr * nch + lc;
                            Dv[ci] = d;
                            if (q8) {
                                uint8_t u[32];
                                for (int k = 0; k < 32; ++k) u[k] = (uint8_t) ((int) (int8_t) B[2 + k] + 128);
                                std::memcpy(&A[ci], u, 16); std::memcpy(&Qv[ci], u + 16, 16);
                            } else {
                                std::memcpy(&A[ci], B + 2, 16);
                            }
                        }
                }
            m.A = upload(A, s.bytes); m.Dd = upload(Dv, s.bytes);
            if (q8) m.Q = upload(Qv, s.bytes);
            const float wmax = dmax * (q8 ? 128.f : 8.f);
            m.tsc = wmax > 0.f ? std::exp2(std::floor(std::log2(1.f / wmax))) : 1.f;
        } else if (t.type == GT_F32 || t.type == GT_F16 || t.type == GT_BF16) {
            m.fmt = 1;
            std::vector<float> F((size_t) nrows * K);
            const int64_t ncol = t.ne[0];
            std::vector<float> row((size_t) ncol);
            int64_t lr = 0;
            for (const Run& rr : rows)
                for (int64_t r = rr.start; r < rr.start + rr.len; ++r, ++lr) {
                    if (!gg.read(t, (size_t) r * rb, rb, rowbuf.data(), err)) throw std::runtime_error(err);
                    for (int64_t k = 0; k < ncol; ++k) {
                        if (t.type == GT_F32) std::memcpy(&row[k], rowbuf.data() + 4 * k, 4);
                        else { uint16_t h; std::memcpy(&h, rowbuf.data() + 2 * k, 2); row[k] = t.type == GT_F16 ? h2f(h) : bf2f(h); }
                    }
                    int64_t lk = 0;
                    for (const Run& cr : cols) for (int64_t k = cr.start; k < cr.start + cr.len; ++k) F[(size_t) lr * K + lk++] = row[k];
                }
            m.F = upload(F, s.bytes);
        } else {
            throw std::runtime_error(std::string("unsupported weight type ") + ggml_type_name(t.type) + " for " + t.name);
        }
        return m;
    }

    std::string bn(int l, const char* what) { return "blk." + std::to_string(l) + "." + what; }

    bool load(const std::string& path, const QwOpts& opts, std::string& err) {
        o = opts;
        if (!gg.open(path, err)) return false;
        c.arch = gg.get_str("general.architecture");
        if (c.arch != "qwen35") { err = "unsupported architecture '" + c.arch + "' (need qwen35)"; return false; }
        c.name = gg.get_str("general.name");
        const std::string A = c.arch + ".";
        const int blocks = (int) gg.get_int(A + "block_count", 0);
        c.nextn = (int) gg.get_int(A + "nextn_predict_layers", 0);
        c.n_layer = blocks - c.nextn;
        c.D = (int) gg.get_int(A + "embedding_length", 0);
        c.F = (int) gg.get_int(A + "feed_forward_length", 0);
        c.nqh = (int) gg.get_int(A + "attention.head_count", 0);
        c.nkv = (int) gg.get_int(A + "attention.head_count_kv", 0);
        c.hd = (int) gg.get_int(A + "attention.key_length", 0);
        c.n_rot = (int) gg.get_int(A + "rope.dimension_count", c.hd);
        c.rope_base = (float) gg.get_float(A + "rope.freq_base", 1e7);
        if (const GgufValue* rs = gg.get(A + "rope.dimension_sections"); rs && rs->ai.size() >= 3)
            for (int k = 0; k < 3; ++k) c.rope_sec[k] = (int) rs->ai[k];
        c.eps = (float) gg.get_float(A + "attention.layer_norm_rms_epsilon", 1e-6);
        c.conv = (int) gg.get_int(A + "ssm.conv_kernel", 4);
        c.dk = (int) gg.get_int(A + "ssm.state_size", 128);
        c.nkh = (int) gg.get_int(A + "ssm.group_count", 0);
        c.nvh = (int) gg.get_int(A + "ssm.time_step_rank", 0);
        c.d_inner = (int) gg.get_int(A + "ssm.inner_size", 0);
        const GgufTensor& emb = T("token_embd.weight");
        c.vocab = (int) emb.ne[1];
        c.recurrent.assign(c.n_layer, 0);
        if (const GgufValue* rl = gg.get(A + "attention.recurrent_layers"); rl && rl->is_array && (int) rl->ai.size() >= c.n_layer) {
            for (int l = 0; l < c.n_layer; ++l) c.recurrent[l] = rl->ai[l] != 0;
        } else {
            const int iv = (int) gg.get_int(A + "full_attention_interval", 4);
            for (int l = 0; l < c.n_layer; ++l) c.recurrent[l] = (l + 1) % iv != 0;
        }
        for (int l = 0; l < c.n_layer; ++l) (c.recurrent[l] ? c.n_rec : c.n_attn)++;
        // checks for the split
        if (c.conv != 4 || c.dk != 128 || c.hd != 256 || c.d_inner != c.nvh * c.dk || c.nqh % (2 * c.nkv) || c.nkv % 2 || c.nkh % 2 ||
            c.nvh % c.nkh || c.F % 512 || c.vocab % 2 || c.D % 1024 || c.n_rot > c.hd || c.n_rot % 2) {
            err = "unsupported shape for the 2-GPU split"; return false;
        }
        if (emb.type != GT_Q6_K) { err = std::string("token_embd type ") + ggml_type_name(emb.type) + " not supported yet"; return false; }
        nqh_l = c.nqh / 2; nkv_l = c.nkv / 2; nkh_l = c.nkh / 2; nvh_l = c.nvh / 2; F_l = c.F / 2; V_l = c.vocab / 2;
        C_l = 2 * nkh_l * c.dk + nvh_l * c.dk; Z_l = nvh_l * c.dk;
        if (o.verbose)
            std::fprintf(stderr, "[qw] %s: %d layers (%d GDN, %d attention), D %d, F %d, heads %d/%d x %d, GDN %d/%d x %d, vocab %d, mtp %d\n",
                         c.name.c_str(), c.n_layer, c.n_rec, c.n_attn, c.D, c.F, c.nqh, c.nkv, c.hd, c.nkh, c.nvh, c.dk, c.vocab, c.nextn);
        try {
            // P2P
            int ndev = 0; QCK(cudaGetDeviceCount(&ndev));
            if (ndev < 2) { err = "need 2 GPUs"; return false; }
            for (int g = 0; g < NG; ++g) {
                sh[g].dev = g;
                QCK(cudaSetDevice(g));
                const cudaError_t pe = cudaDeviceEnablePeerAccess(1 - g, 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) { err = "peer access failed"; return false; }
                cudaGetLastError();
                QCK(cudaStreamCreateWithFlags(&sh[g].st, cudaStreamNonBlocking));
            }
            const double t0 = now_s();
            // weights
            const std::vector<float> on = read_f32(T("output_norm.weight"));
            // token embedding (raw Q6_K, ~1 GB): pinned host memory read by both GPUs over PCIe (one 4 KB row per token)
            QCK(cudaHostAlloc((void**) &h_embed, emb.nbytes, cudaHostAllocPortable | cudaHostAllocMapped));
            if (!gg.read(emb, 0, emb.nbytes, h_embed, err)) return false;
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                QCK(cudaHostGetDevicePointer((void**) &s.embed, h_embed, 0));
                s.out_norm = f32_dev(s, on);
            }
            for (int g = 0; g < NG; ++g) sh[g].L.resize(c.n_layer);
            int ia = 0, ir = 0;
            for (int l = 0; l < c.n_layer; ++l) {
                const std::vector<float> an = read_f32(T(bn(l, "attn_norm.weight")));
                const std::vector<float> pn = read_f32(T(bn(l, "post_attention_norm.weight")));
                std::vector<float> qn, kn, convw, dt, Aw, sn;
                if (!c.recurrent[l]) { qn = read_f32(T(bn(l, "attn_q_norm.weight"))); kn = read_f32(T(bn(l, "attn_k_norm.weight"))); }
                else {
                    convw = read_f32(T(bn(l, "ssm_conv1d.weight")));
                    dt = read_f32(T(bn(l, "ssm_dt.bias")));
                    Aw = read_f32(T(bn(l, "ssm_a")));
                    sn = read_f32(T(bn(l, "ssm_norm.weight")));
                }
                for (int g = 0; g < NG; ++g) {
                    Shard& s = sh[g];
                    QCK(cudaSetDevice(s.dev));
                    Layer& L = s.L[l];
                    L.attn_norm = f32_dev(s, an); L.post_norm = f32_dev(s, pn);
                    const std::vector<Run> all_d = {{0, c.D}};
                    if (!c.recurrent[l]) {
                        L.attn_idx = ia;
                        L.q_norm = f32_dev(s, qn); L.k_norm = f32_dev(s, kn);
                        L.in[0] = load_mat(s, T(bn(l, "attn_q.weight")), {{(int64_t) g * nqh_l * 2 * c.hd, (int64_t) nqh_l * 2 * c.hd}}, all_d);
                        L.in[1] = load_mat(s, T(bn(l, "attn_k.weight")), {{(int64_t) g * nkv_l * c.hd, (int64_t) nkv_l * c.hd}}, all_d);
                        L.in[2] = load_mat(s, T(bn(l, "attn_v.weight")), {{(int64_t) g * nkv_l * c.hd, (int64_t) nkv_l * c.hd}}, all_d);
                        L.nin = 3;
                        L.out = load_mat(s, T(bn(l, "attn_output.weight")), {{0, c.D}}, {{(int64_t) g * nqh_l * c.hd, (int64_t) nqh_l * c.hd}});
                    } else {
                        L.rec_idx = ir;
                        // local value heads: lv = t * nkh_l + j  <->  global 16t + nkh_l g + j  (t < nvh/nkh)
                        const int rep = c.nvh / c.nkh;
                        std::vector<Run> vh_runs;   // in units of heads
                        for (int t2 = 0; t2 < rep; ++t2) vh_runs.push_back({(int64_t) t2 * c.nkh + (int64_t) g * nkh_l, nkh_l});
                        std::vector<Run> qkv_rows = {{(int64_t) g * nkh_l * c.dk, (int64_t) nkh_l * c.dk},
                                                     {(int64_t) c.nkh * c.dk + (int64_t) g * nkh_l * c.dk, (int64_t) nkh_l * c.dk}};
                        std::vector<Run> v_rows, vcols;
                        for (const Run& r : vh_runs) {
                            qkv_rows.push_back({2 * (int64_t) c.nkh * c.dk + r.start * c.dk, r.len * c.dk});
                            v_rows.push_back({r.start * c.dk, r.len * c.dk});
                        }
                        L.in[0] = load_mat(s, T(bn(l, "attn_qkv.weight")), qkv_rows, all_d);
                        L.in[1] = load_mat(s, T(bn(l, "attn_gate.weight")), v_rows, all_d);
                        L.in[2] = load_mat(s, T(bn(l, "ssm_alpha.weight")), vh_runs, all_d);
                        L.in[3] = load_mat(s, T(bn(l, "ssm_beta.weight")), vh_runs, all_d);
                        L.nin = 4;
                        L.out = load_mat(s, T(bn(l, "ssm_out.weight")), {{0, c.D}}, v_rows);
                        L.conv_w = f32_dev(s, select(convw, qkv_rows, c.conv));
                        L.dt = f32_dev(s, select(dt, vh_runs, 1));
                        L.A = f32_dev(s, select(Aw, vh_runs, 1));
                        L.ssm_norm = f32_dev(s, sn);
                    }
                    // FFN: gate (local rows), up (local rows), down (local columns)
                    L.gu = load_mat(s, T(bn(l, "ffn_gate.weight")), {{(int64_t) g * F_l, F_l}}, all_d);
                    ffn_up[g].push_back(load_mat(s, T(bn(l, "ffn_up.weight")), {{(int64_t) g * F_l, F_l}}, all_d));
                    L.down = load_mat(s, T(bn(l, "ffn_down.weight")), {{0, c.D}}, {{(int64_t) g * F_l, F_l}});
                }
                if (c.recurrent[l]) ++ir; else ++ia;
                if (o.verbose) std::fprintf(stderr, "\r[qw] layer %d/%d (%.1f s)   ", l + 1, c.n_layer, now_s() - t0);
            }
            if (o.verbose) std::fprintf(stderr, "\n");
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                const GgufTensor* ow = gg.tensor("output.weight");
                s.head = load_mat(s, ow ? *ow : emb, {{(int64_t) g * V_l, V_l}}, {{0, c.D}});
            }
            mtp = o.mtp && c.nextn > 0 && gg.tensor(bn(c.n_layer, "nextn.eh_proj.weight"));
            if (mtp) {
                const int l = c.n_layer;
                const std::vector<float> an = read_f32(T(bn(l, "attn_norm.weight"))), pn = read_f32(T(bn(l, "post_attention_norm.weight")));
                const std::vector<float> qn = read_f32(T(bn(l, "attn_q_norm.weight"))), kn = read_f32(T(bn(l, "attn_k_norm.weight")));
                const std::vector<float> en = read_f32(T(bn(l, "nextn.enorm.weight"))), hn = read_f32(T(bn(l, "nextn.hnorm.weight")));
                const GgufTensor* shn = gg.tensor(bn(l, "nextn.shared_head_norm.weight"));
                const std::vector<float> sn = read_f32(shn ? *shn : T("output_norm.weight"));
                const std::vector<Run> all_d = {{0, c.D}};
                for (int g = 0; g < NG; ++g) {
                    Shard& s = sh[g];
                    QCK(cudaSetDevice(s.dev));
                    Layer& L = s.ML;
                    L.attn_norm = f32_dev(s, an); L.post_norm = f32_dev(s, pn); L.q_norm = f32_dev(s, qn); L.k_norm = f32_dev(s, kn);
                    s.men = f32_dev(s, en); s.mhn = f32_dev(s, hn); s.msh = f32_dev(s, sn);
                    L.in[0] = load_mat(s, T(bn(l, "attn_q.weight")), {{(int64_t) g * nqh_l * 2 * c.hd, (int64_t) nqh_l * 2 * c.hd}}, all_d);
                    L.in[1] = load_mat(s, T(bn(l, "attn_k.weight")), {{(int64_t) g * nkv_l * c.hd, (int64_t) nkv_l * c.hd}}, all_d);
                    L.in[2] = load_mat(s, T(bn(l, "attn_v.weight")), {{(int64_t) g * nkv_l * c.hd, (int64_t) nkv_l * c.hd}}, all_d);
                    L.nin = 3;
                    L.out = load_mat(s, T(bn(l, "attn_output.weight")), {{0, c.D}}, {{(int64_t) g * nqh_l * c.hd, (int64_t) nqh_l * c.hd}});
                    L.gu = load_mat(s, T(bn(l, "ffn_gate.weight")), {{(int64_t) g * F_l, F_l}}, all_d);
                    s.MUP = load_mat(s, T(bn(l, "ffn_up.weight")), {{(int64_t) g * F_l, F_l}}, all_d);
                    L.down = load_mat(s, T(bn(l, "ffn_down.weight")), {{0, c.D}}, {{(int64_t) g * F_l, F_l}});
                    s.MEH = load_mat(s, T(bn(l, "nextn.eh_proj.weight")), {{0, c.D}}, {{(int64_t) g * c.D, c.D}});
                }
            }
            alloc_state();
            if (o.verbose) {
                for (int g = 0; g < NG; ++g) {
                    size_t fr, tot; QCK(cudaSetDevice(g)); QCK(cudaMemGetInfo(&fr, &tot));
                    std::fprintf(stderr, "[qw] GPU%d: %.2f GiB allocated, %.2f GiB free\n", g, sh[g].bytes / 1073741824.0, fr / 1073741824.0);
                }
                std::fprintf(stderr, "[qw] loaded in %.1f s\n", now_s() - t0);
            }
        } catch (const std::exception& e) { err = e.what(); return false; }
        return true;
    }
    std::vector<DMat> ffn_up[NG];

    void alloc_state() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            const size_t ctx = (size_t) o.max_ctx;
            s.kc = dalloc<uint8_t>((size_t) c.n_attn * nkv_l * ctx * c.hd, s.bytes);
            s.vc = dalloc<uint8_t>((size_t) c.n_attn * nkv_l * ctx * c.hd, s.bytes);
            s.ksc = dalloc<__half>((size_t) c.n_attn * nkv_l * ctx * c.hd / 32, s.bytes);
            s.vsc = dalloc<__half>((size_t) c.n_attn * nkv_l * ctx * c.hd / 32, s.bytes);
            s.conv_hist = dalloc<float>((size_t) c.n_rec * 3 * C_l, s.bytes);
            s.ssm = dalloc<float>((size_t) c.n_rec * nvh_l * c.dk * c.dk, s.bytes);
            s.x = dalloc<float>(c.D, s.bytes); s.xn = dalloc<float>(c.D, s.bytes); s.part = dalloc<float>(c.D, s.bytes); s.part2 = dalloc<float>(c.D, s.bytes);
            s.qg = dalloc<float>((size_t) nqh_l * 2 * c.hd, s.bytes); s.kk = dalloc<float>(nkv_l * c.hd, s.bytes);
            s.vv = dalloc<float>(nkv_l * c.hd, s.bytes); s.q = dalloc<float>(nqh_l * c.hd, s.bytes);
            s.att_out = dalloc<float>(nqh_l * c.hd, s.bytes);
            s.pm = dalloc<float>(nqh_l * qk::ATT_NSPLIT, s.bytes); s.pl = dalloc<float>(nqh_l * qk::ATT_NSPLIT, s.bytes);
            s.po = dalloc<float>((size_t) nqh_l * qk::ATT_NSPLIT * c.hd, s.bytes);
            s.qkv = dalloc<float>(C_l, s.bytes); s.conv_out = dalloc<float>(C_l, s.bytes); s.z = dalloc<float>(Z_l, s.bytes);
            s.al = dalloc<float>(nvh_l, s.bytes); s.be = dalloc<float>(nvh_l, s.bytes); s.gdn_out = dalloc<float>(Z_l, s.bytes);
            s.gu_out = dalloc<float>(2 * F_l, s.bytes); s.h = dalloc<float>(F_l, s.bytes);
            s.logits = dalloc<float>(V_l, s.bytes);
            s.am_val = dalloc<float>(1, s.bytes); s.am_idx = dalloc<int>(1, s.bytes);
            s.tkv = dalloc<float>((size_t) tk_nch() * qk::TKQ_K, s.bytes); s.tki = dalloc<int>((size_t) tk_nch() * qk::TKQ_K, s.bytes);
            s.recv = dalloc<float>(2 * c.D, s.bytes); s.flag = dalloc<unsigned>(2, s.bytes); s.step_base = dalloc<unsigned>(1, s.bytes);
            s.tok = dalloc<int32_t>(1, s.bytes); s.pos = dalloc<int>(1, s.bytes);
            const size_t M = (size_t) o.max_batch;
            s.rdelta = dalloc<int>(1, s.bytes); s.rpos = dalloc<int>((size_t) 3 * M, s.bytes);
            s.tok_m = dalloc<int32_t>(M, s.bytes);
            s.X = dalloc<float>(M * c.D, s.bytes); s.XN = dalloc<float>(M * c.D, s.bytes); s.P = dalloc<float>(M * c.D, s.bytes);
            s.R[0] = dalloc<float>(M * c.D, s.bytes); s.R[1] = dalloc<float>(M * c.D, s.bytes);
            s.QKV = dalloc<float>(M * C_l, s.bytes); s.CONV = dalloc<float>(M * C_l, s.bytes); s.Z = dalloc<float>(M * Z_l, s.bytes);
            s.AL = dalloc<float>(M * nvh_l, s.bytes); s.BE = dalloc<float>(M * nvh_l, s.bytes);
            s.Y = dalloc<float>(M * std::max(Z_l, nqh_l * c.hd), s.bytes);
            s.QG = dalloc<float>(M * nqh_l * 2 * c.hd, s.bytes); s.KK = dalloc<float>(M * nkv_l * c.hd, s.bytes);
            s.VV = dalloc<float>(M * nkv_l * c.hd, s.bytes); s.Q = dalloc<float>(M * nqh_l * c.hd, s.bytes);
            s.G = dalloc<float>(M * F_l, s.bytes); s.U = dalloc<float>(M * F_l, s.bytes); s.H = dalloc<float>(M * F_l, s.bytes);
            s.QN = dalloc<float>(M * nkh_l * c.dk, s.bytes); s.KN = dalloc<float>(M * nkh_l * c.dk, s.bytes); s.DB = dalloc<float>(M * nvh_l * 2, s.bytes);
            s.XH = dalloc<__half>(M * (size_t) std::max(F_l, std::max(c.D, std::max(Z_l, nqh_l * c.hd))), s.bytes);
            QCK(cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming));
            for (int h = 0; h < 2; ++h) { QCK(cudaEventCreateWithFlags(&s.ev_comp[h], cudaEventDisableTiming)); QCK(cudaEventCreateWithFlags(&s.ev_copy[h], cudaEventDisableTiming)); }
            QCK(cudaStreamCreateWithFlags(&s.cst, cudaStreamNonBlocking));
            s.SR = dalloc<float>((size_t) 2 * SMALL_M * c.D, s.bytes); s.SF = dalloc<unsigned>(2 * SMALL_M, s.bytes);
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            for (int i = 0; i < o.max_checkpoints; ++i) {
                s.ck_conv.push_back(dalloc<float>(conv_elems(), s.bytes));
                s.ck_ssm.push_back(dalloc<float>(ssm_elems(), s.bytes));
            }
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            for (int i = 0; i < o.max_checkpoints; ++i) s.ck_h.push_back(dalloc<float>(c.D, s.bytes));
            s.hlast = dalloc<float>(c.D, s.bytes);
            if (!mtp) continue;
            const size_t ctx = (size_t) o.max_ctx, M = (size_t) o.max_batch;
            s.mkc = dalloc<uint8_t>((size_t) nkv_l * ctx * c.hd, s.bytes); s.mvc = dalloc<uint8_t>((size_t) nkv_l * ctx * c.hd, s.bytes);
            s.mksc = dalloc<__half>((size_t) nkv_l * ctx * c.hd / 32, s.bytes); s.mvsc = dalloc<__half>((size_t) nkv_l * ctx * c.hd / 32, s.bytes);
            s.mx = dalloc<float>(c.D, s.bytes); s.mxn = dalloc<float>(c.D, s.bytes); s.mtmp = dalloc<float>(c.D, s.bytes);
            s.min_ = dalloc<float>(c.D, s.bytes); s.mg = dalloc<float>(c.D, s.bytes);
            s.CIN = dalloc<float>(M * c.D, s.bytes); s.CX = dalloc<float>(M * c.D, s.bytes); s.CXN = dalloc<float>(M * c.D, s.bytes);
            s.CR = dalloc<float>(M * c.D, s.bytes);
            s.vtok = dalloc<int32_t>(VMAX, s.bytes);
            s.Hv = dalloc<float>((size_t) VMAX * c.D, s.bytes);
            s.hist0 = dalloc<float>(conv_elems(), s.bytes); s.ssm0 = dalloc<float>(ssm_elems(), s.bytes);
            s.RQKV = dalloc<float>((size_t) c.n_rec * VMAX * C_l, s.bytes); s.RCONV = dalloc<float>((size_t) c.n_rec * VMAX * C_l, s.bytes);
            s.RQN = dalloc<float>((size_t) c.n_rec * VMAX * nkh_l * c.dk, s.bytes); s.RKN = dalloc<float>((size_t) c.n_rec * VMAX * nkh_l * c.dk, s.bytes);
            s.RDB = dalloc<float>((size_t) c.n_rec * VMAX * nvh_l * 2, s.bytes);
            // partials: fp16 path ns = ceil(K / 1024) splits (head 5, down 9); exact fp32 path K / 512
            s.yp_cap = vf32 ? (size_t) 10 * VMAX * V_l + 17 * VMAX * 2 * F_l
                            : std::max({(size_t) 5 * VMAX * V_l, (size_t) 5 * VMAX * 2 * F_l, (size_t) ((F_l / 32 + 31) / 32) * VMAX * c.D});
            s.vimg = dalloc<uint4>((size_t) qk::VH_MAXSPLIT * 8 * 4 * qk::VH_NCH, s.bytes);
            s.vtsc = dalloc<float>((size_t) qk::VH_MAXSPLIT * 8, s.bytes);
            s.Yp = dalloc<float>(s.yp_cap, s.bytes);
            s.VL = dalloc<float>((size_t) VMAX * V_l, s.bytes);
            s.vam_val = dalloc<float>(VMAX, s.bytes); s.vam_idx = dalloc<int>(VMAX, s.bytes);
            s.VPM = dalloc<float>((size_t) VMAX * nqh_l * qk::ATT_NSPLIT, s.bytes); s.VPL = dalloc<float>((size_t) VMAX * nqh_l * qk::ATT_NSPLIT, s.bytes);
            s.VPO = dalloc<float>((size_t) VMAX * nqh_l * qk::ATT_NSPLIT * c.hd, s.bytes);
        }
        ck_pos.assign(o.max_checkpoints, -1);
        if (o.park_bytes) { QCK(cudaHostAlloc((void**) &park_mem, o.park_bytes, cudaHostAllocPortable)); park_cap = o.park_bytes; }
        QCK(cudaMallocHost(&h_logits, (size_t) c.vocab * 4));
        QCK(cudaMallocHost(&h_am, 16));
        QCK(cudaMallocHost(&h_tk, (size_t) NG * tk_nch() * qk::TKQ_K * 8));
    }

    // ---------------------------------------------------------------- forward (one token)
    void gemv(Shard& s, const DMat* mats, float* const* ys, int n, const float* x, float* const* ys2 = nullptr) {
        // one launch per format group (p3 + f32 rows, Q8_0, Q4_0): each stages x in its own layout
        for (int grp = 0; grp < 3; ++grp) {
            qk::QGemv a{};
            a.x = x; a.K = mats[0].K; a.ksplit = ys2 ? 2 : 1;
            a.start[0] = 0;
            int ns = 0;
            for (int i = 0; i < n; ++i) {
                const DMat& m = mats[i];
                const int g = m.fmt <= 1 ? 0 : m.fmt - 1;
                if (g != grp) continue;
                if (m.K != a.K) throw std::runtime_error("gemv: K mismatch");
                if (ys2 && m.fmt == 1) throw std::runtime_error("gemv: ksplit needs quantized weights");
                a.s[ns] = qk::QSeg{m.A, m.B, m.S, m.Dd, m.F, ys[i], m.rows, m.fmt, ys2 ? ys2[i] : nullptr, m.Q};
                a.start[ns + 1] = a.start[ns] + m.rows;
                ++ns;
            }
            if (!ns) continue;
            a.nseg = ns;
            const int Kp = a.K / a.ksplit;
            const int ncl = (Kp / 32 + 31) / 32;
            const size_t smem = (size_t) Kp * 4;
            const int nb = a.ksplit == 2 ? 168 : 112;
#define QG_LAUNCH(N) \
            if (grp == 0) qk::k_qgemv<N, 0><<<nb, 256, smem, s.st>>>(a); \
            else if (grp == 1) qk::k_qgemv<N, 2><<<nb, 256, smem, s.st>>>(a); \
            else qk::k_qgemv<N, 3><<<nb, 256, smem, s.st>>>(a);
            switch (ncl) {
                case 3: QG_LAUNCH(3) break;
                case 5: QG_LAUNCH(5) break;
                case 10: QG_LAUNCH(10) break;
                default: throw std::runtime_error("gemv: unsupported K " + std::to_string(a.K));
            }
#undef QG_LAUNCH
        }
    }
    void allreduce(int g, const float* w, bool part2_on = false) {
        Shard& s = sh[g];
        Shard& p = sh[1 - g];
        qk::QArArgs a{s.part, part2_on ? s.part2 : nullptr, p.recv, s.recv, p.flag, s.flag, s.step_base, ar_idx, c.D, s.x, s.xn, w, c.eps};
        qk::k_ar_res_norm<<<1, 1024, 0, s.st>>>(a);
    }
    void enqueue_token() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            qk::k_step_begin<<<1, 32, 0, s.st>>>(s.step_base);
            qk::k_embed_q6k<<<1, 256, 0, s.st>>>(s.embed, s.tok, c.D, s.x, s.xn, s.L[0].attn_norm, c.eps);
        }
        ar_idx = 0;
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        for (int l = 0; l < c.n_layer; ++l) {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                Layer& L = s.L[l];
                if (!c.recurrent[l]) {
                    float* ys[3] = {s.qg, s.kk, s.vv};
                    gemv(s, L.in, ys, 3, s.xn);
                    const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
                    qk::AttPrepArgs pa{s.qg, s.kk, s.vv, L.q_norm, L.k_norm, s.q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.pos, nqh_l, nkv_l, c.hd,
                                       c.n_rot, theta_scale, c.eps, o.max_ctx}; pa.rdelta = s.rdelta;
                    qk::k_att_prep<<<nqh_l + nkv_l, 256, 0, s.st>>>(pa);
                    qk::AttArgs aa{s.q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.pm, s.pl, s.po, s.pos, nqh_l, nkv_l, o.max_ctx, 1.f / sqrtf((float) c.hd)};
                    const int G = nqh_l / nkv_l;
                    if (G == 6) qk::k_att<6><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
                    else if (G == 4) qk::k_att<4><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
                    else if (G == 8) qk::k_att<8><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
                    else throw std::runtime_error("unsupported GQA group");
                    qk::k_att_merge<<<nqh_l, 256, 0, s.st>>>(s.pm, s.pl, s.po, s.qg, s.att_out);
                    gemv(s, &L.out, &s.part, 1, s.att_out);
                } else {
                    float* ys[4] = {s.qkv, s.z, s.al, s.be};
                    gemv(s, L.in, ys, 4, s.xn);
                    float* hist = s.conv_hist + (size_t) L.rec_idx * 3 * C_l;
                    qk::k_gdn_conv<<<(C_l + 255) / 256, 256, 0, s.st>>>(s.qkv, hist, L.conv_w, s.conv_out, C_l);
                    qk::GdnArgs ga{s.conv_out, s.z, s.al, s.be, L.dt, L.A, L.ssm_norm, s.ssm + (size_t) L.rec_idx * nvh_l * c.dk * c.dk,
                                   s.gdn_out, nkh_l, nvh_l, c.eps};
                    qk::k_gdn_step<<<nvh_l, 512, 0, s.st>>>(ga);
                    gemv(s, &L.out, &s.part, 1, s.gdn_out);
                }
            }
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); allreduce(g, sh[g].L[l].post_norm); }
            ++ar_idx;
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                Layer& L = s.L[l];
                const DMat gu[2] = {L.gu, ffn_up[g][l]};
                float* ys[2] = {s.gu_out, s.gu_out + F_l};
                gemv(s, gu, ys, 2, s.xn);
                qk::k_swiglu<<<(F_l + 255) / 256, 256, 0, s.st>>>(s.gu_out, s.h, F_l);
                gemv(s, &L.down, &s.part, 1, s.h, &s.part2);
            }
            for (int g = 0; g < NG; ++g) {
                QCK(cudaSetDevice(sh[g].dev));
                allreduce(g, l + 1 < c.n_layer ? sh[g].L[l + 1].attn_norm : sh[g].out_norm, true);
            }
            ++ar_idx;
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            float* y = s.logits;
            gemv(s, &s.head, &y, 1, s.xn);
            qk::k_argmax<<<1, 1024, 0, s.st>>>(s.logits, V_l, g * V_l, s.am_val, s.am_idx);
        }
        if (mtp) mtp_catchup_decode();
        else for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaMemcpyAsync(sh[g].hlast, sh[g].xn, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, sh[g].st)); }
    }
    void run_token(int32_t token, int pos) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.tok, &token, 4, cudaMemcpyHostToDevice, s.st));
            QCK(cudaMemcpyAsync(s.pos, &pos, 4, cudaMemcpyHostToDevice, s.st));
        }
        if (o.graphs) {
            if (!graph_ready) {
                for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaStreamBeginCapture(sh[g].st, cudaStreamCaptureModeRelaxed)); }
                enqueue_token();
                for (int g = 0; g < NG; ++g) {
                    QCK(cudaSetDevice(sh[g].dev));
                    cudaGraph_t gr;
                    QCK(cudaStreamEndCapture(sh[g].st, &gr));
                    QCK(cudaGraphInstantiate(&gexec[g], gr, 0));
                    QCK(cudaGraphDestroy(gr));
                }
                graph_ready = true;
            }
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaGraphLaunch(gexec[g], sh[g].st)); }
        } else {
            enqueue_token();
        }
    }
    void fetch(float* logits) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(h_am + 2 * g, s.am_val, 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(h_am + 2 * g + 1, s.am_idx, 4, cudaMemcpyDeviceToHost, s.st));
            if (logits) QCK(cudaMemcpyAsync(h_logits + (size_t) g * V_l, s.logits, (size_t) V_l * 4, cudaMemcpyDeviceToHost, s.st));
        }
        for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaStreamSynchronize(sh[g].st)); }
        float v0, v1; int i0, i1;
        std::memcpy(&v0, h_am, 4); std::memcpy(&i0, h_am + 1, 4); std::memcpy(&v1, h_am + 2, 4); std::memcpy(&i1, h_am + 3, 4);
        last_am = v1 > v0 ? i1 : i0;
        if (logits) std::memcpy(logits, h_logits, (size_t) c.vocab * 4);
    }
    // ---------------------------------------------------------------- verify GEMV (M <= 8 tokens)
    // default: fp16 HFMA2 (qw_vgemvh.cuh; ~5e-4 relative error per output, like the fp16 prefill GEMMs);
    // QW_VERIFY_F32=1: exact fp32 (k_vgemv), for accuracy comparisons
    const bool vf32 = std::getenv("QW_VERIFY_F32") != nullptr;
    int n_sm = 56;
    template <int FMT, int MT>
    void vgemvh_launch(Shard& s, const qk::VGemvH& a, int total) {
        static int occ = 0;
        const int smem = MT * 4 * qk::VH_NCH * 16;
        if (!occ) { QCK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, qk::k_vgemvh<FMT, MT>, 256, smem)); occ = std::max(occ, 1); }
        const int nblk = std::max(1, std::min((total + 15) / 16, n_sm * occ / a.nsplit));
        qk::k_vgemvh<FMT, MT><<<nblk * a.nsplit, 256, smem, s.st>>>(a);
    }
    template <int FMT>
    void vgemvh_fmt(Shard& s, const qk::VGemvH& a, int total, int M) {
        if (M <= 2) vgemvh_launch<FMT, 2>(s, a, total);
        else if (M <= 4) vgemvh_launch<FMT, 4>(s, a, total);
        else if (M <= 6) vgemvh_launch<FMT, 6>(s, a, total);
        else vgemvh_launch<FMT, 8>(s, a, total);
    }
    void vgemv(Shard& s, const DMat* mats, float* const* ys, int n, const float* X, int ldx, int M) {
        if (vf32) { vgemv_f32(s, mats, ys, n, X, ldx, M); return; }
        const int K = mats[0].K;
        if (K % 256) throw std::runtime_error("vgemv: K not a multiple of 256");
        const int ldc = K / 32, ns = (ldc + qk::VH_NCH - 1) / qk::VH_NCH;
        if (ns > qk::VH_MAXSPLIT) throw std::runtime_error("vgemv: K too large");
        for (int fmt : {0, 2, 3}) {
            qk::VGemvH a{};
            qk::VSumH vs{};
            a.start[0] = 0; vs.start[0] = 0;
            int ns_ = 0;
            for (int i = 0; i < n; ++i) {
                const DMat& m = mats[i];
                if (m.K != K) throw std::runtime_error("vgemv: K mismatch");
                if (m.fmt == 1) {
                    if (fmt == 0) qk::k_gemm_f32<<<dim3(m.rows, M), 256, 0, s.st>>>(m.F, m.rows, X, ldx, K, M, ys[i]);
                    continue;
                }
                if (m.fmt != fmt) continue;
                a.s[ns_] = qk::QSeg{m.A, m.B, m.S, m.Dd, nullptr, nullptr, m.rows, m.fmt, nullptr, m.Q};
                a.y[ns_] = ys[i]; vs.y[ns_] = ys[i];
                a.start[ns_ + 1] = a.start[ns_] + m.rows; vs.start[ns_ + 1] = a.start[ns_ + 1];
                ++ns_;
            }
            if (!ns_) continue;
            const int total = a.start[ns_];
            if ((size_t) ns * M * total > s.yp_cap) throw std::runtime_error("vgemv: partial buffer too small");
            a.nseg = ns_; a.img = s.vimg; a.tsc = s.vtsc; a.K = K; a.nsplit = ns; a.M = M; a.Yp = s.Yp;
            const dim3 sg(ns, M <= 2 ? 2 : M <= 4 ? 4 : M <= 6 ? 6 : 8);
            if (fmt == 0) { qk::k_vstage<0><<<sg, 32, 0, s.st>>>(X, ldx, K, M, ns, s.vimg, s.vtsc); vgemvh_fmt<0>(s, a, total, M); }
            else if (fmt == 2) { qk::k_vstage<2><<<sg, 32, 0, s.st>>>(X, ldx, K, M, ns, s.vimg, s.vtsc); vgemvh_fmt<2>(s, a, total, M); }
            else { qk::k_vstage<3><<<sg, 32, 0, s.st>>>(X, ldx, K, M, ns, s.vimg, s.vtsc); vgemvh_fmt<3>(s, a, total, M); }
            if (ns > 1) {
                vs.nseg = ns_; vs.total = total; vs.M = M; vs.nsplit = ns; vs.Yp = s.Yp;
                qk::k_vsumh<<<dim3((total + 255) / 256, M), 256, 0, s.st>>>(vs);
            }
        }
    }
    void vgemv_f32(Shard& s, const DMat* mats, float* const* ys, int n, const float* X, int ldx, int M) {
        const int K = mats[0].K;
        if (K % 512) throw std::runtime_error("vgemv: K not a multiple of 512");
        const int ks = K / 512;
        const int nb = std::max(ks, (220 / ks) * ks);
        for (int fmt : {0, 2, 3}) {
            qk::VGemv a{};
            qk::VSum vs{};
            a.x = X; a.ldx = ldx; a.K = K; a.ksplit = ks; a.M = M; a.Yp = s.Yp;
            a.start[0] = 0; vs.start[0] = 0;
            int ns = 0;
            for (int i = 0; i < n; ++i) {
                const DMat& m = mats[i];
                if (m.K != K) throw std::runtime_error("vgemv: K mismatch");
                if (m.fmt == 1) {
                    if (fmt == 0) qk::k_gemm_f32<<<dim3(m.rows, M), 256, 0, s.st>>>(m.F, m.rows, X, ldx, K, M, ys[i]);
                    continue;
                }
                if (m.fmt != fmt) continue;
                a.s[ns] = qk::QSeg{m.A, m.B, m.S, m.Dd, nullptr, nullptr, m.rows, m.fmt, nullptr, m.Q};
                a.start[ns + 1] = a.start[ns] + m.rows;
                vs.y[ns] = ys[i]; vs.start[ns + 1] = a.start[ns + 1];
                ++ns;
            }
            if (!ns) continue;
            a.nseg = ns;
            const int total = a.start[ns];
            if ((size_t) ks * M * total > s.yp_cap) throw std::runtime_error("vgemv: partial buffer too small");
#define VG_LAUNCH(F) \
            if (M <= 1) qk::k_vgemv<F, 1, 2><<<nb, 256, 0, s.st>>>(a); \
            else if (M <= 2) qk::k_vgemv<F, 2, 2><<<nb, 256, 0, s.st>>>(a); \
            else if (M <= 4) qk::k_vgemv<F, 4, 2><<<nb, 256, 0, s.st>>>(a); \
            else qk::k_vgemv<F, 8, 1><<<nb, 256, 0, s.st>>>(a);
            if (fmt == 0) { VG_LAUNCH(0) } else if (fmt == 2) { VG_LAUNCH(2) } else { VG_LAUNCH(3) }
#undef VG_LAUNCH
            vs.nseg = ns; vs.total = total; vs.M = M; vs.ksplit = ks; vs.Yp = s.Yp;
            qk::k_vsum<<<(total * M + 255) / 256, 256, 0, s.st>>>(vs);
        }
    }
    void ar_small_to(int M, float* const* X, float* const* XN, const float* const* P, const float* const* w) {
        ++small_seq;
        const int buf = small_seq & 1;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            qk::ArMArgs a{P[g], p.SR, s.SR, p.SF, s.SF, small_seq, buf, c.D, SMALL_M, X[g], XN[g], w[g], c.eps};
            qk::k_ar_res_norm_m<<<M, 256, 0, s.st>>>(a);
        }
    }

    // ---------------------------------------------------------------- MTP
    // KV-only catch-up of the MTP layer for M rows at positions q0 + m: pair (h_{q-1}, x_q) with h_{q-1} = (m == 0 ? h0
    // : Hrows[m - 1]) and x_q = tok[m]. exact: fp32 GEMVs (verify rows), else the fp16 prefill GEMMs.
    void mtp_catchup(int M, int q0, int32_t* const* tok, const float* const* h0, float* const* Hrows, bool exact) {
        float* P[NG]; float* X[NG]; float* XN[NG]; const float* w[NG];
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            if (g == 0) qk::k_embed_q6k_m<<<M, 256, 0, s.st>>>(s.embed, tok[g], c.D, s.CX, s.CIN, s.men, c.eps, img_rows);
            else qk::k_rows_norm<<<M, 256, 0, s.st>>>(h0[g], Hrows[g], M, c.D, s.CIN, s.mhn, c.eps);
            P[g] = s.P;
            if (exact) vgemv(s, &s.MEH, &P[g], 1, s.CIN, c.D, M);
            else pgemm(s, &s.MEH, &P[g], 1, s.CIN, c.D, M);
            QCK(cudaMemsetAsync(s.CX, 0, (size_t) M * c.D * 4, s.st));
            X[g] = s.CX; XN[g] = s.CXN; w[g] = s.ML.attn_norm;
        }
        if (M <= SMALL_M) ar_small_to(M, X, XN, (const float* const*) P, w);
        else {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g]; Shard& p = sh[1 - g];
                QCK(cudaSetDevice(s.dev));
                QCK(cudaMemcpyPeerAsync(p.CR, p.dev, s.P, s.dev, (size_t) M * c.D * 4, s.st));
                QCK(cudaEventRecord(s.ev, s.st));
            }
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g]; Shard& p = sh[1 - g];
                QCK(cudaSetDevice(s.dev));
                QCK(cudaStreamWaitEvent(s.st, p.ev, 0));
                qk::k_res_norm_m<<<M, 256, 0, s.st>>>(s.CX, s.P, nullptr, s.CR, s.CXN, s.ML.attn_norm, c.D, c.eps);
            }
        }
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            float* ys[2] = {s.KK, s.VV};
            if (exact) vgemv(s, &s.ML.in[1], ys, 2, s.CXN, c.D, M);
            else pgemm(s, &s.ML.in[1], ys, 2, s.CXN, c.D, M);
            qk::AttPrepMArgs pa{nullptr, s.KK, s.VV, nullptr, s.ML.k_norm, nullptr, s.mkc, s.mvc, s.mksc, s.mvsc, q0, 0, nkv_l, c.hd,
                                c.n_rot, theta_scale, c.eps, o.max_ctx}; pa.rdelta = s.rdelta; if (rpos_on && !exact) { pa.rpos = s.rpos; pa.rsec = rsec_packed(); }
            qk::k_att_prep_m<<<dim3(M, nkv_l), 256, 0, s.st>>>(pa);
        }
    }
    // single-row catch-up inside the decode graph: pair (hlast, tok) at *pos, then hlast = xn
    void mtp_catchup_decode() {
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            if (g == 0) qk::k_embed_q6k<<<1, 256, 0, s.st>>>(s.embed, s.tok, c.D, s.mtmp, s.min_, s.men, c.eps);
            else qk::k_rows_norm<<<1, 256, 0, s.st>>>(s.hlast, nullptr, 1, c.D, s.min_, s.mhn, c.eps);
            float* y = s.part;
            gemv(s, &s.MEH, &y, 1, s.min_);
            QCK(cudaMemsetAsync(s.mx, 0, (size_t) c.D * 4, s.st));
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            qk::QArArgs a{s.part, nullptr, p.recv, s.recv, p.flag, s.flag, s.step_base, ar_idx, c.D, s.mx, s.mxn, s.ML.attn_norm, c.eps};
            qk::k_ar_res_norm<<<1, 1024, 0, s.st>>>(a);
        }
        ++ar_idx;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            float* ys[2] = {s.kk, s.vv};
            gemv(s, &s.ML.in[1], ys, 2, s.mxn);
            qk::AttPrepArgs pa{nullptr, s.kk, s.vv, nullptr, s.ML.k_norm, nullptr, s.mkc, s.mvc, s.mksc, s.mvsc, s.pos, 0, nkv_l, c.hd,
                               c.n_rot, theta_scale, c.eps, o.max_ctx}; pa.rdelta = s.rdelta;
            qk::k_att_prep<<<nkv_l, 256, 0, s.st>>>(pa);
            QCK(cudaMemcpyAsync(s.hlast, s.xn, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
        }
    }
    // one draft step (eager): MTP layer at position q for (h, token *tok) -> draft hidden in mg (also the next step's h),
    // argmax of its logits in am_val / am_idx
    void mtp_step(int q, const float* const* h, int32_t* const* tok, bool topk = false) {
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.pos, &q, 4, cudaMemcpyHostToDevice, s.st));
            qk::k_step_begin<<<1, 32, 0, s.st>>>(s.step_base);
            if (g == 0) qk::k_embed_q6k<<<1, 256, 0, s.st>>>(s.embed, tok[g], c.D, s.mtmp, s.min_, s.men, c.eps);
            else qk::k_rows_norm<<<1, 256, 0, s.st>>>(h[g], nullptr, 1, c.D, s.min_, s.mhn, c.eps);
            float* y = s.part;
            gemv(s, &s.MEH, &y, 1, s.min_);
            QCK(cudaMemsetAsync(s.mx, 0, (size_t) c.D * 4, s.st));
        }
        int idx = 0;
        auto ar = [&](const float* const* w, bool p2) {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g]; Shard& p = sh[1 - g];
                QCK(cudaSetDevice(s.dev));
                qk::QArArgs a{s.part, p2 ? s.part2 : nullptr, p.recv, s.recv, p.flag, s.flag, s.step_base, idx, c.D, s.mx, s.mxn, w[g], c.eps};
                qk::k_ar_res_norm<<<1, 1024, 0, s.st>>>(a);
            }
            ++idx;
        };
        const float* w[NG];
        for (int g = 0; g < NG; ++g) w[g] = sh[g].ML.attn_norm;
        ar(w, false);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            Layer& L = s.ML;
            float* ys[3] = {s.qg, s.kk, s.vv};
            gemv(s, L.in, ys, 3, s.mxn);
            qk::AttPrepArgs pa{s.qg, s.kk, s.vv, L.q_norm, L.k_norm, s.q, s.mkc, s.mvc, s.mksc, s.mvsc, s.pos, nqh_l, nkv_l, c.hd,
                               c.n_rot, theta_scale, c.eps, o.max_ctx}; pa.rdelta = s.rdelta;
            qk::k_att_prep<<<nqh_l + nkv_l, 256, 0, s.st>>>(pa);
            qk::AttArgs aa{s.q, s.mkc, s.mvc, s.mksc, s.mvsc, s.pm, s.pl, s.po, s.pos, nqh_l, nkv_l, o.max_ctx, 1.f / sqrtf((float) c.hd)};
            const int G = nqh_l / nkv_l;
            if (G == 6) qk::k_att<6><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
            else if (G == 4) qk::k_att<4><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
            else qk::k_att<8><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
            qk::k_att_merge<<<nqh_l, 256, 0, s.st>>>(s.pm, s.pl, s.po, s.qg, s.att_out);
            gemv(s, &L.out, &s.part, 1, s.att_out);
            w[g] = L.post_norm;
        }
        ar(w, false);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            const DMat gu[2] = {s.ML.gu, s.MUP};
            float* ys[2] = {s.gu_out, s.gu_out + F_l};
            gemv(s, gu, ys, 2, s.mxn);
            qk::k_swiglu<<<(F_l + 255) / 256, 256, 0, s.st>>>(s.gu_out, s.h, F_l);
            gemv(s, &s.ML.down, &s.part, 1, s.h, &s.part2);
            w[g] = s.msh;
        }
        ar(w, true);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.mg, s.mxn, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
            float* y = s.logits;
            gemv(s, &s.head, &y, 1, s.mxn);
            if (topk) qk::k_topk_chunk<<<tk_nch(), 256, 0, s.st>>>(s.logits, V_l, g * V_l, s.tkv, s.tki);
            else qk::k_argmax<<<1, 1024, 0, s.st>>>(s.logits, V_l, g * V_l, s.am_val, s.am_idx);
        }
    }
    // one draft step with candidates: token `t` at pos + i (i == 0: after hlast, else after the previous draft step);
    // out = the k best (logit, id) of the MTP logits, descending
    void draft_topk(int32_t t, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out) {
        const float* h[NG]; int32_t* tk[NG];
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.vtok + i, &t, 4, cudaMemcpyHostToDevice, s.st));
            h[g] = i == 0 ? s.hlast : s.mg;
            tk[g] = s.vtok + i;
        }
        mtp_step(pos + i, h, tk, true);
        const size_t nc = (size_t) tk_nch() * qk::TKQ_K;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(h_tk + 2 * nc * g, s.tkv, nc * 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(h_tk + 2 * nc * g + nc, s.tki, nc * 4, cudaMemcpyDeviceToHost, s.st));
        }
        sync_all();
        out.clear();
        for (int g = 0; g < NG; ++g) {
            const float* v = h_tk + 2 * nc * g; const int32_t* id = (const int32_t*) (h_tk + 2 * nc * g + nc);
            for (size_t j = 0; j < nc; ++j) if (v[j] > -1e38f) out.emplace_back(v[j], id[j]);
        }
        k = std::min<int>(k, (int) out.size());
        std::partial_sort(out.begin(), out.begin() + k, out.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        out.resize(k);
    }
    int32_t read_argmax() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(h_am + 2 * g, s.am_val, 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(h_am + 2 * g + 1, s.am_idx, 4, cudaMemcpyDeviceToHost, s.st));
        }
        sync_all();
        float v0, v1; int i0, i1;
        std::memcpy(&v0, h_am, 4); std::memcpy(&i0, h_am + 1, 4); std::memcpy(&v1, h_am + 2, 4); std::memcpy(&i1, h_am + 3, 4);
        return v1 > v0 ? i1 : i0;
    }
    void draft(int32_t anchor, int pos, int nd, int32_t* drafts) {
        int32_t t = anchor;
        for (int i = 0; i < nd; ++i) {
            const float* h[NG]; int32_t* tk[NG];
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                QCK(cudaMemcpyAsync(s.vtok + i, &t, 4, cudaMemcpyHostToDevice, s.st));
                h[g] = i == 0 ? s.hlast : s.mg;
                tk[g] = s.vtok + i;
            }
            mtp_step(pos + i, h, tk);
            t = drafts[i] = read_argmax();
        }
    }

    // ---------------------------------------------------------------- verify: M tokens at [pos, pos + M), fp32
    std::vector<float> vlog_host;
    void verify_fwd(const int32_t* toks, int M, int pos, float* logits, int32_t* argmax) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.hist0, s.conv_hist, conv_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.ssm0, s.ssm, ssm_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.tok_m, toks, (size_t) M * 4, cudaMemcpyHostToDevice, s.st));
            QCK(cudaMemcpyAsync(s.vtok, toks, (size_t) M * 4, cudaMemcpyHostToDevice, s.st));
            QCK(cudaMemcpyAsync(s.pos, &pos, 4, cudaMemcpyHostToDevice, s.st));
            qk::k_embed_q6k_m<<<M, 256, 0, s.st>>>(s.embed, s.tok_m, c.D, s.X, s.XN, s.L[0].attn_norm, c.eps);
        }
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        float* X[NG]; float* XN[NG]; const float* P[NG]; const float* w[NG];
        for (int g = 0; g < NG; ++g) { X[g] = sh[g].X; XN[g] = sh[g].XN; P[g] = sh[g].P; }
        for (int l = 0; l < c.n_layer; ++l) {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                Layer& L = s.L[l];
                if (!c.recurrent[l]) {
                    float* ys[3] = {s.QG, s.KK, s.VV};
                    vgemv(s, L.in, ys, 3, s.XN, c.D, M);
                    const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
                    qk::AttPrepMArgs pa{s.QG, s.KK, s.VV, L.q_norm, L.k_norm, s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, pos, nqh_l, nkv_l, c.hd,
                                        c.n_rot, theta_scale, c.eps, o.max_ctx}; pa.rdelta = s.rdelta;
                    qk::k_att_prep_m<<<dim3(M, nqh_l + nkv_l), 256, 0, s.st>>>(pa);
                    // split-K attention per token (keys [0, pos + m]), partials in the prefill buffers
                    qk::AttArgs aa{s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.VPM, s.VPL, s.VPO, s.pos, nqh_l, nkv_l, o.max_ctx, 1.f / sqrtf((float) c.hd)};
                    const int G = nqh_l / nkv_l;
                    const dim3 ag(nkv_l, qk::ATT_NSPLIT, M);
                    if (G == 6) qk::k_att<6><<<ag, 128, 0, s.st>>>(aa);
                    else if (G == 4) qk::k_att<4><<<ag, 128, 0, s.st>>>(aa);
                    else qk::k_att<8><<<ag, 128, 0, s.st>>>(aa);
                    qk::k_att_merge<<<dim3(nqh_l, M), 256, 0, s.st>>>(s.VPM, s.VPL, s.VPO, s.QG, s.Y);
                    vgemv(s, &L.out, &s.P, 1, s.Y, nqh_l * c.hd, M);
                } else {
                    const int ri = L.rec_idx;
                    float* QKV = s.RQKV + (size_t) ri * VMAX * C_l; float* CONV = s.RCONV + (size_t) ri * VMAX * C_l;
                    float* QN = s.RQN + (size_t) ri * VMAX * nkh_l * c.dk; float* KN = s.RKN + (size_t) ri * VMAX * nkh_l * c.dk;
                    float* DB = s.RDB + (size_t) ri * VMAX * nvh_l * 2;
                    float* ys[4] = {QKV, s.Z, s.AL, s.BE};
                    vgemv(s, L.in, ys, 4, s.XN, c.D, M);
                    float* hist = s.conv_hist + (size_t) ri * 3 * C_l;
                    qk::k_gdn_conv_m<<<(C_l + 127) / 128, 128, 0, s.st>>>(QKV, hist, L.conv_w, CONV, C_l, M);
                    qk::GdnPrepArgs gp{CONV, s.AL, s.BE, L.dt, L.A, QN, KN, (float2*) DB, nkh_l, nvh_l, C_l, c.eps};
                    qk::k_gdn_prep_m<<<dim3(M, nkh_l), 128, 0, s.st>>>(gp);
                    qk::GdnScan2Args g2{QN, KN, (const float2*) DB, CONV, s.ssm + (size_t) ri * nvh_l * c.dk * c.dk, s.Y, nkh_l, nvh_l, C_l, M, 0, nullptr};
                    qk::k_gdn_scan2<<<nvh_l, 512, 0, s.st>>>(g2);
                    qk::k_gdn_out_m<<<dim3(M, nvh_l), 128, 0, s.st>>>(s.Y, s.Z, L.ssm_norm, s.Y, nvh_l, c.eps);
                    vgemv(s, &L.out, &s.P, 1, s.Y, Z_l, M);
                }
                w[g] = L.post_norm;
            }
            ar_small_to(M, X, XN, P, w);
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                Layer& L = s.L[l];
                const DMat gu[2] = {L.gu, ffn_up[g][l]};
                float* ys[2] = {s.G, s.U};
                vgemv(s, gu, ys, 2, s.XN, c.D, M);
                const size_t cnt = (size_t) M * F_l;
                qk::k_swiglu_m<<<(unsigned) ((cnt + 255) / 256), 256, 0, s.st>>>(s.G, s.U, s.H, cnt);
                vgemv(s, &L.down, &s.P, 1, s.H, F_l, M);
                w[g] = l + 1 < c.n_layer ? s.L[l + 1].attn_norm : s.out_norm;
            }
            ar_small_to(M, X, XN, P, w);
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.Hv, s.XN, (size_t) M * c.D * 4, cudaMemcpyDeviceToDevice, s.st));
            float* y = s.VL;
            vgemv(s, &s.head, &y, 1, s.XN, c.D, M);
            for (int m = 0; m < M; ++m) qk::k_argmax<<<1, 1024, 0, s.st>>>(s.VL + (size_t) m * V_l, V_l, g * V_l, s.vam_val + m, s.vam_idx + m);
        }
        // results
        std::vector<float> vv(NG * VMAX); std::vector<int> vi(NG * VMAX);
        if (logits) vlog_host.resize((size_t) NG * M * V_l);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(vv.data() + g * VMAX, s.vam_val, M * 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(vi.data() + g * VMAX, s.vam_idx, M * 4, cudaMemcpyDeviceToHost, s.st));
            if (logits) QCK(cudaMemcpyAsync(vlog_host.data() + (size_t) g * M * V_l, s.VL, (size_t) M * V_l * 4, cudaMemcpyDeviceToHost, s.st));
        }
        sync_all();
        for (int m = 0; m < M; ++m) argmax[m] = vv[VMAX + m] > vv[m] ? vi[VMAX + m] : vi[m];
        if (logits)
            for (int m = 0; m < M; ++m)
                for (int g = 0; g < NG; ++g)
                    std::memcpy(logits + (size_t) m * c.vocab + (size_t) g * V_l, vlog_host.data() + ((size_t) g * M + m) * V_l, (size_t) V_l * 4);
        v_pos = pos; v_M = M;
        std::memcpy(v_toks, toks, (size_t) M * 4);
        last_am = argmax[M - 1];
    }
    // accept the first n verified tokens: recurrent state replayed for them, MTP KV caught up, hlast = their last hidden
    void commit_n(int n) {
        if (n < v_M) {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                QCK(cudaMemcpyAsync(s.conv_hist, s.hist0, conv_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
                QCK(cudaMemcpyAsync(s.ssm, s.ssm0, ssm_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
                for (int l = 0; l < c.n_layer; ++l) {
                    if (!c.recurrent[l]) continue;
                    const Layer& L = s.L[l];
                    const int ri = L.rec_idx;
                    const float* QKV = s.RQKV + (size_t) ri * VMAX * C_l; const float* CONV = s.RCONV + (size_t) ri * VMAX * C_l;
                    const float* QN = s.RQN + (size_t) ri * VMAX * nkh_l * c.dk; const float* KN = s.RKN + (size_t) ri * VMAX * nkh_l * c.dk;
                    const float* DB = s.RDB + (size_t) ri * VMAX * nvh_l * 2;
                    float* hist = s.conv_hist + (size_t) ri * 3 * C_l;
                    qk::k_gdn_conv_m<<<(C_l + 127) / 128, 128, 0, s.st>>>(QKV, hist, L.conv_w, s.CONV, C_l, n);
                    qk::GdnScan2Args g2{QN, KN, (const float2*) DB, CONV, s.ssm + (size_t) ri * nvh_l * c.dk * c.dk, s.Y, nkh_l, nvh_l, C_l, n, 0, nullptr};
                    qk::k_gdn_scan2<<<nvh_l, 512, 0, s.st>>>(g2);
                }
            }
        }
        if (mtp) {
            int32_t* tk[NG]; const float* h0[NG]; float* hr[NG];
            for (int g = 0; g < NG; ++g) { tk[g] = sh[g].vtok; h0[g] = sh[g].hlast; hr[g] = sh[g].Hv; }
            mtp_catchup(n, v_pos, tk, h0, hr, true);
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.hlast, s.Hv + (size_t) (n - 1) * c.D, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.xn, s.hlast, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
        }
        v_M = 0;
    }

    // ---------------------------------------------------------------- prefill (batched forward of a chunk)
    void pgemm(Shard& s, const DMat* mats, float* const* ys, int n, const float* X, int ldx, int M) {
        static const int ver = std::getenv("QW_PGEMM") ? std::atoi(std::getenv("QW_PGEMM")) : 4;
        bool converted = false;
        for (int fmt : {0, 2, 3}) {
            qk::PGemm a{};
            a.x = X; a.ldx = ldx; a.K = mats[0].K; a.M = M;
            int tiles = 0, np = 0;
            for (int i = 0; i < n; ++i) {
                const DMat& m = mats[i];
                if (m.K != a.K) throw std::runtime_error("pgemm: K mismatch");
                if (m.fmt == 1) {   // small f32 matrix
                    if (fmt == 0) qk::k_gemm_f32<<<dim3(m.rows, M), 256, 0, s.st>>>(m.F, m.rows, X, ldx, m.K, M, ys[i]);
                    continue;
                }
                if (m.fmt != fmt) continue;
                a.s[np] = qk::PSeg{m.A, m.B, m.S, m.Dd, ys[i], m.rows, tiles, m.Q, m.tsc};
                tiles += (m.rows + qk::PG_BN - 1) / qk::PG_BN;
                ++np;
            }
            a.nseg = np;
            if (!np) continue;
            const dim3 grid(tiles, (M + qk::PG_BM - 1) / qk::PG_BM);
            const dim3 grid4(tiles, (M + 127) / 128);
            if (ver == 1 && fmt == 0) { qk::k_pgemm<<<grid, 256, 0, s.st>>>(a); continue; }
            if (!converted) {
                const size_t nx = (size_t) M * ldx;
                qk::k_to_half<<<(unsigned) ((nx / 4 + 255) / 256 + 1), 256, 0, s.st>>>(X, s.XH, nx);
                converted = true;
            }
#define PG_LAUNCH(F) \
            if (M <= 16) qk::k_pgemm_s<F><<<dim3(tiles, 1), 256, 0, s.st>>>(a, s.XH); \
            else if (M <= 64) qk::k_pgemm2<32, F><<<grid, 256, 0, s.st>>>(a, s.XH); \
            else qk::k_pgemm4<64, F><<<grid4, 256, 0, s.st>>>(a, s.XH);
            if (fmt == 0) { PG_LAUNCH(0) } else if (fmt == 2) { PG_LAUNCH(2) } else { PG_LAUNCH(3) }
#undef PG_LAUNCH
        }
    }
    // ---- two-half pipelined all-reduce: the partial of rows [r0, r0 + n) goes to the peer on the copy stream while the
    // compute stream continues with the other half.
    void ar_send(int g, int h, int r0, int n, int k) {
        Shard& s = sh[g]; Shard& p = sh[1 - g];
        QCK(cudaEventRecord(s.ev_comp[h], s.st));
        QCK(cudaStreamWaitEvent(s.cst, s.ev_comp[h], 0));
        QCK(cudaMemcpyPeerAsync(p.R[k & 1] + (size_t) r0 * c.D, p.dev, s.P + (size_t) r0 * c.D, s.dev, (size_t) n * c.D * 4, s.cst));
        QCK(cudaEventRecord(s.ev_copy[h], s.cst));
    }
    void ar_recv(int g, int h, int r0, int n, const float* w, int k) {
        Shard& s = sh[g]; Shard& p = sh[1 - g];
        QCK(cudaStreamWaitEvent(s.st, p.ev_copy[h], 0));
        const size_t o = (size_t) r0 * c.D;
        qk::k_res_norm_m<<<n, 256, 0, s.st>>>(s.X + o, s.P + o, nullptr, s.R[k & 1] + o, s.XN + o, w, c.D, c.eps);
    }
    // token mixer of layer l for rows [r0, r0 + n) of the chunk (positions pos0 + r0 ...); result in P
    int snap_rel = -1, snap_slot = -1;   // snapshot of the recurrent state after chunk row snap_rel (prefill_chunk)
    void mixer(int g, int l, int r0, int n, int pos0) {
        // snapshot in this half: after (snap_rel - r0) of its n tokens
        const int sr = snap_rel - r0;
        const bool snap = snap_slot >= 0 && sr > 0 && sr <= n;
        Shard& s = sh[g];
        Layer& L = s.L[l];
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        const float* xn = s.XN + (size_t) r0 * c.D;
        float* P = s.P + (size_t) r0 * c.D;
        if (!c.recurrent[l]) {
            float* ys[3] = {s.QG, s.KK, s.VV};
            pgemm(s, L.in, ys, 3, xn, c.D, n);
            const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
            qk::AttPrepMArgs pa{s.QG, s.KK, s.VV, L.q_norm, L.k_norm, s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, pos0 + r0, nqh_l, nkv_l, c.hd,
                                c.n_rot, theta_scale, c.eps, o.max_ctx}; pa.rdelta = s.rdelta; if (rpos_on) { pa.rpos = s.rpos + (size_t) 3 * r0; pa.rsec = rsec_packed(); }
            qk::k_att_prep_m<<<dim3(n, nqh_l + nkv_l), 256, 0, s.st>>>(pa);
            qk::FAttnArgs fa{s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.QG, s.Y, pos0 + r0, n, nqh_l, nkv_l, o.max_ctx, 1.f / sqrtf((float) c.hd)};
            qk::k_fattn<<<dim3((n + qk::FA_BQ - 1) / qk::FA_BQ, nqh_l), 128, 0, s.st>>>(fa);
            pgemm(s, &L.out, &P, 1, s.Y, nqh_l * c.hd, n);
        } else {
            float* ys[4] = {s.QKV, s.Z, s.AL, s.BE};
            pgemm(s, L.in, ys, 4, xn, c.D, n);
            float* hist = s.conv_hist + (size_t) L.rec_idx * 3 * C_l;
            qk::k_gdn_conv_m<<<(C_l + 127) / 128, 128, 0, s.st>>>(s.QKV, hist, L.conv_w, s.CONV, C_l, n,
                                                                    snap ? sr : 0, snap ? s.ck_conv[snap_slot] + (size_t) L.rec_idx * 3 * C_l : nullptr);
            float* S = s.ssm + (size_t) L.rec_idx * nvh_l * c.dk * c.dk;
            {
                qk::GdnPrepArgs gp{s.CONV, s.AL, s.BE, L.dt, L.A, s.QN, s.KN, (float2*) s.DB, nkh_l, nvh_l, C_l, c.eps};
                qk::k_gdn_prep_m<<<dim3(n, nkh_l), 128, 0, s.st>>>(gp);
                qk::GdnScan2Args g2{s.QN, s.KN, (const float2*) s.DB, s.CONV, S, s.Y, nkh_l, nvh_l, C_l, n,
                                    snap ? sr : 0, snap ? s.ck_ssm[snap_slot] + (size_t) L.rec_idx * nvh_l * c.dk * c.dk : nullptr};
                qk::k_gdn_scan2<<<nvh_l, 512, 0, s.st>>>(g2);
                qk::k_gdn_out_m<<<dim3(n, nvh_l), 128, 0, s.st>>>(s.Y, s.Z, L.ssm_norm, s.Y, nvh_l, c.eps);
            }
            pgemm(s, &L.out, &P, 1, s.Y, Z_l, n);
        }
    }
    void ffn(int g, int l, int r0, int n) {
        Shard& s = sh[g];
        Layer& L = s.L[l];
        const DMat gu[2] = {L.gu, ffn_up[g][l]};
        float* ys[2] = {s.G, s.U};
        pgemm(s, gu, ys, 2, s.XN + (size_t) r0 * c.D, c.D, n);
        const size_t cnt = (size_t) n * F_l;
        qk::k_swiglu_m<<<(unsigned) ((cnt + 255) / 256), 256, 0, s.st>>>(s.G, s.U, s.H, cnt);
        float* P = s.P + (size_t) r0 * c.D;
        pgemm(s, &L.down, &P, 1, s.H, F_l, n);
    }
    void ar_small(int M, const float* const* w) {
        ++small_seq;
        const int buf = small_seq & 1;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            qk::ArMArgs a{s.P, p.SR, s.SR, p.SF, s.SF, small_seq, buf, c.D, SMALL_M, s.X, s.XN, w[g], c.eps};
            qk::k_ar_res_norm_m<<<M, 256, 0, s.st>>>(a);
        }
    }
    void prefill_small(int M, int pos0) {
        const float* w[NG];
        for (int l = 0; l < c.n_layer; ++l) {
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); mixer(g, l, 0, M, pos0); w[g] = sh[g].L[l].post_norm; }
            ar_small(M, w);
            for (int g = 0; g < NG; ++g) {
                QCK(cudaSetDevice(sh[g].dev)); ffn(g, l, 0, M);
                w[g] = l + 1 < c.n_layer ? sh[g].L[l + 1].attn_norm : sh[g].out_norm;
            }
            ar_small(M, w);
        }
        finish_chunk(M);
    }
    int chunk_pos0 = 0;
    // pictures: rows read by tokens < 0, and the current chunk's M-RoPE positions (host, [M][3]) when rpos_on
    const float* img_rows = nullptr;
    const int32_t* chunk_rpos = nullptr;
    bool rpos_on = false;
    int rsec_packed() const { return c.rope_sec[0] | (c.rope_sec[1] << 8) | (c.rope_sec[2] << 16); }
    void set_rope_delta(int d) {
        for (int g = 0; g < NG; ++g) {
            QCK(cudaSetDevice(sh[g].dev));
            QCK(cudaMemcpyAsync(sh[g].rdelta, &d, 4, cudaMemcpyHostToDevice, sh[g].st));
            QCK(cudaStreamSynchronize(sh[g].st));
        }
    }
    void finish_chunk(int M) {
        if (mtp) {
            int32_t* tk[NG]; const float* h0[NG]; float* hr[NG];
            for (int g = 0; g < NG; ++g) { tk[g] = sh[g].tok_m; h0[g] = sh[g].hlast; hr[g] = sh[g].XN; }
            mtp_catchup(M, chunk_pos0, tk, h0, hr, false);
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.hlast, s.XN + (size_t) (M - 1) * c.D, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.xn, s.XN + (size_t) (M - 1) * c.D, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
            float* y = s.logits;
            gemv(s, &s.head, &y, 1, s.xn);
            qk::k_argmax<<<1, 1024, 0, s.st>>>(s.logits, V_l, g * V_l, s.am_val, s.am_idx);
        }
    }
    void prefill_chunk(const int32_t* tokens, int M, int pos0) {
        chunk_pos0 = pos0;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.tok_m, tokens, (size_t) M * 4, cudaMemcpyHostToDevice, s.st));
            if (rpos_on) QCK(cudaMemcpyAsync(s.rpos, chunk_rpos, (size_t) M * 3 * 4, cudaMemcpyHostToDevice, s.st));
            qk::k_embed_q6k_m<<<M, 256, 0, s.st>>>(s.embed, s.tok_m, c.D, s.X, s.XN, s.L[0].attn_norm, c.eps, img_rows);
        }
        if (M <= SMALL_M) { prefill_small(M, pos0); return; }
        // halves
        const int nh = 2;
        int hr0[2], hn[2];
        hr0[0] = 0; hn[0] = nh == 2 ? ((M / 2 + 63) / 64) * 64 : M;
        if (nh == 2) { hr0[1] = hn[0]; hn[1] = M - hn[0]; }
        // Schedule (per half h, in order): [residual+norm of the previous all-reduce k] -> op -> send (all-reduce k+1).
        // All waits of all-reduce k (both GPUs) are enqueued before any send of k+1 reuses the per-half events.
        int k = -1;   // index of the last all-reduce sent
        auto stage = [&](auto op, auto wfn) {
            for (int h = 0; h < nh; ++h) {
                if (k >= 0) for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); ar_recv(g, h, hr0[h], hn[h], wfn(g), k); }
                for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); op(g, h); ar_send(g, h, hr0[h], hn[h], k + 1); }
            }
            ++k;
        };
        for (int l = 0; l < c.n_layer; ++l) {
            // the norm applied when receiving all-reduce k is that of the op that follows it
            stage([&](int g, int h) { mixer(g, l, hr0[h], hn[h], pos0); }, [&](int g) { return (const float*) sh[g].L[l].attn_norm; });
            stage([&](int g, int h) { ffn(g, l, hr0[h], hn[h]); }, [&](int g) { return (const float*) sh[g].L[l].post_norm; });
        }
        for (int h = 0; h < nh; ++h)
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); ar_recv(g, h, hr0[h], hn[h], sh[g].out_norm, k); }
        finish_chunk(M);
    }
    size_t conv_elems() const { return (size_t) c.n_rec * 3 * C_l; }
    size_t ssm_elems() const { return (size_t) c.n_rec * nvh_l * c.dk * c.dk; }
    size_t kv_row_elems() const { return (size_t) c.hd; }
    void sync_all() { for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaStreamSynchronize(sh[g].st)); } }
    void save_ckpt(int slot, int pos) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.ck_conv[slot], s.conv_hist, conv_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.ck_ssm[slot], s.ssm, ssm_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.ck_h[slot], s.hlast, (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
        }
        ck_pos[slot] = pos;
    }
    void restore_ckpt(int slot) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.conv_hist, s.ck_conv[slot], conv_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.ssm, s.ck_ssm[slot], ssm_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
            QCK(cudaMemcpyAsync(s.hlast, s.ck_h[slot], (size_t) c.D * 4, cudaMemcpyDeviceToDevice, s.st));
        }
        v_M = 0;
    }
    size_t park_gpu_bytes(int pos) const {   // per GPU: conv + ssm + hlast + K and V rows [0, pos) of every attention layer (+ MTP)
        return (conv_elems() + ssm_elems() + c.D) * 4 + (size_t) (c.n_attn + (mtp ? 1 : 0)) * nkv_l * 2 * pos * (c.hd + c.hd / 32 * 2);   // 8-bit rows + scales
    }
    // copy between the device state (checkpoint slot + KV rows) and host memory at `host`; to_host: device -> host
    void park_copy(int slot, int pos, uint8_t* host, bool to_host) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            uint8_t* h = host + (size_t) g * park_gpu_bytes(pos);
            auto cp = [&](void* dev, size_t n) {
                if (to_host) QCK(pio.copy(h, dev, n, s.st));
                else QCK(pio.copy(dev, h, n, s.st));
                h += n;
            };
            cp(to_host ? s.ck_conv[slot] : s.conv_hist, conv_elems() * 4);
            cp(to_host ? s.ck_ssm[slot] : s.ssm, ssm_elems() * 4);
            cp(to_host ? s.ck_h[slot] : s.hlast, (size_t) c.D * 4);
            for (int la = 0; la < c.n_attn; ++la)
                for (int hh = 0; hh < nkv_l; ++hh) {
                    const size_t base = ((size_t) la * nkv_l + hh) * o.max_ctx * c.hd;
                    cp(s.kc + base, (size_t) pos * c.hd);
                    cp(s.vc + base, (size_t) pos * c.hd);
                    cp(s.ksc + base / 32, (size_t) pos * c.hd / 32 * 2);
                    cp(s.vsc + base / 32, (size_t) pos * c.hd / 32 * 2);
                }
            if (mtp)
                for (int hh = 0; hh < nkv_l; ++hh) {
                    const size_t base = (size_t) hh * o.max_ctx * c.hd;
                    cp(s.mkc + base, (size_t) pos * c.hd);
                    cp(s.mvc + base, (size_t) pos * c.hd);
                    cp(s.mksc + base / 32, (size_t) pos * c.hd / 32 * 2);
                    cp(s.mvsc + base / 32, (size_t) pos * c.hd / 32 * 2);
                }
        }
        sync_all();
    }
    // first-fit allocation in the pool, evicting least recently used records
    bool park_alloc(size_t size, size_t& off) {
        if (size > park_cap) return false;
        for (;;) {
            std::sort(parked.begin(), parked.end(), [](const ParkRec& a, const ParkRec& b) { return a.off < b.off; });
            size_t cur = 0;
            for (const ParkRec& r : parked) { if (r.off - cur >= size) { off = cur; return true; } cur = r.off + r.size; }
            if (park_cap - cur >= size) { off = cur; return true; }
            if (!park_evict || parked.empty()) return false;
            auto lru = std::min_element(parked.begin(), parked.end(), [](const ParkRec& a, const ParkRec& b) { return a.used < b.used; });
            parked.erase(lru);
        }
    }
    int park(int slot) {
        if (!park_mem || slot < 0 || slot >= (int) ck_pos.size() || ck_pos[slot] < 0) return 0;
        const int pos = ck_pos[slot];
        const size_t size = NG * park_gpu_bytes(pos);
        size_t off;
        if (!park_alloc(size, off)) return 0;
        park_copy(slot, pos, park_mem + off, true);
        const int id = park_next++;
        parked.push_back(ParkRec{id, pos, off, size, ++park_tick});
        return id;
    }
    // SSD tier: checkpoint slot -> record file / record file -> live state (same layout as a pool record)
    void park_file(int slot, const std::string& path, int& pos, size_t& bytes) {
        if (slot < 0 || slot >= (int) ck_pos.size() || ck_pos[slot] < 0) throw std::runtime_error("no such checkpoint");
        pos = ck_pos[slot];
        bytes = NG * park_gpu_bytes(pos);
        pio.open(path, bytes, true);
        try { park_copy(slot, pos, (uint8_t*) pio.base, true); } catch (...) { pio.close(); throw; }
        pio.close();
    }
    void unpark_file(const std::string& path, int pos, size_t bytes) {
        if (bytes != NG * park_gpu_bytes(pos)) throw std::runtime_error("record does not match this model");
        pio.open(path, bytes, false);
        try { park_copy(0, pos, (uint8_t*) pio.base, false); } catch (...) { pio.close(); throw; }
        pio.close();
        v_M = 0;
    }
    bool unpark(int id, int& pos) {
        for (ParkRec& r : parked)
            if (r.id == id) {
                park_copy(0, r.pos, park_mem + r.off, false);
                v_M = 0;
                r.used = ++park_tick;
                pos = r.pos;
                return true;
            }
        return false;
    }
    void reset() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaStreamSynchronize(s.st));
            QCK(cudaMemset(s.conv_hist, 0, (size_t) c.n_rec * 3 * C_l * 4));
            QCK(cudaMemset(s.hlast, 0, (size_t) c.D * 4));
            QCK(cudaMemset(s.ssm, 0, (size_t) c.n_rec * nvh_l * c.dk * c.dk * 4));
        }
    }
};

QwEngine::QwEngine() : p_(new Impl) {}
QwEngine::~QwEngine() = default;
bool QwEngine::load(const std::string& path, const QwOpts& opts, std::string& err) { return p_->load(path, opts, err); }
const QwConfig& QwEngine::config() const { return p_->c; }
bool QwEngine::decode(int32_t token, int pos, float* logits, std::string& err) {
    if (pos >= p_->o.max_ctx) { err = "context full"; return false; }
    try { p_->run_token(token, pos); p_->fetch(logits); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool QwEngine::prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err, int snap_pos, int snap_slot,
                       const int32_t* rpos) {
    if (n <= 0) return true;
    if (pos + n > p_->o.max_ctx) { err = "context full"; return false; }
    const bool snap = snap_slot >= 0 && snap_slot < (int) p_->ck_pos.size() && snap_pos > pos && snap_pos < pos + n;
    bool pict = rpos != nullptr;
    for (int i = 0; i < n && !pict; ++i) pict = tokens[i] < 0;
    if (pict && !p_->img_rows) { err = "picture tokens without picture rows"; return false; }
    if (rpos && !p_->c.rope_sec[0]) { err = "this model has no M-RoPE sections"; return false; }
    // a few tokens: the decode path is faster than a batched forward (text only)
    if (!pict && (n <= 6 || std::getenv("QW_PREFILL_DECODE"))) {
        for (int i = 0; i < n; ++i) {
            if (snap && pos + i == snap_pos && !save_checkpoint(snap_slot, snap_pos, err)) return false;
            if (!decode(tokens[i], pos + i, i + 1 == n ? logits : nullptr, err)) return false;
        }
        return true;
    }
    try {
        for (int i = 0; i < n; i += p_->o.max_batch) {
            const int m = std::min(p_->o.max_batch, n - i);
            const bool here = snap && snap_pos > pos + i && snap_pos <= pos + i + m;
            p_->snap_rel = here ? snap_pos - (pos + i) : -1;
            p_->snap_slot = here ? snap_slot : -1;
            p_->rpos_on = rpos != nullptr;
            p_->chunk_rpos = rpos ? rpos + (size_t) 3 * i : nullptr;
            p_->prefill_chunk(tokens + i, m, pos + i);
        }
        p_->snap_rel = -1; p_->snap_slot = -1; p_->rpos_on = false; p_->chunk_rpos = nullptr;
        if (snap) p_->ck_pos[snap_slot] = snap_pos;
        p_->fetch(logits);
    } catch (const std::exception& e) { p_->rpos_on = false; p_->chunk_rpos = nullptr; err = e.what(); return false; }
    return true;
}
int32_t QwEngine::last_argmax() { return p_->last_am; }
bool QwEngine::has_mtp() const { return p_->mtp; }
int QwEngine::max_verify() const { return Impl::VMAX; }
bool QwEngine::draft_topk(int32_t tok, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err) {
    if (!p_->mtp) { err = "no MTP layer"; return false; }
    if (i < 0 || i + 1 >= Impl::VMAX) { err = "draft_topk: bad step"; return false; }
    try { p_->draft_topk(tok, pos, i, k, out); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool QwEngine::verify(const int32_t* toks, int m, int pos, float* logits, int32_t* argmax, std::string& err) {
    if (m < 1 || m > Impl::VMAX) { err = "verify: bad token count"; return false; }
    if (pos + m > p_->o.max_ctx) { err = "context full"; return false; }
    if (!p_->mtp) { err = "verify needs the MTP buffers"; return false; }
    try { p_->verify_fwd(toks, m, pos, logits, argmax); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool QwEngine::commit(int n, std::string& err) {
    if (n < 1 || n > p_->v_M) { err = "commit: no matching verify"; return false; }
    try { p_->commit_n(n); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool QwEngine::spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err) {
    if (!p_->mtp) { err = "no MTP layer"; return false; }
    if (nd < 1 || nd + 1 > Impl::VMAX) { err = "spec_round: bad draft count"; return false; }
    if (pos + nd + 1 > p_->o.max_ctx) { err = "context full"; return false; }
    try {
        p_->draft(anchor, pos, nd, drafts);
        int32_t toks[Impl::VMAX];
        toks[0] = anchor;
        for (int i = 0; i < nd; ++i) toks[1 + i] = drafts[i];
        p_->verify_fwd(toks, nd + 1, pos, logits, argmax);
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool QwEngine::save_checkpoint(int slot, int pos, std::string& err) {
    if (slot < 0 || slot >= (int) p_->ck_pos.size()) { err = "bad checkpoint slot"; return false; }
    try { p_->save_ckpt(slot, pos); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool QwEngine::restore_checkpoint(int slot, int& pos, std::string& err) {
    if (slot < 0 || slot >= (int) p_->ck_pos.size() || p_->ck_pos[slot] < 0) { err = "bad checkpoint slot"; return false; }
    try { p_->restore_ckpt(slot); } catch (const std::exception& e) { err = e.what(); return false; }
    pos = p_->ck_pos[slot];
    return true;
}
int QwEngine::park_checkpoint(int slot, std::string& err) {
    try { return p_->park(slot); } catch (const std::exception& e) { err = e.what(); return 0; }
}
bool QwEngine::restore_parked(int id, int& pos, std::string& err) {
    try { if (p_->unpark(id, pos)) return true; } catch (const std::exception& e) { err = e.what(); return false; }
    err = "parked sequence no longer available";
    return false;
}
bool QwEngine::parked_alive(int id) const { for (const auto& r : p_->parked) if (r.id == id) return true; return false; }

bool QwEngine::parked_data(int id, const void*& data, size_t& bytes, int& pos) const {
    for (const auto& r : p_->parked)
        if (r.id == id) { data = p_->park_mem + r.off; bytes = r.size; pos = r.pos; return true; }
    return false;
}
int QwEngine::import_parked(const void* data, size_t bytes, int pos, std::string& err) {
    if (!p_->park_mem) { err = "no parking pool"; return 0; }
    if (pos <= 0 || pos > p_->o.max_ctx || bytes != (size_t) NG * p_->park_gpu_bytes(pos)) { err = "parked record does not match this model / context"; return 0; }
    size_t off = 0;
    if (!p_->park_alloc(bytes, off)) { err = "parking pool full"; return 0; }
    std::memcpy(p_->park_mem + off, data, bytes);
    Impl::ParkRec r; r.id = p_->park_next++; r.pos = pos; r.off = off; r.size = bytes; r.used = ++p_->park_tick;
    p_->parked.push_back(r);
    return r.id;
}
void QwEngine::set_park_evict(bool on) { p_->park_evict = on; }
size_t QwEngine::park_record_bytes(int pos) const { return NG * p_->park_gpu_bytes(pos); }
bool QwEngine::park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err) {
    try { p_->park_file(slot, path, pos, bytes); return true; } catch (const std::exception& e) { err = e.what(); return false; }
}
bool QwEngine::restore_file(const std::string& path, int pos, size_t bytes, std::string& err) {
    try { p_->unpark_file(path, pos, bytes); return true; } catch (const std::exception& e) { err = e.what(); return false; }
}
void QwEngine::drop_parked(int id) {
    auto& v = p_->parked;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Impl::ParkRec& r) { return r.id == id; }), v.end());
}
void QwEngine::reset() { p_->reset(); }
void QwEngine::set_image_rows(const float* rows) { p_->img_rows = rows; }
void QwEngine::set_rope_delta(int d) { p_->set_rope_delta(d); }

}  // namespace duet
