// ink_engine.cu - Inkling-2-Mini engine for 2x P100: weight slicing, state, per-token schedule.
#include <algorithm>
#include "ink_engine.h"
#include "park_io.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <cstdlib>

#include "ink_kernels.cuh"
#include "ink_prefill.cuh"
#include "ink_spec.cuh"
#include "pack.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::abort(); } } while (0)

namespace duet {

using namespace k;
constexpr int NG = 2;
constexpr int VLOC = 100512;
constexpr size_t SF4_STRIDE = ((size_t) 1152 * 1152 + 1152 * 144 + 2304 * 288 + 2304 * 36 + 255) & ~(size_t) 255;
constexpr size_t MX8_STRIDE = ((size_t) 1152 * 2304 + 1152 * 72 + 2304 * 576 + 2304 * 18 + 255) & ~(size_t) 255;

namespace {
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline float bf16_to_f(uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; }
}

struct LayerW {  // per GPU, per physical layer
    uint16_t *wq, *wg, *wr, *wk, *wv, *wo;      // bf16 slices
    float *sink, *kdyn, *vdyn;                   // f32 slices (dyn: global layers only)
    float *qclip, *rclip, *relp;                 // [12][128], [12][16], [16][1024]
    float *kconv, *vconv;                        // [512][4]
    float *attn_norm, *qn, *kn, *vn, *mlp_norm;  // [D]
    float *aconv, *mconv;                        // [D][4]
    float *router, *rbias;                       // [128][D], [128]
    float *cw[4][3];                             // controllers attn,k,v,mlp: down, gain, forget
    uint8_t* experts; int efmt; size_t estride;  // 128 local expert halves
    float2* eouter;                              // [128]
};

struct Shard {
    int dev = 0;
    cudaStream_t st = nullptr, cst = nullptr;     // compute, peer-copy streams
    cudaEvent_t ev_ready[2][3] = {}, ev_sent[2][3] = {}; // [attention|MoE][column group] of a prefill all-reduce
    std::vector<LayerW> L;
    uint16_t *embed = nullptr, *unembed = nullptr;
    float *embed_norm = nullptr, *out_norm = nullptr, *out_query = nullptr;
    std::vector<float*> attn_q;   // [n_phys-1] -> [nq][D]
    std::vector<float*> mlp_q;    // [n_phys]
    std::vector<float*> msg_q;    // [n_phys] -> [4][D] (core layers)
    // state
    __half *swa_k = nullptr, *swa_v = nullptr, *glb_k = nullptr, *glb_v = nullptr;
    float *khist = nullptr, *vhist = nullptr, *ahist = nullptr, *mhist = nullptr;  // per visit
    // activations
    float *cur, *prelude, *bank_out, *blocks;   // blocks: [16][D]
    float *in[3], *mlp_in, *msgs, *ctrl_gate, *ctrl_out[4];
    float *q, *gate, *r, *sink, *kraw, *vraw, *kdyn, *vdyn;
    float *pm, *pl, *po, *attn, *part, *red, *rlog, *wts, *act, *hnorm, *logits;
    int *ids, *pos, *tok;
    unsigned *step_base;
    float *mixpart; unsigned *mixctr, *routerctr;
    float *recv; unsigned *flag;    // written by the peer
    unsigned *flag2;                // [2][16] per-slice flags of the fused all-reduce + mix (k_armix)
    float *cin[3], *cmlp;           // controller outputs (normalized) when fused: k_ctrl_out2 must not write its inputs
    float *msgs_all, *mt, *mmpart;  // per pass: messages [12][4][D], message gate halves [48][65], k_mix_multi scratch
    unsigned *ctrctr, *mmctr;       // last-block tickets of k_ctrl_out2 [4]; k_mix_multi barriers [12]
    float *bestv; int *besti;
    int nsplit_glb = 1, nsplit_swa = 16;
};


// prefill buffers (per GPU), rows of max_batch tokens
struct PBuf {
    int32_t* tok = nullptr;
    float *cur, *prelude, *bank_out, *blocks, *in[3], *mlp_in, *msgs, *cat, *cgate, *cG, *cF, *ctrl_out[3];
    float *q, *gate, *r, *sink, *kraw, *vraw, *kdyn, *vdyn, *attn, *part, *red, *rlog, *wts, *act, *ybuf;
    int *ids, *cnt, *off, *list, *posof, *tiles;
    float* recv; unsigned* flag;     // [2][MB*D], [2][ARM_NB] written by the peer
    float* splitk;                   // split-K partials
};

// verify buffers (per GPU): up to VMT tokens per forward, conv-history rows staged per visit until commit
struct VBuf {
    int *tok, *pos, *nacc;
    unsigned* base;
    float *cur, *prelude, *bank_out, *blocks, *in[3], *mlp_in, *msgs, *cat, *cgate, *cG, *cF, *ctrl_out[3];
    float *q, *gate, *r, *sink, *kdyn, *vdyn, *attn, *part, *rlog, *wts, *act, *ybuf, *hn, *logits, *bestv;
    int *ids, *cnt, *off, *list, *posof, *tiles, *besti;
    float *pm, *pl, *po;
    float *sk, *sv, *sa, *sm;      // staged conv inputs [n_visits][VMT][C]
    float* recv; unsigned* flag;   // [2][VMT*D], [2][ARV_NB] (written by the peer)
    unsigned* flag2;               // [2][VMT][16] per-row slice flags of k_armix_v (written by the peer)
    float *msgs_all, *mt, *minv, *mmpart, *cin[3], *cmlp; unsigned *mmctr, *ctrctr;   // per-pass controller messages (fuse_ctrl)
    float* taps[4];                // [VMT][D] target hidden states at visits 5, 23, 41 and the final norm
    unsigned* routectr;   // k_route_v ticket
    float *gc, *gm, *inv, *mixpart; unsigned* mixctr;   // controller halves [4][VMT][64], inverse RMS [8][VMT], mix scratch
};

// DSpark drafter weights / buffers (replicated on both GPUs)
struct DsLayer {
    int8_t *qkv, *o, *gu, *dn, *kvc; float *qkv_s, *o_s, *gu_s, *dn_s, *kvc_s;
    float *in_ln, *post_ln, *fl_norm, *qn, *kn, *kn_ctx;
    __half *kc, *vc; int ring; bool swa;
};
struct DsW { DsLayer L[3]; float *fw, *mk_norm, *mask, *norm, *bho, *wr_b; uint16_t *who, *mw1, *wr; int8_t* une_q; float* une_s; };
struct DsBuf {
    float *cur, *h, *qkv, *attn, *gu, *act, *xf, *pf, *ctx[3], *kvbuf[3], *frnn;
    int *anchor, *apos, *frow, *cand, *ci, *prev, nch;
    float *cv, *proj, *comb, *cs, *xrecv;
    unsigned *mctr, *mdone, *mbase, *xflag;
    float* ptap[4];     // prefill taps [max_batch][D]
};

struct InkEngine::Impl {
    InkConfig c;
    EngineOpts o;
    Pack pack;
    Shard sh[NG];
    int ar_idx = 0;
    int32_t last_best = -1;
    // CUDA graphs: one per GPU for the whole token (token/pos come from device memory)
    bool use_graphs = true;
    cudaGraphExec_t gexec[NG] = {nullptr, nullptr};
    PBuf pb[NG];
    unsigned pf_seq = 0;
    VBuf vb[NG];
    DsW dw[NG]; DsBuf db[NG];
    bool ds_on = false;
    int ds_win = 1025, ds_frow = 0;
    float ds_theta = 1e6f, ds_eps = 1e-6f;
    cudaGraphExec_t dgexec[NG] = {};
    int32_t* h_ds = nullptr;
    cudaGraphExec_t vgexec[VMT + 1][NG] = {};
    int32_t* h_vio = nullptr;    // pinned: tokens [VMT], pos, nacc, ...
    float* h_vbest = nullptr;    // pinned: [NG][VMT] values, then [NG][VMT] ids
    // device checkpoints: conv histories + SWA window (last `swa` positions) at position `pos`
    struct Ckpt { int pos = -1; float* hist[NG] = {}; __half* swa[NG] = {}; __half* dsr[NG] = {}; float* dsf[NG] = {}; };
    std::vector<Ckpt> ckpts;
    int32_t* h_in = nullptr;     // pinned: [tok, pos]
    float* h_best = nullptr;     // pinned: [bv0, bi0, bv1, bi1] (int bits for bi)

    int swa_ring() const { return c.swa + o.max_batch; }
    __half* kcache(Shard& s, bool swa, int kvslot) { return swa ? s.swa_k + (size_t) kvslot * swa_ring() * LKD : s.glb_k + (size_t) kvslot * o.max_ctx * LKD; }
    __half* vcache(Shard& s, bool swa, int kvslot) { return swa ? s.swa_v + (size_t) kvslot * swa_ring() * LKD : s.glb_v + (size_t) kvslot * o.max_ctx * LKD; }
    template <class T> T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
    template <class T> T* upload(const T* h, size_t n) { T* p = dalloc<T>(n); CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); return p; }

    std::vector<uint8_t> raw(const std::string& name) {
        std::vector<uint8_t> v; std::string err;
        if (!pack.read_tensor(pack.get(name), v, err)) throw std::runtime_error(err);
        return v;
    }
    std::vector<float> f32(const std::string& name) {
        const TensorInfo& t = pack.get(name);
        std::vector<uint8_t> v = raw(name);
        std::vector<float> out((size_t) t.numel());
        if (t.fmt == WFmt::F32) std::memcpy(out.data(), v.data(), out.size() * 4);
        else if (t.fmt == WFmt::BF16) for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f(((uint16_t*) v.data())[i]);
        else throw std::runtime_error("f32(): unsupported format for " + name);
        return out;
    }
    // rows [r0, r0+n) of a row-major [rows][cols] tensor (bf16 kept raw)
    template <class T> std::vector<T> rows_of(const std::vector<T>& src, int64_t cols, int64_t r0, int64_t n) {
        return std::vector<T>(src.begin() + r0 * cols, src.begin() + (r0 + n) * cols);
    }
    template <class T> std::vector<T> cols_of(const std::vector<T>& src, int64_t rows, int64_t cols, int64_t c0, int64_t n) {
        std::vector<T> out((size_t) (rows * n));
        for (int64_t r = 0; r < rows; ++r) std::memcpy(&out[r * n], &src[r * cols + c0], n * sizeof(T));
        return out;
    }
    std::vector<uint16_t> bf16v(const std::string& name) {
        const TensorInfo& t = pack.get(name);
        if (t.fmt != WFmt::BF16) throw std::runtime_error("expected BF16: " + name);
        std::vector<uint8_t> v = raw(name);
        std::vector<uint16_t> o(v.size() / 2);
        std::memcpy(o.data(), v.data(), v.size());
        return o;
    }

    void build_config() {
        const Json& tc = pack.manifest()["config"]["text_config"];
        c.n_phys = (int) tc["num_hidden_layers"].i64();
        c.D = (int) tc["hidden_size"].i64();
        c.inter = (int) tc["intermediate_size"].i64();
        c.n_head = (int) tc["num_attention_heads"].i64();
        c.n_kv = (int) tc["num_key_value_heads"].i64();
        c.hd = (int) tc["head_dim"].i64();
        c.d_rel = (int) tc["d_rel"].i64();
        c.rel_extent = (int) tc["rel_extent"].i64();
        c.swa = (int) tc["sliding_window_size"].i64();
        c.n_exp = (int) tc["n_routed_experts"].i64();
        c.top_k = (int) tc["num_experts_per_tok"].i64();
        c.vocab_pad = (int) tc["vocab_size"].i64();
        c.vocab = (int) tc["unpadded_vocab_size"].i64();
        c.eps = (float) tc["rms_norm_eps"].num();
        c.qk_clip = (float) tc["qk_l2_clip_threshold"].num();
        c.rel_clip = (float) tc["rel_l2_clip_threshold"].num();
        c.log_alpha = (float) tc["log_scaling_alpha"].num();
        c.log_floor = (int) tc["log_scaling_n_floor"].i64();
        c.route_scale = (float) tc["route_scale"].num();
        c.situ_beta = (float) tc["mlp_gate_softcap"].num();
        c.situ_lb = (float) tc["mlp_up_softcap"].num();
        c.softcap = (float) tc["final_logit_softcapping"].num();
        c.block = (int) tc["n_layers_per_attn_res_block"].i64();
        const Json& lc = tc["loop_config"];
        c.core_start = (int) lc["core_start"].i64(); c.core_end = (int) lc["core_end"].i64();
        c.passes = (int) lc["num_passes"].i64(); c.rank = (int) lc["gate_rank"].i64();
        c.is_swa.assign(c.n_phys, 0);
        for (const Json& j : tc["local_layer_ids"].a) c.is_swa[(size_t) j.i64()] = 1;
        if (c.D != D || c.hd != HD || c.n_head != 2 * LQH || c.n_kv != 2 * LKV || c.inter != 2 * LINTER || c.d_rel != DREL ||
            c.rel_extent != REL_EXT || c.top_k != TOPK || c.vocab_pad != 2 * VLOC || c.rank != 64)
            throw std::runtime_error("model shape differs from the compiled Inkling-2-Mini kernels");
        const int core = c.core_end - c.core_start;
        c.n_visits = c.core_start + c.passes * core + (c.n_phys - c.core_end);
        int ns = 0, ng = 0;
        for (int v = 0; v < c.n_visits; ++v) {
            int ip, p = 0;
            if (v < c.core_start) ip = v;
            else if (v < c.core_start + c.passes * core) { ip = c.core_start + (v - c.core_start) % core; p = (v - c.core_start) / core; }
            else ip = c.core_end + (v - c.core_start - c.passes * core);
            c.visit_phys.push_back(ip); c.visit_pass.push_back(p);
            c.visit_kv.push_back(c.is_swa[ip] ? ns++ : ng++);
        }
        c.n_swa_visits = ns; c.n_global_visits = ng;
    }

    void load_trunk() {
        const std::string P = "model.llm.layers.";
        auto conv_static = [&](const std::string& lp, const char* kv, int g) {   // -> [512][4], index 0 = lag 3
            std::vector<float> o((size_t) LKD * 4);
            if (pack.find(lp + ".attn." + kv + "_sconv.static_w")) {
                const std::vector<float> w = f32(lp + ".attn." + kv + "_sconv.static_w");  // [4][1024] lag 0..3
                for (int ch = 0; ch < LKD; ++ch)
                    for (int lag = 0; lag < 4; ++lag) o[ch * 4 + (3 - lag)] = w[(size_t) lag * 1024 + LKD * g + ch];
            } else {
                const std::vector<float> w = f32(lp + ".attn." + kv + "_sconv.weight");    // [1024][1][4]
                std::memcpy(o.data(), w.data() + (size_t) LKD * g * 4, o.size() * 4);
            }
            return o;
        };
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); sh[g].L.resize(c.n_phys); }
        for (int il = 0; il < c.n_phys; ++il) {
            const std::string lp = P + std::to_string(il);
            const bool swa = c.is_swa[il];
            const auto wq = bf16v(lp + ".attn.wq_du.weight"), wg = bf16v(lp + ".attn.gate_attn.weight"),
                       wr = bf16v(lp + ".attn.wr_du.weight"), wk = bf16v(lp + ".attn.wk_dv.weight"),
                       wv = bf16v(lp + ".attn.wv_dv.weight"), wo = bf16v(lp + ".attn.wo_ud.weight");
            const auto sink = f32(lp + ".attn.attn_sink_proj.weight"), qcl = f32(lp + ".attn.q_l2_clip.scale"),
                       rcl = f32(lp + ".attn.rel_l2_clip.scale"), relp = f32(lp + ".attn.rel_logits_proj.proj");
            std::vector<float> kd, vd;
            if (!swa) { kd = f32(lp + ".attn.k_sconv.weight_proj"); vd = f32(lp + ".attn.v_sconv.weight_proj"); }
            const auto aconv = f32(lp + ".attn_sconv.weight"), mconv = f32(lp + ".mlp_sconv.weight");
            const auto router = f32(lp + ".mlp.gate.weight"), rbias = f32(lp + ".mlp.gate.bias");
            const auto mnorm = f32(lp + ".mlp_norm.weight");
            std::vector<float> an, qn, kn, vn;
            if (swa) an = f32(lp + ".attn_norm.weight");
            else { qn = f32(lp + ".q_input_norm.weight"); kn = f32(lp + ".k_input_norm.weight"); vn = f32(lp + ".v_input_norm.weight"); }
            const bool core = il >= c.core_start && il < c.core_end;
            std::vector<float> cw[4][3];
            if (core) {
                const char* nm[4] = {"attn", "k", "v", "mlp"};
                for (int j = 0; j < 4; ++j) {
                    const std::string cp = lp + ".controllers." + nm[j];
                    cw[j][0] = f32(cp + ".down_weight"); cw[j][1] = f32(cp + ".gain_weight"); cw[j][2] = f32(cp + ".forget_weight");
                }
            }
            for (int g = 0; g < NG; ++g) {
                CK(cudaSetDevice(sh[g].dev));
                LayerW& W = sh[g].L[il];
                W.wq = upload(rows_of(wq, D, (int64_t) LQD * g, LQD).data(), (size_t) LQD * D);
                W.wg = upload(rows_of(wg, D, (int64_t) LQD * g, LQD).data(), (size_t) LQD * D);
                W.wr = upload(rows_of(wr, D, (int64_t) LQH * DREL * g, LQH * DREL).data(), (size_t) LQH * DREL * D);
                W.wk = upload(rows_of(wk, D, (int64_t) LKD * g, LKD).data(), (size_t) LKD * D);
                W.wv = upload(rows_of(wv, D, (int64_t) LKD * g, LKD).data(), (size_t) LKD * D);
                W.wo = upload(cols_of(wo, D, 2 * LQD, (int64_t) LQD * g, LQD).data(), (size_t) D * LQD);
                W.sink = upload(rows_of(sink, D, LQH * g, LQH).data(), (size_t) LQH * D);
                W.qclip = upload(qcl.data() + (size_t) LQD * g, LQD);
                W.rclip = upload(rcl.data() + (size_t) LQH * DREL * g, LQH * DREL);
                {   // [16][1024] -> [1024][16]
                    std::vector<float> rt(relp.size());
                    for (int cc = 0; cc < DREL; ++cc) for (int d = 0; d < REL_EXT; ++d) rt[(size_t) d * DREL + cc] = relp[(size_t) cc * REL_EXT + d];
                    W.relp = upload(rt.data(), rt.size());
                }
                W.kdyn = swa ? nullptr : upload(rows_of(kd, D, LKV * 4 * g, LKV * 4).data(), (size_t) LKV * 4 * D);
                W.vdyn = swa ? nullptr : upload(rows_of(vd, D, LKV * 4 * g, LKV * 4).data(), (size_t) LKV * 4 * D);
                W.kconv = upload(conv_static(lp, "k", g).data(), (size_t) LKD * 4);
                W.vconv = upload(conv_static(lp, "v", g).data(), (size_t) LKD * 4);
                W.aconv = upload(aconv.data(), aconv.size());
                W.mconv = upload(mconv.data(), mconv.size());
                W.router = upload(router.data(), router.size());
                W.rbias = upload(rbias.data(), rbias.size());
                W.mlp_norm = upload(mnorm.data(), mnorm.size());
                W.attn_norm = swa ? upload(an.data(), an.size()) : nullptr;
                W.qn = swa ? nullptr : upload(qn.data(), qn.size());
                W.kn = swa ? nullptr : upload(kn.data(), kn.size());
                W.vn = swa ? nullptr : upload(vn.data(), vn.size());
                for (int j = 0; j < 4; ++j) for (int m = 0; m < 3; ++m) W.cw[j][m] = core ? upload(cw[j][m].data(), cw[j][m].size()) : nullptr;
            }
        }
        // globals
        const auto emb = bf16v("model.llm.embed.weight");
        const auto une = bf16v("model.llm.unembed.weight");
        const auto en = f32("model.llm.embed_norm.weight"), on = f32("model.llm.norm.weight"), oq = f32("model.llm.attn_res.output_query");
        const auto cpq = f32("model.llm.middle_cycle_cross_pass_queries"), cpkv = f32("model.llm.middle_cycle_cross_pass_kv_queries");
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            Shard& s = sh[g];
            s.embed = upload(emb.data(), emb.size());
            s.unembed = upload(une.data() + (size_t) VLOC * g * D, (size_t) VLOC * D);
            s.embed_norm = upload(en.data(), en.size());
            s.out_norm = upload(on.data(), on.size());
            s.out_query = upload(oq.data(), oq.size());
            s.attn_q.assign(c.n_phys, nullptr); s.mlp_q.assign(c.n_phys, nullptr); s.msg_q.assign(c.n_phys, nullptr);
            for (int il = 0; il < c.n_phys; ++il) {
                if (il > 0) { const auto q = f32("model.llm.attn_res.attn_queries." + std::to_string(il - 1)); s.attn_q[il] = upload(q.data(), q.size()); }
                const auto mq = f32("model.llm.attn_res.mlp_queries." + std::to_string(il));
                s.mlp_q[il] = upload(mq.data(), mq.size());
                if (il >= c.core_start && il < c.core_end) {
                    const int i = il - c.core_start;
                    std::vector<float> m(4 * (size_t) D);
                    std::memcpy(&m[0 * D], &cpq[(size_t) (2 * i + 0) * D], D * 4);
                    std::memcpy(&m[1 * D], &cpkv[(size_t) (2 * i + 0) * D], D * 4);
                    std::memcpy(&m[2 * D], &cpkv[(size_t) (2 * i + 1) * D], D * 4);
                    std::memcpy(&m[3 * D], &cpq[(size_t) (2 * i + 1) * D], D * 4);
                    s.msg_q[il] = upload(m.data(), m.size());
                }
            }
        }
    }

    void load_experts() {
        const auto& ex = pack.experts();
        std::string err;
        double t0 = now_s(); size_t bytes = 0;
        std::vector<uint8_t> body, half[NG];
        for (int il = 0; il < c.n_phys; ++il) {
            const int code = ex[(size_t) il * c.n_exp].gu_code;
            const int fmt = code == 15 ? 0 : code == 16 ? 1 : -1;
            if (fmt < 0) throw std::runtime_error("unsupported expert codec " + std::to_string(code));
            const size_t stride = fmt == 0 ? SF4_STRIDE : MX8_STRIDE;
            std::vector<uint8_t> pack_g[NG];
            std::vector<float2> outer(c.n_exp);
            for (int g = 0; g < NG; ++g) pack_g[g].assign(stride * c.n_exp, 0);
            for (int e = 0; e < c.n_exp; ++e) {
                const ExpertEntry& E = ex[(size_t) il * c.n_exp + e];
                if (E.gu_code != code || E.dn_code != code) throw std::runtime_error("mixed expert codecs in a layer");
                body.resize(E.body_bytes);
                if (!pack.read(E.body_off, body.data(), body.size(), err)) throw std::runtime_error(err);
                bytes += body.size();
                for (int g = 0; g < NG; ++g) {
                    uint8_t* dst = pack_g[g].data() + stride * e;
                    if (fmt == 0) {
                        float hdr[4]; std::memcpy(hdr, body.data(), 16);
                        outer[e] = make_float2(hdr[0] / hdr[1], hdr[2] / hdr[3]);
                        const uint8_t* gp = body.data() + 16;
                        const uint8_t* gs = gp + (size_t) 2304 * 1152;
                        std::memcpy(dst, gp + (size_t) 1152 * g * 1152, (size_t) 1152 * 1152);
                        std::memcpy(dst + 1152 * 1152, gs + (size_t) 1152 * g * 144, (size_t) 1152 * 144);
                        const uint8_t* dp = body.data() + E.dn_off;
                        const uint8_t* ds = dp + (size_t) 2304 * 576;
                        uint8_t* odp = dst + 1152 * 1152 + 1152 * 144;
                        uint8_t* ods = odp + 2304 * 288;
                        for (int r = 0; r < 2304; ++r) {
                            std::memcpy(odp + (size_t) r * 288, dp + (size_t) r * 576 + 288 * g, 288);
                            std::memcpy(ods + (size_t) r * 36, ds + (size_t) r * 72 + 36 * g, 36);
                        }
                    } else {
                        outer[e] = make_float2(1.f, 1.f);
                        const uint8_t* gw = body.data();
                        const uint8_t* gs = gw + (size_t) 2304 * 2304;
                        std::memcpy(dst, gw + (size_t) 1152 * g * 2304, (size_t) 1152 * 2304);
                        std::memcpy(dst + 1152 * 2304, gs + (size_t) 1152 * g * 72, (size_t) 1152 * 72);
                        const uint8_t* dw = body.data() + E.dn_off;
                        const uint8_t* ds = dw + (size_t) 2304 * 1152;
                        uint8_t* odw = dst + 1152 * 2304 + 1152 * 72;
                        uint8_t* ods = odw + 2304 * 576;
                        for (int r = 0; r < 2304; ++r) {
                            std::memcpy(odw + (size_t) r * 576, dw + (size_t) r * 1152 + 576 * g, 576);
                            std::memcpy(ods + (size_t) r * 18, ds + (size_t) r * 36 + 18 * g, 18);
                        }
                    }
                }
            }
            for (int g = 0; g < NG; ++g) {
                CK(cudaSetDevice(sh[g].dev));
                LayerW& W = sh[g].L[il];
                W.efmt = fmt; W.estride = stride;
                W.experts = upload(pack_g[g].data(), pack_g[g].size());
                W.eouter = upload(outer.data(), outer.size());
            }
            if (o.verbose) std::fprintf(stderr, "\r[duet] experts: layer %d/%d (%.1f GB, %.0f MB/s)   ", il + 1, c.n_phys,
                                        bytes / 1e9, bytes / 1e6 / (now_s() - t0));
        }
        if (o.verbose) std::fprintf(stderr, "\n");
    }

    void alloc_state() {
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            Shard& s = sh[g];
            s.swa_k = dalloc<__half>((size_t) c.n_swa_visits * swa_ring() * LKD);
            s.swa_v = dalloc<__half>((size_t) c.n_swa_visits * swa_ring() * LKD);
            s.glb_k = dalloc<__half>((size_t) c.n_global_visits * o.max_ctx * LKD);
            s.glb_v = dalloc<__half>((size_t) c.n_global_visits * o.max_ctx * LKD);
            s.khist = dalloc<float>((size_t) c.n_visits * 3 * LKD);
            s.vhist = dalloc<float>((size_t) c.n_visits * 3 * LKD);
            s.ahist = dalloc<float>((size_t) c.n_visits * 3 * D);
            s.mhist = dalloc<float>((size_t) c.n_visits * 3 * D);
            s.cur = dalloc<float>(D); s.prelude = dalloc<float>(D); s.bank_out = dalloc<float>(D);
            s.blocks = dalloc<float>((size_t) 16 * D);
            for (auto& p : s.in) p = dalloc<float>(D);
            s.mlp_in = dalloc<float>(D); s.msgs = dalloc<float>(4 * (size_t) D); s.ctrl_gate = dalloc<float>(4 * 64);
            for (auto& p : s.ctrl_out) p = dalloc<float>(D);
            s.q = dalloc<float>(LQD); s.gate = dalloc<float>(LQD); s.r = dalloc<float>(LQH * DREL); s.sink = dalloc<float>(LQH);
            s.kraw = dalloc<float>(LKD); s.vraw = dalloc<float>(LKD); s.kdyn = dalloc<float>(16); s.vdyn = dalloc<float>(16);
            s.nsplit_glb = std::min(64, std::max(1, (o.max_ctx + ATT_CHUNK - 1) / ATT_CHUNK));
            s.nsplit_swa = c.swa / ATT_CHUNK;
            const int ns = std::max(s.nsplit_glb, s.nsplit_swa);
            s.pm = dalloc<float>((size_t) LQH * ns); s.pl = dalloc<float>((size_t) LQH * ns); s.po = dalloc<float>((size_t) LQH * ns * HD);
            s.attn = dalloc<float>(LQD); s.part = dalloc<float>(D); s.red = dalloc<float>(D);
            s.rlog = dalloc<float>(128); s.wts = dalloc<float>(TOPK); s.ids = dalloc<int>(TOPK); s.act = dalloc<float>(TOPK * LINTER);
            s.hnorm = dalloc<float>(D); s.logits = dalloc<float>(VLOC);
            s.pos = dalloc<int>(1); s.tok = dalloc<int>(1); s.step_base = dalloc<unsigned>(1);
            s.recv = dalloc<float>(2 * (size_t) D); s.flag = dalloc<unsigned>(2); s.flag2 = dalloc<unsigned>(32);
            s.bestv = dalloc<float>(1); s.besti = dalloc<int>(1);
            s.mixpart = dalloc<float>((size_t) MIX_NB * (MIX_NV + MIX_MAXQ)); s.mixctr = dalloc<unsigned>(1); s.routerctr = dalloc<unsigned>(1);
            s.msgs_all = dalloc<float>((size_t) 48 * D); s.mt = dalloc<float>(48 * 65);
            s.mmpart = dalloc<float>((size_t) 12 * MIX_NB * (MIX_NV + MIX_MAXQ)); s.ctrctr = dalloc<unsigned>(4); for (auto& p : s.cin) p = dalloc<float>(D); s.cmlp = dalloc<float>(D); s.mmctr = dalloc<unsigned>(12);
        }
    }

    // ---------------------------------------------------------------- launch helpers (on shard s's stream)
    void gemv(Shard& s, std::initializer_list<GemvSeg> segs, float softcap = 0.f) {
        GemvArgs a{}; int blk = 0;
        for (const GemvSeg& g : segs) { a.s[a.nseg] = g; a.s[a.nseg].blk0 = blk; blk += (g.rows + GEMV_WARPS - 1) / GEMV_WARPS; ++a.nseg; }
        a.softcap = softcap;
        k_gemv<<<blk, GEMV_WARPS * 32, 0, s.st>>>(a);
    }
    // Decode all-reduces with the fused epilogue are deferred: the next depth mix on the same GPU runs them in the same
    // kernel (k_armix); anything else issued in between calls flush_ar() first.
    struct PendAr { bool on = false; ArArgs a; float* tap = nullptr; };
    PendAr pend[NG];
    bool fuse_ctrl = [] { const char* e = std::getenv("DUET_FUSE_CTRL"); return !e || std::atoi(e) != 0; }();
    bool attn_small = [] { const char* e = std::getenv("DUET_ATTN_SMALL"); return !e || std::atoi(e) != 0; }();
    int attn_small4 = [] { const char* e = std::getenv("DUET_ATTN4"); return e ? std::atoi(e) : 16; }();
    int attn_small2 = [] { const char* e = std::getenv("DUET_ATTN2"); return e ? std::atoi(e) : 2; }();
    int gu_tg4 = [] { const char* e = std::getenv("DUET_GUTG4"); return e ? std::atoi(e) : 7; }();
    bool route_v4 = [] { const char* e = std::getenv("DUET_ROUTE_V4"); return !e || std::atoi(e) != 0; }();
    bool route_v = [] { const char* e = std::getenv("DUET_ROUTE_V"); return !e || std::atoi(e) != 0; }();
    bool router3 = [] { const char* e = std::getenv("DUET_ROUTER3"); return !e || std::atoi(e) != 0; }();
    int fuse_ar = [] { const char* e = std::getenv("DUET_FUSE_AR"); return e ? std::atoi(e) : 1; }();
    void allreduce(int g, const float* local, float* out, float* hist = nullptr, const float* cw = nullptr,
                   float* cur = nullptr, float* block_dst = nullptr, int boundary = 0) {
        Shard& s = sh[g]; Shard& p = sh[1 - g];
        ArArgs a{local, out, p.recv, s.recv, p.flag, s.flag, s.step_base, ar_idx, D, hist, cw, cur, block_dst, boundary};
        ++ar_idx;
        flush_ar(g);
        if (fuse_ar && hist) { pend[g].on = true; pend[g].a = a; pend[g].tap = nullptr; return; }
        k_allreduce<<<1, 1024, 0, s.st>>>(a);
    }
    void flush_ar(int g) {
        if (!pend[g].on) return;
        Shard& s = sh[g];
        pend[g].on = false;
        k_allreduce<<<1, 1024, 0, s.st>>>(pend[g].a);
        if (pend[g].tap) CK(cudaMemcpyAsync(pend[g].tap, pend[g].a.cur, D * 4, cudaMemcpyDeviceToDevice, s.st));
    }
    void mix(Shard& s, const std::vector<const float*>& states, const float* q, int nq, std::vector<float*> outs,
             std::vector<const float*> nw = {}) {
        MixArgs a{};
        if ((int) states.size() > MIX_MAXS) throw std::runtime_error("mix: too many states");
        for (size_t i = 0; i < states.size(); ++i) a.s[i] = states[i];
        a.ns = (int) states.size(); a.q = q; a.nq = nq; a.eps = c.eps;
        for (int i = 0; i < nq; ++i) { a.out[i] = outs[i]; a.nw[i] = i < (int) nw.size() ? nw[i] : nullptr; }
        a.part = s.mixpart; a.ctr = s.mixctr;
        const int g = (int) (&s - sh);
        if (pend[g].on) {
            const ArArgs& r = pend[g].a;
            Shard& p = sh[1 - g];
            ArMixArgs f{r.local, p.recv, s.recv, p.flag2, s.flag2, s.step_base, r.idx, r.hist, r.cw, r.cur, r.block_dst, r.boundary,
                        pend[g].tap, a};
            pend[g].on = false;
            if (fuse_ar & 2) { f.m.ns = 0; k_armix<<<MIX_NB, MIX_T, 0, s.st>>>(f); k_mix<<<MIX_NB, MIX_T, 0, s.st>>>(a); return; }
            k_armix<<<MIX_NB, MIX_T, 0, s.st>>>(f);
            return;
        }
        k_mix<<<MIX_NB, MIX_T, 0, s.st>>>(a);
    }

    // ---------------------------------------------------------------- one visit on GPU g
    struct Plan {  // host-side depth bookkeeping (identical on both GPUs)
        std::vector<int> blocks, prelude_blocks, bank;
        int next_slot = 0;
    };

    void visit(int g, int v, Plan& pl, bool first_of_token) {
        Shard& s = sh[g];
        const int ip = c.visit_phys[v], pass = c.visit_pass[v], kvslot = c.visit_kv[v];
        const LayerW& W = s.L[ip];
        const bool swa = c.is_swa[ip];
        (void) first_of_token;
        auto blk = [&](int i) -> const float* { return s.blocks + (size_t) i * D; };
        std::vector<const float*> st;
        for (int b : pl.blocks) st.push_back(blk(b));
        st.push_back(s.cur);
        // 1. depth mix -> in0..2 (+ input norms fused when no controller follows)
        const bool ctrl = pass > 0;
        const int nin = swa ? 1 : 3;   // distinct attention inputs before the controllers
        std::vector<const float*> nws;
        if (swa) nws = {W.attn_norm}; else nws = {W.qn, W.kn, W.vn};
        if (ip > 0) {
            mix(s, st, s.attn_q[ip], nin, {s.in[0], s.in[1], s.in[2]}, ctrl ? std::vector<const float*>{} : nws);
        } else {
            // layer 0 (prelude, never controlled): in_j = rmsnorm(cur) * w_j
            flush_ar(g);
            NormArgs n{}; n.eps = c.eps; n.n = nin;
            for (int j = 0; j < nin; ++j) { n.x[j] = s.cur; n.w[j] = nws[j]; n.y[j] = s.in[j]; }
            k_rmsnorm3<<<n.n, 256, 0, s.st>>>(n);
        }
        // 2. loop controllers (passes > 0): messages from the previous pass, then the input norms
        if (ctrl && fuse_ctrl) {
            const int li = ip - c.core_start;
            CtrlXArgs a{};
            for (int j = 0; j < 3; ++j) {
                a.cur[j] = s.in[swa ? 0 : j]; a.msg[j] = s.msgs_all + (size_t) (li * 4 + j) * D; a.mt[j] = s.mt + (li * 4 + j) * 65;
                a.wd[j] = W.cw[j][0]; a.wg[j] = W.cw[j][1]; a.wf[j] = W.cw[j][2];
                a.nw[j] = swa ? W.attn_norm : nws[j]; a.y[j] = s.cin[j]; a.out[j] = s.ctrl_out[j];
            }
            a.gate = s.ctrl_gate; a.eps = c.eps; a.ctr = s.ctrctr;
            k_ctrl_down2<<<dim3(64, 3), 256, 0, s.st>>>(a);
            k_ctrl_out2<<<dim3(D / 8, 3), 256, 0, s.st>>>(a);
        } else if (ctrl) {
            std::vector<const float*> bs;
            for (int b : pl.bank) bs.push_back(blk(b));
            bs.push_back(s.bank_out);
            mix(s, bs, s.msg_q[ip], 4, {s.msgs, s.msgs + D, s.msgs + 2 * D, s.msgs + 3 * D});
            CtrlArgs a{};
            for (int j = 0; j < 3; ++j) {
                a.cur[j] = s.in[swa ? 0 : j]; a.msg[j] = s.msgs + (size_t) j * D;
                a.wd[j] = W.cw[j][0]; a.wg[j] = W.cw[j][1]; a.wf[j] = W.cw[j][2];
                a.gate[j] = s.ctrl_gate + j * 64; a.out[j] = s.ctrl_out[j];
            }
            a.eps = c.eps;
            k_ctrl_down<<<dim3(64, 3), 256, 0, s.st>>>(a);
            k_ctrl_out<<<dim3(D / 8, 3), 256, 0, s.st>>>(a);
            NormArgs n{}; n.eps = c.eps; n.n = 3;
            for (int j = 0; j < 3; ++j) { n.x[j] = s.ctrl_out[j]; n.w[j] = swa ? W.attn_norm : nws[j]; n.y[j] = s.in[j]; }
            k_rmsnorm3<<<n.n, 256, 0, s.st>>>(n);
        }
        const bool cf = ctrl && fuse_ctrl;
        const float* x0 = cf ? s.cin[0] : s.in[0];
        const float* x1 = cf ? s.cin[1] : (swa && !ctrl) ? s.in[0] : s.in[1];
        const float* x2 = cf ? s.cin[2] : (swa && !ctrl) ? s.in[0] : s.in[2];
        // 4. projections (local heads)
        if (swa) {
            gemv(s, {{W.wq, x0, s.q, LQD, D, 0}, {W.wg, x0, s.gate, LQD, D, 0}, {W.wr, x0, s.r, LQH * DREL, D, 0},
                     {W.sink, x0, s.sink, LQH, D, 1}, {W.wk, x1, s.kraw, LKD, D, 0}, {W.wv, x2, s.vraw, LKD, D, 0}});
        } else {
            gemv(s, {{W.wq, x0, s.q, LQD, D, 0}, {W.wg, x0, s.gate, LQD, D, 0}, {W.wr, x0, s.r, LQH * DREL, D, 0},
                     {W.sink, x0, s.sink, LQH, D, 1}, {W.wk, x1, s.kraw, LKD, D, 0}, {W.wv, x2, s.vraw, LKD, D, 0},
                     {W.kdyn, x1, s.kdyn, 16, D, 1}, {W.vdyn, x2, s.vdyn, 16, D, 1}});
        }
        // 5. conv / clip / KV store, attention, merge
        __half* kc = kcache(s, swa, kvslot);
        __half* vc = vcache(s, swa, kvslot);
        const int nsplit = swa ? s.nsplit_swa : s.nsplit_glb;
        const int cap = swa ? c.swa : o.max_ctx;
        Attn2Args aa{s.q, s.r, W.qclip, W.rclip, W.relp, s.kraw, s.vraw, swa ? nullptr : s.kdyn, swa ? nullptr : s.vdyn,
                     W.kconv, W.vconv, s.khist + (size_t) v * 3 * LKD, s.vhist + (size_t) v * 3 * LKD, kc, vc, s.pos, cap,
                     swa ? swa_ring() : o.max_ctx, swa ? 0 : 1,
                     nsplit, c.qk_clip, c.rel_clip, c.log_alpha, c.eps, c.log_floor, s.pm, s.pl, s.po};
        k_attn<<<dim3(LKV, nsplit), ATT_T, 0, s.st>>>(aa);
        k_attn_merge2<<<LQH, HD, 0, s.st>>>(s.pm, s.pl, s.po, s.sink, s.gate, s.attn, s.pos, cap, swa ? 0 : 1, nsplit);
        // 6. output projection (partial over local heads) + all-reduce + post conv + residual / block rule
        gemv(s, {{W.wo, s.attn, s.part, D, LQD, 0}});
        const bool boundary = ip % c.block == 0;
        int slot = -1;
        if (boundary) slot = pl.next_slot;  // same on both GPUs (committed after GPU 1)
        allreduce(g, s.part, s.red, s.ahist + (size_t) v * 3 * D, W.aconv, s.cur, boundary ? s.blocks + (size_t) slot * D : nullptr,
                  boundary ? 1 : 0);
        // 7. MLP input: depth mix (+ controller) + norm
        std::vector<const float*> st2;
        std::vector<int> blocks_now = pl.blocks;
        if (boundary) blocks_now.push_back(slot);
        for (int b : blocks_now) st2.push_back(blk(b));
        st2.push_back(s.cur);
        mix(s, st2, s.mlp_q[ip], 1, {s.mlp_in}, ctrl ? std::vector<const float*>{} : std::vector<const float*>{W.mlp_norm});
        if (ctrl && fuse_ctrl) {
            const int li = ip - c.core_start;
            CtrlXArgs a{};
            a.cur[0] = s.mlp_in; a.msg[0] = s.msgs_all + (size_t) (li * 4 + 3) * D; a.mt[0] = s.mt + (li * 4 + 3) * 65;
            a.wd[0] = W.cw[3][0]; a.wg[0] = W.cw[3][1]; a.wf[0] = W.cw[3][2];
            a.nw[0] = W.mlp_norm; a.y[0] = s.cmlp; a.out[0] = s.ctrl_out[3];
            a.gate = s.ctrl_gate + 3 * 64; a.eps = c.eps; a.ctr = s.ctrctr + 3;
            k_ctrl_down2<<<dim3(64, 1), 256, 0, s.st>>>(a);
            k_ctrl_out2<<<dim3(D / 8, 1), 256, 0, s.st>>>(a);
        } else if (ctrl) {
            CtrlArgs a{};
            a.cur[0] = s.mlp_in; a.msg[0] = s.msgs + 3 * (size_t) D;
            a.wd[0] = W.cw[3][0]; a.wg[0] = W.cw[3][1]; a.wf[0] = W.cw[3][2];
            a.gate[0] = s.ctrl_gate + 3 * 64; a.out[0] = s.ctrl_out[3];
            a.eps = c.eps;
            k_ctrl_down<<<dim3(64, 1), 256, 0, s.st>>>(a);
            k_ctrl_out<<<dim3(D / 8, 1), 256, 0, s.st>>>(a);
            NormArgs n{}; n.n = 1; n.eps = c.eps; n.x[0] = s.ctrl_out[3]; n.w[0] = W.mlp_norm; n.y[0] = s.mlp_in;
            k_rmsnorm3<<<1, 256, 0, s.st>>>(n);
        }
        // 8. router + experts (local half of n_ff) + all-reduce + post conv + residual
        const float* mlp_x = cf ? s.cmlp : s.mlp_in;
        ExpArgs ea{W.experts, W.estride, W.efmt, W.eouter, s.ids, s.wts, mlp_x, s.act, s.part, c.situ_beta, c.situ_lb};
        if (router3) k_router3<<<32, 128, 0, s.st>>>(W.router, mlp_x, s.rlog, W.rbias, s.ids, s.wts, s.routerctr, c.route_scale);
        else k_router<<<ROUTER_NB, 256, 0, s.st>>>(W.router, mlp_x, s.rlog, W.rbias, s.ids, s.wts, s.routerctr, c.route_scale);
        if (W.efmt == 0 && exp_v2) {
            k_exp_gu2<<<TOPK * LINTER / 16, 256, 0, s.st>>>(ea);
            k_exp_dn2<<<D / 16, 256, 0, s.st>>>(ea);
        } else {
            k_exp_gu<<<TOPK * LINTER / 8, 256, 0, s.st>>>(ea);
            k_exp_dn<<<D / (DN_T / 32), DN_T, 0, s.st>>>(ea);
        }
        allreduce(g, s.part, s.red, s.mhist + (size_t) v * 3 * D, W.mconv, s.cur, nullptr, 0);
    }

    // messages of every core layer for the pass that starts now (they depend only on the bank) and the message halves
    // of the controller gates
    void pass_messages(int g, const Plan& pl) {
        Shard& s = sh[g];
        const int ncore = c.core_end - c.core_start;
        if (ncore > 12) throw std::runtime_error("pass_messages: too many core layers");
        MixMultiArgs mm{};
        CtrlMsgArgs cm{};
        for (int i = 0; i < ncore; ++i) {
            MixArgs& a = mm.m[i];
            int ns = 0;
            for (int b : pl.bank) a.s[ns++] = s.blocks + (size_t) b * D;
            a.s[ns++] = s.bank_out;
            if (ns > MIX_MAXS) throw std::runtime_error("mix: too many states");
            a.ns = ns; a.q = s.msg_q[c.core_start + i]; a.nq = 4; a.eps = c.eps;
            for (int j = 0; j < 4; ++j) {
                a.out[j] = s.msgs_all + (size_t) (i * 4 + j) * D; a.nw[j] = nullptr;
                cm.msg[i * 4 + j] = a.out[j]; cm.wd[i * 4 + j] = s.L[c.core_start + i].cw[j][0];
            }
            a.part = s.mmpart + (size_t) i * MIX_NB * (MIX_NV + MIX_MAXQ); a.ctr = s.mmctr + i;
        }
        cm.mt = s.mt;
        k_mix_multi<<<dim3(MIX_NB, ncore), MIX_T, 0, s.st>>>(mm);
        k_ctrl_msg<<<dim3(64, ncore * 4), 256, 0, s.st>>>(cm);
    }

    // the whole token on both GPUs (graph body); token and position are read from s.tok / s.pos
    bool enqueue_token(std::string& err) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            CK(cudaSetDevice(s.dev));
            k_step_begin<<<1, 32, 0, s.st>>>(s.step_base);
            k_embed_norm<<<1, 256, 0, s.st>>>(s.embed, s.tok, s.embed_norm, s.cur, c.eps);
        }
        Plan pl;
        ar_idx = 0;
        const int core = c.core_end - c.core_start;
        for (int v = 0; v < c.n_visits; ++v) {
            const int ip = c.visit_phys[v], pass = c.visit_pass[v];
            // pass transitions (host bookkeeping + device copies), identical on both GPUs
            if (v == c.core_start) {
                for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); flush_ar(g); CK(cudaMemcpyAsync(sh[g].prelude, sh[g].cur, D * 4, cudaMemcpyDeviceToDevice, sh[g].st)); }
                pl.prelude_blocks = pl.blocks;
            }
            if (ip == c.core_start && pass > 0) {
                pl.bank.assign(pl.blocks.begin() + pl.prelude_blocks.size() + 1, pl.blocks.end());
                for (int g = 0; g < NG; ++g) {
                    CK(cudaSetDevice(sh[g].dev));
                    flush_ar(g);
                    CK(cudaMemcpyAsync(sh[g].bank_out, sh[g].cur, D * 4, cudaMemcpyDeviceToDevice, sh[g].st));
                    CK(cudaMemcpyAsync(sh[g].cur, sh[g].prelude, D * 4, cudaMemcpyDeviceToDevice, sh[g].st));
                    if (fuse_ctrl) pass_messages(g, pl);
                }
                pl.blocks = pl.prelude_blocks;
            }
            (void) core;
            const int ar0 = ar_idx;
            const int tap = tap_index(v);
            for (int g = 0; g < NG; ++g) {
                CK(cudaSetDevice(sh[g].dev));
                if (tap >= 0 && ds_on) {
                    if (pend[g].on && !pend[g].tap) pend[g].tap = vb[g].taps[tap];
                    else { flush_ar(g); CK(cudaMemcpyAsync(vb[g].taps[tap], sh[g].cur, D * 4, cudaMemcpyDeviceToDevice, sh[g].st)); }
                }
                ar_idx = ar0;
                visit(g, v, pl, v == 0);
            }
            if (ip % c.block == 0) { pl.blocks.push_back(pl.next_slot++); if (pl.next_slot > 16) { err = "block slots"; return false; } }
            ar_idx = ar0 + 2;
        }
        // output head
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            CK(cudaSetDevice(s.dev));
            std::vector<const float*> st;
            for (int b : pl.blocks) st.push_back(s.blocks + (size_t) b * D);
            st.push_back(s.cur);
            mix(s, st, s.out_query, 1, {s.hnorm}, {s.out_norm});
            gemv(s, {{s.unembed, s.hnorm, s.logits, VLOC, D, 0}}, c.softcap);
            const int nvalid = std::min(VLOC, c.vocab - VLOC * g);
            k_argmax<<<1, 1024, 0, s.st>>>(s.logits, nvalid, VLOC * g, s.bestv, s.besti);
            if (ds_on) ds_ingest(g, (const float* const*) vb[g].taps, s.hnorm, 1, s.pos, 0);
        }
        for (int g = 0; g < NG; ++g) if (pend[g].on) { err = "unconsumed all-reduce"; return false; }
        return true;
    }


    void finish(float* logits) {
        float bv[NG]; int bi[NG];
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            if (logits) {
                const int nvalid = std::min(VLOC, c.vocab - VLOC * g);
                CK(cudaMemcpyAsync(logits + (size_t) VLOC * g, sh[g].logits, (size_t) nvalid * 4, cudaMemcpyDeviceToHost, sh[g].st));
            }
            CK(cudaMemcpyAsync(&h_best[2 * g], sh[g].bestv, 4, cudaMemcpyDeviceToHost, sh[g].st));
            CK(cudaMemcpyAsync(&h_best[2 * g + 1], sh[g].besti, 4, cudaMemcpyDeviceToHost, sh[g].st));
        }
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamSynchronize(sh[g].st)); }
        for (int g = 0; g < NG; ++g) { bv[g] = h_best[2 * g]; std::memcpy(&bi[g], &h_best[2 * g + 1], 4); }
        last_best = (bv[1] > bv[0]) ? bi[1] : bi[0];
    }


    // ================================================================ checkpoints
    size_t hist_floats() const { return (size_t) c.n_visits * 3 * (2 * LKD + 2 * D); }
    size_t swa_halves() const { return (size_t) c.n_swa_visits * c.swa * LKD * 2; }
    // copy the SWA window [pos - swa, pos) between the rings and a checkpoint buffer (to_ckpt: ring -> buffer)
    void swa_window_copy(Shard& s, __half* buf, int pos, bool to_ckpt) {
        const int ring = swa_ring(), w = c.swa;
        const int p0 = pos - w;   // buffer row r <-> position p0 + r (rows with position < 0 are skipped)
        for (int kv = 0; kv < 2; ++kv)
            for (int vi = 0; vi < c.n_swa_visits; ++vi) {
                __half* rb = (kv ? s.swa_v : s.swa_k) + (size_t) vi * ring * LKD;
                __half* bb = buf + ((size_t) kv * c.n_swa_visits + vi) * w * LKD;
                int r = std::max(0, -p0);
                while (r < w) {
                    const int slot = (p0 + r) % ring;
                    const int n = std::min(w - r, ring - slot);
                    __half* a = rb + (size_t) slot * LKD;
                    __half* b = bb + (size_t) r * LKD;
                    if (to_ckpt) CK(pio.copy(b, a, (size_t) n * LKD * 2, s.st));
                    else CK(pio.copy(a, b, (size_t) n * LKD * 2, s.st));
                    r += n;
                }
            }
    }
    void hist_copy(Shard& s, float* buf, bool to_ckpt) {
        const size_t nk = (size_t) c.n_visits * 3 * LKD, nd = (size_t) c.n_visits * 3 * D;
        float* parts[4] = {s.khist, s.vhist, s.ahist, s.mhist};
        const size_t sz[4] = {nk, nk, nd, nd};
        size_t off = 0;
        for (int i = 0; i < 4; ++i) {
            if (to_ckpt) CK(pio.copy(buf + off, parts[i], sz[i] * 4, s.st));
            else CK(pio.copy(parts[i], buf + off, sz[i] * 4, s.st));
            off += sz[i];
        }
    }
    bool ckpt_save(int slot, int pos, std::string& err) {
        if (slot < 0 || slot >= o.max_checkpoints) { err = "checkpoint slot out of range"; return false; }
        if ((int) ckpts.size() < o.max_checkpoints) ckpts.resize(o.max_checkpoints);
        Ckpt& k = ckpts[slot];
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            CK(cudaSetDevice(s.dev));
            if (!k.hist[g]) {
                if (cudaMalloc(&k.hist[g], hist_floats() * 4) != cudaSuccess || cudaMalloc(&k.swa[g], swa_halves() * 2) != cudaSuccess) {
                    (void) cudaGetLastError(); err = "out of GPU memory for checkpoints"; return false;
                }
            }
            hist_copy(s, k.hist[g], true);
            swa_window_copy(s, k.swa[g], pos, true);
            if (ds_on) {
                const size_t rh = (size_t) dw[g].L[0].ring * DS_KVD;
                if (!k.dsr[g] && (cudaMalloc(&k.dsr[g], 4 * rh * 2) != cudaSuccess || cudaMalloc(&k.dsf[g], D * 4) != cudaSuccess)) {
                    (void) cudaGetLastError(); err = "out of GPU memory for checkpoints"; return false;
                }
                int j = 0;
                for (int il = 0; il < 3; ++il) {
                    if (!dw[g].L[il].swa) continue;
                    CK(cudaMemcpyAsync(k.dsr[g] + (j++) * rh, dw[g].L[il].kc, rh * 2, cudaMemcpyDeviceToDevice, s.st));
                    CK(cudaMemcpyAsync(k.dsr[g] + (j++) * rh, dw[g].L[il].vc, rh * 2, cudaMemcpyDeviceToDevice, s.st));
                }
                CK(cudaMemcpyAsync(k.dsf[g], db[g].frnn + (size_t) ds_frow * D, D * 4, cudaMemcpyDeviceToDevice, s.st));
            }
        }
        k.pos = pos;
        return true;
    }
    bool ckpt_restore(int slot, int& pos, std::string& err) {
        if (slot < 0 || slot >= (int) ckpts.size() || ckpts[slot].pos < 0) { err = "no such checkpoint"; return false; }
        Ckpt& k = ckpts[slot];
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            CK(cudaSetDevice(s.dev));
            hist_copy(s, k.hist[g], false);
            swa_window_copy(s, k.swa[g], k.pos, false);
            if (ds_on && k.dsr[g]) {
                const size_t rh = (size_t) dw[g].L[0].ring * DS_KVD;
                int j = 0;
                for (int il = 0; il < 3; ++il) {
                    if (!dw[g].L[il].swa) continue;
                    CK(cudaMemcpyAsync(dw[g].L[il].kc, k.dsr[g] + (j++) * rh, rh * 2, cudaMemcpyDeviceToDevice, s.st));
                    CK(cudaMemcpyAsync(dw[g].L[il].vc, k.dsr[g] + (j++) * rh, rh * 2, cudaMemcpyDeviceToDevice, s.st));
                }
                CK(cudaMemcpyAsync(db[g].frnn, k.dsf[g], D * 4, cudaMemcpyDeviceToDevice, s.st));
            }
        }
        if (ds_on) ds_frow = 0;
        pos = k.pos;
        return true;
    }

    // ================================================================ parked checkpoints (pinned host pool)
    // Record layout per GPU: conv histories, SWA window (as in Ckpt), drafter SWA rings + recurrent row, then the
    // global-attention K and V rows [0, pos) of every global visit and of the drafter's global layers.
    struct ParkRec { int id = 0, pos = 0; size_t off = 0, size = 0; uint64_t used = 0; };
    char* park_mem = nullptr; size_t park_cap = 0;
    std::vector<ParkRec> parked;
    bool park_evict = true;
    ParkIO pio;
    int park_next = 1; uint64_t park_clock = 0;
    size_t ds_ring_halves() const { return ds_on ? (size_t) dw[0].L[0].ring * DS_KVD : 0; }
    int ds_n_swa() const { int n = 0; if (ds_on) for (int il = 0; il < 3; ++il) n += dw[0].L[il].swa ? 1 : 0; return n; }
    int ds_n_glb() const { return ds_on ? 3 - ds_n_swa() : 0; }
    size_t park_gpu_bytes(int pos) const {
        size_t b = hist_floats() * 4 + swa_halves() * 2;
        if (ds_on) b += (size_t) 2 * ds_n_swa() * ds_ring_halves() * 2 + D * 4;
        b += (size_t) c.n_global_visits * 2 * pos * LKD * 2;
        b += (size_t) ds_n_glb() * 2 * pos * DS_KVD * 2;
        return (b + 255) & ~(size_t) 255;
    }
    // copy between the live state (global KV rows, drafter state) and a parked record; checkpoint part separately
    void park_copy(int g, char* base, int pos, bool to_host) {
        Shard& s = sh[g];
        auto cp = [&](void* host, void* dev, size_t n) {
            if (to_host) CK(pio.copy(host, dev, n, s.st));
            else CK(pio.copy(dev, host, n, s.st));
        };
        char* q = base + hist_floats() * 4 + swa_halves() * 2;
        if (ds_on) {
            const size_t rh = ds_ring_halves();
            for (int il = 0; il < 3; ++il) {
                if (!dw[g].L[il].swa) continue;
                cp(q, dw[g].L[il].kc, rh * 2); q += rh * 2;
                cp(q, dw[g].L[il].vc, rh * 2); q += rh * 2;
            }
            cp(q, db[g].frnn + (size_t) (to_host ? ds_frow : 0) * D, D * 4); q += D * 4;
        }
        const size_t rows = (size_t) pos * LKD * 2;
        for (int kv = 0; kv < c.n_global_visits; ++kv) {
            cp(q, s.glb_k + (size_t) kv * o.max_ctx * LKD, rows); q += rows;
            cp(q, s.glb_v + (size_t) kv * o.max_ctx * LKD, rows); q += rows;
        }
        if (ds_on) {
            const size_t dr = (size_t) pos * DS_KVD * 2;
            for (int il = 0; il < 3; ++il) {
                if (dw[g].L[il].swa) continue;
                cp(q, dw[g].L[il].kc, dr); q += dr;
                cp(q, dw[g].L[il].vc, dr); q += dr;
            }
        }
    }
    // first-fit in the pool, dropping least recently used records until the request fits
    bool park_alloc(size_t n, size_t& off) {
        if (!park_mem || n > park_cap) return false;
        for (;;) {
            std::sort(parked.begin(), parked.end(), [](const ParkRec& a, const ParkRec& b) { return a.off < b.off; });
            size_t at = 0;
            bool fit = false;
            for (const ParkRec& r : parked) { if (r.off - at >= n) { fit = true; break; } at = r.off + r.size; }
            if (fit || park_cap - at >= n) { off = at; return true; }
            if (!park_evict || parked.empty()) return false;
            auto lru = std::min_element(parked.begin(), parked.end(), [](const ParkRec& a, const ParkRec& b) { return a.used < b.used; });
            parked.erase(lru);
        }
    }
    // write checkpoint k (+ live global KV rows, drafter state) as a record at `rec` (pool memory or pio.base)
    void park_into(const Ckpt& k, char* rec) {
        const size_t per = park_gpu_bytes(k.pos);
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            char* base = rec + g * per;
            CK(pio.copy(base, k.hist[g], hist_floats() * 4, sh[g].st));
            CK(pio.copy(base + hist_floats() * 4, k.swa[g], swa_halves() * 2, sh[g].st));
            // drafter state: from the checkpoint copies when present (they belong to position k.pos)
            park_copy(g, base, k.pos, true);
            if (ds_on && k.dsr[g]) {
                char* q = base + hist_floats() * 4 + swa_halves() * 2;
                const size_t rh = ds_ring_halves();
                CK(pio.copy(q, k.dsr[g], (size_t) 2 * ds_n_swa() * rh * 2, sh[g].st));
                CK(pio.copy(q + (size_t) 2 * ds_n_swa() * rh * 2, k.dsf[g], D * 4, sh[g].st));
            }
        }
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamSynchronize(sh[g].st)); }
    }
    void unpark_from(char* rec, int pos) {
        const size_t per = park_gpu_bytes(pos);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            CK(cudaSetDevice(s.dev));
            char* base = rec + g * per;
            hist_copy(s, (float*) base, false);
            swa_window_copy(s, (__half*) (base + hist_floats() * 4), pos, false);
            park_copy(g, base, pos, false);
        }
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamSynchronize(sh[g].st)); }
        if (ds_on) ds_frow = 0;
    }
    int park(int slot, std::string& err) {
        if (slot < 0 || slot >= (int) ckpts.size() || ckpts[slot].pos < 0) { err = "no such checkpoint"; return 0; }
        const Ckpt& k = ckpts[slot];
        const size_t per = park_gpu_bytes(k.pos);
        size_t off = 0;
        if (!park_alloc(NG * per, off)) return 0;
        park_into(k, park_mem + off);
        ParkRec r; r.id = park_next++; r.pos = k.pos; r.off = off; r.size = NG * per; r.used = ++park_clock;
        parked.push_back(r);
        return r.id;
    }
    bool park_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err) {
        if (slot < 0 || slot >= (int) ckpts.size() || ckpts[slot].pos < 0) { err = "no such checkpoint"; return false; }
        const Ckpt& k = ckpts[slot];
        pos = k.pos; bytes = NG * park_gpu_bytes(k.pos);
        try { pio.open(path, bytes, true); park_into(k, pio.base); } catch (const std::exception& e) { pio.close(); err = e.what(); return false; }
        pio.close();
        return true;
    }
    bool unpark_file(const std::string& path, int pos, size_t bytes, std::string& err) {
        if (bytes != NG * park_gpu_bytes(pos)) { err = "record does not match this model"; return false; }
        try { pio.open(path, bytes, false); unpark_from(pio.base, pos); } catch (const std::exception& e) { pio.close(); err = e.what(); return false; }
        pio.close();
        return true;
    }
    bool unpark(int id, int& pos, std::string& err) {
        auto it = std::find_if(parked.begin(), parked.end(), [&](const ParkRec& r) { return r.id == id; });
        if (it == parked.end()) { err = "parked sequence was dropped"; return false; }
        unpark_from(park_mem + it->off, it->pos);
        it->used = ++park_clock;
        pos = it->pos;
        return true;
    }

    // ================================================================ batched prefill
    void alloc_prefill() {
        const size_t MB = o.max_batch, RD = MB * D;
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            PBuf& b = pb[g];
            b.tok = dalloc<int32_t>(MB);
            b.cur = dalloc<float>(RD); b.prelude = dalloc<float>(RD); b.bank_out = dalloc<float>(RD);
            b.blocks = dalloc<float>(16 * RD);
            for (auto& p : b.in) p = dalloc<float>(RD);
            b.mlp_in = dalloc<float>(RD); b.msgs = dalloc<float>(4 * RD); b.cat = dalloc<float>(2 * RD);
            b.cgate = dalloc<float>(MB * 64); b.cG = dalloc<float>(RD); b.cF = dalloc<float>(RD);
            for (auto& p : b.ctrl_out) p = dalloc<float>(RD);
            b.q = dalloc<float>(MB * LQD); b.gate = dalloc<float>(MB * LQD); b.r = dalloc<float>(MB * LQH * DREL);
            b.sink = dalloc<float>(MB * LQH); b.kraw = dalloc<float>(MB * LKD); b.vraw = dalloc<float>(MB * LKD);
            b.kdyn = dalloc<float>(MB * 16); b.vdyn = dalloc<float>(MB * 16); b.attn = dalloc<float>(MB * LQD);
            b.part = dalloc<float>(RD); b.red = dalloc<float>(RD); b.rlog = dalloc<float>(MB * 128);
            b.wts = dalloc<float>(MB * TOPK); b.ids = dalloc<int>(MB * TOPK);
            b.cnt = dalloc<int>(128); b.off = dalloc<int>(128); b.list = dalloc<int>(MB * TOPK); b.posof = dalloc<int>(MB * TOPK);
            b.tiles = dalloc<int>(MB * TOPK / 16 + 256);
            b.act = dalloc<float>(MB * TOPK * LINTER); b.ybuf = dalloc<float>(MB * TOPK * D);
            b.recv = dalloc<float>(2 * RD); b.flag = dalloc<unsigned>(2 * ARM_NB);
            b.splitk = dalloc<float>((size_t) 224 * GM_BM * GM_BN);   // splits * tiles < 224
        }
    }
    // small-N GEMMs (few tiles) are split along K into a scratch buffer and reduced in a fixed order
    template <int BT>
    void sgemm(Shard& s, const float* A, int lda, const void* B, int ldb, float* C, int ldc, int M, int N, int K) {
        const int tiles = ((N + GM_BN - 1) / GM_BN) * ((M + GM_BM - 1) / GM_BM);
        int splits = 1;
        while (tiles * splits < 112 && splits < 16 && tiles * splits * 2 < 224 && K % (GM_BK * splits * 2) == 0) splits *= 2;
        dim3 grid((N + GM_BN - 1) / GM_BN, (M + GM_BM - 1) / GM_BM, splits);
        const bool h = BT == 0 && o.fp16_trunk;
        if (splits == 1) {
            if (h) k_sgemm_nt_x<2><<<grid, 256, 0, s.st>>>(A, lda, B, ldb, C, ldc, M, N, K);
            else k_sgemm_nt<BT><<<grid, 256, 0, s.st>>>(A, lda, B, ldb, C, ldc, M, N, K);
            return;
        }
        PBuf& b = pb[s.dev];
        if (h) k_sgemm_nt_x<2><<<grid, 256, 0, s.st>>>(A, lda, B, ldb, b.splitk, N, M, N, K);
        else k_sgemm_nt<BT><<<grid, 256, 0, s.st>>>(A, lda, B, ldb, b.splitk, N, M, N, K);
        const int n = M * N;
        k_splitk_reduce<<<(n + 255) / 256, 256, 0, s.st>>>(b.splitk, C, n, splits, M, N, ldc);
    }
    // grouped GEMM: {A, lda, B, bt, C, ldc, N, K}
    struct GJob { const float* A; int lda; const void* B; int bt; float* C; int ldc; int N; int K; };
    void sgemm_grouped(Shard& s, std::initializer_list<GJob> jobs, int M) {
        GGArgs a{};
        int tiles = 0;
        for (const GJob& j : jobs) {
            if (a.nseg == GG_MAXSEG) throw std::runtime_error("sgemm_grouped: too many segments");
            a.s[a.nseg++] = GSeg{j.A, j.B, j.C, j.lda, j.K, j.ldc, j.N, j.K, (j.bt == 0 && o.fp16_trunk) ? 2 : j.bt, tiles};
            tiles += (j.N + GM_BN - 1) / GM_BN;
        }
        a.M = M;
        k_sgemm_grouped<<<dim3(tiles, (M + GM_BM - 1) / GM_BM), 256, 0, s.st>>>(a);
    }
    void mix_m(Shard& s, const std::vector<const float*>& st, const float* q, int nq, std::vector<float*> outs,
               std::vector<const float*> nw, int M) {
        MixMArgs a{};
        if ((int) st.size() > MIX_MAXS) throw std::runtime_error("mix: too many states");
        for (size_t i = 0; i < st.size(); ++i) a.s[i] = st[i];
        a.ns = (int) st.size(); a.q = q; a.nq = nq; a.eps = c.eps;
        for (int i = 0; i < nq; ++i) { a.out[i] = outs[i]; a.nw[i] = i < (int) nw.size() ? nw[i] : nullptr; }
        k_mix_m<<<M, D / 4, 0, s.st>>>(a);
    }
    void allreduce_m(int g, const float* local, float* out, int M, unsigned seq) {
        PBuf& b = pb[g]; PBuf& p = pb[1 - g];
        ArMArgs a{local, out, p.recv, b.recv, p.flag, b.flag, seq, M * D};
        k_allreduce_m<<<ARM_NB, 512, 0, sh[g].st>>>(a);
    }
    // controller: out = (1 - tanh(Wf g)) cur + tanh(Wg g) msg, g = Wd [rms(cur), rms(msg)]
    void ctrl_m(Shard& s, PBuf& b, float* const* cw, const float* cur, const float* msg, float* out, int M) {
        k_rmsnorm_m<<<M, 256, 0, s.st>>>(cur, nullptr, b.cat, 2 * D, c.eps);
        k_rmsnorm_m<<<M, 256, 0, s.st>>>(msg, nullptr, b.cat + D, 2 * D, c.eps);
        sgemm<1>(s, b.cat, 2 * D, cw[0], 2 * D, b.cgate, 64, M, 64, 2 * D);
        sgemm<1>(s, b.cgate, 64, cw[1], 64, b.cG, D, M, D, 64);
        sgemm<1>(s, b.cgate, 64, cw[2], 64, b.cF, D, M, D, 64);
        const int n = M * D;
        k_ctrl_out_m<<<(n + 255) / 256, 256, 0, s.st>>>(b.cG, b.cF, cur, msg, out, n);
    }
    // ---- prefill all-reduce with column groups: group h's partial is copied to the peer by the copy engine while the
    // next group computes; the receiver sums (part + recv) inside the conv/residual epilogue.
    static constexpr int AR_ATT_G = 2, AR_MOE_G = 3;
    float* pgrp(PBuf& b, int M, int ng, int h) { return b.part + (size_t) h * M * (D / ng); }
    float* rgrp(PBuf& b, unsigned seq, int M, int ng, int h) { return b.recv + (size_t) (seq & 1) * o.max_batch * D + (size_t) h * M * (D / ng); }
    void ar_send(int g, int kind, int M, int ng, int h, unsigned seq) {
        Shard& s = sh[g]; Shard& p = sh[1 - g];
        const size_t bytes = (size_t) M * (D / ng) * 4;
        CK(cudaEventRecord(s.ev_ready[kind][h], s.st));
        CK(cudaStreamWaitEvent(s.cst, s.ev_ready[kind][h], 0));
        CK(cudaMemcpyPeerAsync(rgrp(pb[1 - g], seq, M, ng, h), p.dev, pgrp(pb[g], M, ng, h), s.dev, bytes, s.cst));
        CK(cudaEventRecord(s.ev_sent[kind][h], s.cst));
    }
    void ar_finish(int g, int kind, int M, int ng, unsigned seq, float* hist, const float* w, float* block_dst, int boundary) {
        Shard& s = sh[g]; Shard& p = sh[1 - g]; PBuf& b = pb[g];
        const int cg = D / ng;
        for (int h = 0; h < ng; ++h) {
            CK(cudaStreamWaitEvent(s.st, p.ev_sent[kind][h], 0));
            const int n = M * cg;
            k_ar_sum_conv<<<(n + 255) / 256, 256, 0, s.st>>>(pgrp(b, M, ng, h), rgrp(b, seq, M, ng, h), cg, h * cg, M, hist, w,
                                                             b.cur, block_dst, boundary, b.red);
        }
        k_hist_update<<<(D + 255) / 256, 256, 0, s.st>>>(hist, b.red, M, D);
    }
    struct PV { int ip, pass, kvslot; bool swa, ctrl, boundary; int slot; };
    PV pv_info(int v, const Plan& pl) {
        PV x; x.ip = c.visit_phys[v]; x.pass = c.visit_pass[v]; x.kvslot = c.visit_kv[v]; x.swa = c.is_swa[x.ip];
        x.ctrl = x.pass > 0; x.boundary = x.ip % c.block == 0; x.slot = x.boundary ? pl.next_slot : -1;
        return x;
    }
    // phase A: depth mix, controllers, projections, attention, wo (column groups) + sends
    void pvisit_a(int g, int v, Plan& pl, int M, int pos0, unsigned seq) {
        Shard& s = sh[g]; PBuf& b = pb[g];
        const PV x = pv_info(v, pl);
        const LayerW& W = s.L[x.ip];
        const bool swa = x.swa, ctrl = x.ctrl;
        const size_t RD = (size_t) o.max_batch * D;
        auto blk = [&](int i) -> float* { return b.blocks + (size_t) i * RD; };
        std::vector<const float*> st;
        for (int y : pl.blocks) st.push_back(blk(y));
        st.push_back(b.cur);
        const int nin = swa ? 1 : 3;
        std::vector<const float*> nws;
        if (swa) nws = {W.attn_norm}; else nws = {W.qn, W.kn, W.vn};
        if (x.ip > 0) mix_m(s, st, s.attn_q[x.ip], nin, {b.in[0], b.in[1], b.in[2]}, ctrl ? std::vector<const float*>{} : nws, M);
        else for (int j = 0; j < nin; ++j) k_rmsnorm_m<<<M, 256, 0, s.st>>>(b.cur, nws[j], b.in[j], D, c.eps);
        if (ctrl) {
            std::vector<const float*> bs;
            for (int y : pl.bank) bs.push_back(blk(y));
            bs.push_back(b.bank_out);
            mix_m(s, bs, s.msg_q[x.ip], 4, {b.msgs, b.msgs + RD, b.msgs + 2 * RD, b.msgs + 3 * RD}, {}, M);
            for (int j = 0; j < 3; ++j) ctrl_m(s, b, W.cw[j], b.in[swa ? 0 : j], b.msgs + j * RD, b.ctrl_out[j], M);
            for (int j = 0; j < 3; ++j) k_rmsnorm_m<<<M, 256, 0, s.st>>>(b.ctrl_out[j], swa ? W.attn_norm : nws[j], b.in[j], D, c.eps);
        }
        const float* x0 = b.in[0];
        const float* x1 = (swa && !ctrl) ? b.in[0] : b.in[1];
        const float* x2 = (swa && !ctrl) ? b.in[0] : b.in[2];
        if (swa) sgemm_grouped(s, {{x0, D, W.wq, 0, b.q, LQD, LQD, D}, {x0, D, W.wg, 0, b.gate, LQD, LQD, D},
                                   {x0, D, W.wr, 0, b.r, LQH * DREL, LQH * DREL, D}, {x0, D, W.sink, 1, b.sink, LQH, LQH, D},
                                   {x1, D, W.wk, 0, b.kraw, LKD, LKD, D}, {x2, D, W.wv, 0, b.vraw, LKD, LKD, D}}, M);
        else sgemm_grouped(s, {{x0, D, W.wq, 0, b.q, LQD, LQD, D}, {x0, D, W.wg, 0, b.gate, LQD, LQD, D},
                               {x0, D, W.wr, 0, b.r, LQH * DREL, LQH * DREL, D}, {x0, D, W.sink, 1, b.sink, LQH, LQH, D},
                               {x1, D, W.wk, 0, b.kraw, LKD, LKD, D}, {x2, D, W.wv, 0, b.vraw, LKD, LKD, D},
                               {x1, D, W.kdyn, 1, b.kdyn, 16, 16, D}, {x2, D, W.vdyn, 1, b.vdyn, 16, 16, D}}, M);
        __half* kc = kcache(s, swa, x.kvslot);
        __half* vc = vcache(s, swa, x.kvslot);
        const int ring = swa ? swa_ring() : o.max_ctx;
        float* kh = s.khist + (size_t) v * 3 * LKD;
        float* vh = s.vhist + (size_t) v * 3 * LKD;
        k_qr_prep_m<<<dim3(M, LQH), HD, 0, s.st>>>(b.q, b.r, W.qclip, W.rclip, pos0, swa ? 0 : 1, c.qk_clip, c.rel_clip, c.log_alpha, c.log_floor);
        k_kv_m<<<dim3(M, LKV), HD, 0, s.st>>>(b.kraw, b.vraw, b.kdyn, b.vdyn, W.kconv, W.vconv, kh, vh, kc, vc, pos0, ring,
                                               swa ? 0 : 1, c.qk_clip, c.eps);
        k_hist_update<<<(LKD + 127) / 128, 128, 0, s.st>>>(kh, b.kraw, M, LKD);
        k_hist_update<<<(LKD + 127) / 128, 128, 0, s.st>>>(vh, b.vraw, M, LKD);
        FlashArgs fa{b.q, b.r, kc, vc, W.relp, b.sink, b.gate, b.attn, M, pos0, ring, swa ? c.swa : o.max_ctx + 1};
        if (o.fp16_attn) k_flash_h<<<dim3((M + FH_BQ - 1) / FH_BQ, LQH), 128, 0, s.st>>>(fa);
        else k_flash_x<4><<<dim3((M + FA_BQ - 1) / FA_BQ, LQH), 256, 0, s.st>>>(fa);
        const int cg = D / AR_ATT_G;
        for (int h = 0; h < AR_ATT_G; ++h) {
            sgemm<0>(s, b.attn, LQD, W.wo + (size_t) h * cg * LQD, LQD, pgrp(b, M, AR_ATT_G, h), cg, M, cg, LQD);
            ar_send(g, 0, M, AR_ATT_G, h, seq);
        }
    }
    // phase B: attention all-reduce epilogue, MLP mix/controller, router, experts (down in column groups) + sends
    void pvisit_b(int g, int v, Plan& pl, int M, unsigned seq) {
        Shard& s = sh[g]; PBuf& b = pb[g];
        const PV x = pv_info(v, pl);
        const LayerW& W = s.L[x.ip];
        const size_t RD = (size_t) o.max_batch * D;
        auto blk = [&](int i) -> float* { return b.blocks + (size_t) i * RD; };
        ar_finish(g, 0, M, AR_ATT_G, seq, s.ahist + (size_t) v * 3 * D, W.aconv, x.boundary ? blk(x.slot) : nullptr, x.boundary ? 1 : 0);
        std::vector<const float*> st2;
        for (int y : pl.blocks) st2.push_back(blk(y));
        if (x.boundary) st2.push_back(blk(x.slot));
        st2.push_back(b.cur);
        mix_m(s, st2, s.mlp_q[x.ip], 1, {b.mlp_in}, x.ctrl ? std::vector<const float*>{} : std::vector<const float*>{W.mlp_norm}, M);
        if (x.ctrl) {
            ctrl_m(s, b, W.cw[3], b.mlp_in, b.msgs + 3 * RD, b.ctrl_out[0], M);
            k_rmsnorm_m<<<M, 256, 0, s.st>>>(b.ctrl_out[0], W.mlp_norm, b.mlp_in, D, c.eps);
        }
        sgemm<1>(s, b.mlp_in, D, W.router, D, b.rlog, 128, M, 128, D);
        k_topk_m<<<(M + 7) / 8, 256, 0, s.st>>>(b.rlog, W.rbias, b.ids, b.wts, M, c.route_scale);
        const int bm = M * TOPK / c.n_exp >= 16 ? 64 : 32;
        const int tcap = M * TOPK / bm + c.n_exp;     // >= sum_e ceil(cnt_e / bm)
        k_moe_group<<<1, 1024, 0, s.st>>>(b.ids, M, b.cnt, b.off, b.list, b.posof, b.tiles, bm, tcap);
        MoeArgs ma{W.experts, W.estride, W.efmt, W.eouter, b.cnt, b.off, b.list, b.tiles, 0, b.mlp_in, b.act, b.ybuf, c.situ_beta, c.situ_lb};
        const bool h16 = o.fp16_moe && W.efmt == 0;
        if (bm == 64) { if (h16) k_moe_gemm_h2<false, 64><<<dim3(2 * LINTER / GM_BN, tcap), 256, 0, s.st>>>(ma);
                        else k_moe_gemm<false, 64><<<dim3(2 * LINTER / GM_BN, tcap), 256, 0, s.st>>>(ma); }
        else { if (h16) k_moe_gemm_h<false, 32><<<dim3(2 * LINTER / GM_BN, tcap), 128, 0, s.st>>>(ma);
               else k_moe_gemm<false, 32><<<dim3(2 * LINTER / GM_BN, tcap), 128, 0, s.st>>>(ma); }
        const int cg = D / AR_MOE_G, tpg = cg / GM_BN;
        for (int h = 0; h < AR_MOE_G; ++h) {
            ma.ntile0 = h * tpg;
            if (bm == 64) { if (h16) k_moe_gemm_h2<true, 64><<<dim3(tpg, tcap), 256, 0, s.st>>>(ma);
                            else k_moe_gemm<true, 64><<<dim3(tpg, tcap), 256, 0, s.st>>>(ma); }
            else { if (h16) k_moe_gemm_h<true, 32><<<dim3(tpg, tcap), 128, 0, s.st>>>(ma);
                   else k_moe_gemm<true, 32><<<dim3(tpg, tcap), 128, 0, s.st>>>(ma); }
            k_moe_reduce_cols<<<M, 192, 0, s.st>>>(b.ybuf, b.posof, b.wts, pgrp(b, M, AR_MOE_G, h), h * cg, cg);
            ar_send(g, 1, M, AR_MOE_G, h, seq + 1);
        }
    }
    // phase C: MLP all-reduce epilogue
    void pvisit_c(int g, int v, Plan& pl, int M, unsigned seq) {
        Shard& s = sh[g];
        const PV x = pv_info(v, pl);
        ar_finish(g, 1, M, AR_MOE_G, seq, s.mhist + (size_t) v * 3 * D, s.L[x.ip].mconv, nullptr, 0);
    }
    bool prefill_chunk(const int32_t* toks, int M, int pos0, bool head, std::string& err) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; PBuf& b = pb[g];
            CK(cudaSetDevice(s.dev));
            CK(cudaMemcpyAsync(b.tok, toks, (size_t) M * 4, cudaMemcpyHostToDevice, s.st));
            k_embed_norm_m<<<M, 256, 0, s.st>>>(s.embed, b.tok, s.embed_norm, b.cur, c.eps, img_rows);
        }
        const size_t RD = (size_t) o.max_batch * D, nb = (size_t) M * D * 4;
        Plan pl;
        for (int v = 0; v < c.n_visits; ++v) {
            const int ip = c.visit_phys[v], pass = c.visit_pass[v];
            if (v == c.core_start) {
                for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaMemcpyAsync(pb[g].prelude, pb[g].cur, nb, cudaMemcpyDeviceToDevice, sh[g].st)); }
                pl.prelude_blocks = pl.blocks;
            }
            if (ip == c.core_start && pass > 0) {
                pl.bank.assign(pl.blocks.begin() + pl.prelude_blocks.size() + 1, pl.blocks.end());
                for (int g = 0; g < NG; ++g) {
                    CK(cudaSetDevice(sh[g].dev));
                    CK(cudaMemcpyAsync(pb[g].bank_out, pb[g].cur, nb, cudaMemcpyDeviceToDevice, sh[g].st));
                    CK(cudaMemcpyAsync(pb[g].cur, pb[g].prelude, nb, cudaMemcpyDeviceToDevice, sh[g].st));
                }
                pl.blocks = pl.prelude_blocks;
            }
            const unsigned seq0 = pf_seq + 1;
            const int tap = tap_index(v);
            if (tap >= 0 && ds_on)
                for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaMemcpyAsync(db[g].ptap[tap], pb[g].cur, nb, cudaMemcpyDeviceToDevice, sh[g].st)); }
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); pvisit_a(g, v, pl, M, pos0, seq0); }
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); pvisit_b(g, v, pl, M, seq0); }
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); pvisit_c(g, v, pl, M, seq0 + 1); }
            pf_seq += 2;
            if (ip % c.block == 0) { pl.blocks.push_back(pl.next_slot++); if (pl.next_slot > 16) { err = "block slots"; return false; } }
        }
        if (ds_on)
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g]; PBuf& b = pb[g]; DsBuf& B = db[g];
                CK(cudaSetDevice(s.dev));
                std::vector<const float*> st;
                for (int x : pl.blocks) st.push_back(b.blocks + (size_t) x * RD);
                st.push_back(b.cur);
                mix_m(s, st, s.out_query, 1, {B.ptap[3]}, {s.out_norm}, M);
                for (int i0 = 0; i0 < M; i0 += VMT) {
                    const size_t ro = (size_t) i0 * D;
                    const float* tp[3] = {B.ptap[0] + ro, B.ptap[1] + ro, B.ptap[2] + ro};
                    ds_ingest(g, tp, B.ptap[3] + ro, std::min(VMT, M - i0), nullptr, pos0 + i0);
                }
                ds_frow = (M - 1) % VMT;
            }
        if (!head) return true;
        // output head on the last token
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; PBuf& b = pb[g];
            CK(cudaSetDevice(s.dev));
            std::vector<const float*> st;
            for (int x : pl.blocks) st.push_back(b.blocks + (size_t) x * RD + (size_t) (M - 1) * D);
            st.push_back(b.cur + (size_t) (M - 1) * D);
            mix(s, st, s.out_query, 1, {s.hnorm}, {s.out_norm});
            gemv(s, {{s.unembed, s.hnorm, s.logits, VLOC, D, 0}}, c.softcap);
            const int nvalid = std::min(VLOC, c.vocab - VLOC * g);
            k_argmax<<<1, 1024, 0, s.st>>>(s.logits, nvalid, VLOC * g, s.bestv, s.besti);
        }
        return true;
    }
    const float* img_rows = nullptr;   // picture rows read by prompt tokens < 0
    bool prefill(const int32_t* toks, int n, int pos, float* logits, std::string& err) {
        if (n <= 0) { err = "empty prefill"; return false; }
        if (!img_rows) for (int i = 0; i < n; ++i) if (toks[i] < 0) { err = "picture tokens without picture rows"; return false; }
        if (pos + n > o.max_ctx) { err = "prefill beyond max_ctx"; return false; }
        for (int i = 0; i < n; i += o.max_batch) {
            const int m = std::min(o.max_batch, n - i);
            if (!prefill_chunk(toks + i, m, pos + i, i + m == n, err)) return false;
        }
        finish(logits);
        return true;
    }


    // debug: per-visit state after n decode steps vs one n-token prefill
    void snapshot(int n, std::vector<std::vector<float>>& out) {
        out.clear();
        for (int v = 0; v < c.n_visits; ++v) {
            const int ip = c.visit_phys[v];
            const bool swa = c.is_swa[ip];
            std::vector<float> st;
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                CK(cudaSetDevice(s.dev)); CK(cudaDeviceSynchronize());
                auto grab = [&](const float* p, size_t cnt) { size_t o0 = st.size(); st.resize(o0 + cnt); CK(cudaMemcpy(st.data() + o0, p, cnt * 4, cudaMemcpyDeviceToHost)); };
                grab(s.khist + (size_t) v * 3 * LKD, 3 * LKD); grab(s.vhist + (size_t) v * 3 * LKD, 3 * LKD);
                grab(s.ahist + (size_t) v * 3 * D, 3 * D); grab(s.mhist + (size_t) v * 3 * D, 3 * D);
                std::vector<__half> kh((size_t) n * LKD), vh((size_t) n * LKD);
                CK(cudaMemcpy(kh.data(), kcache(s, swa, c.visit_kv[v]), kh.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(vh.data(), vcache(s, swa, c.visit_kv[v]), vh.size() * 2, cudaMemcpyDeviceToHost));
                for (auto h : kh) st.push_back(__half2float(h));
                for (auto h : vh) st.push_back(__half2float(h));
            }
            out.push_back(std::move(st));
        }
    }
    void zero_state() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            CK(cudaSetDevice(s.dev));
            CK(cudaMemset(s.khist, 0, (size_t) c.n_visits * 3 * LKD * 4)); CK(cudaMemset(s.vhist, 0, (size_t) c.n_visits * 3 * LKD * 4));
            CK(cudaMemset(s.ahist, 0, (size_t) c.n_visits * 3 * D * 4)); CK(cudaMemset(s.mhist, 0, (size_t) c.n_visits * 3 * D * 4));
            CK(cudaMemset(s.swa_k, 0, (size_t) c.n_swa_visits * swa_ring() * LKD * 2)); CK(cudaMemset(s.swa_v, 0, (size_t) c.n_swa_visits * swa_ring() * LKD * 2));
            CK(cudaMemset(s.glb_k, 0, (size_t) c.n_global_visits * o.max_ctx * LKD * 2)); CK(cudaMemset(s.glb_v, 0, (size_t) c.n_global_visits * o.max_ctx * LKD * 2));
            CK(cudaDeviceSynchronize());
        }
    }
    void pf_check(const int32_t* toks, int n) {
        std::string err;
        std::vector<std::vector<float>> A, B;
        zero_state();
        for (int t = 0; t < n; ++t) decode(toks[t], t, nullptr, err);
        snapshot(n, A);
        const int dec_best = last_best;
        zero_state();
        prefill(toks, n, 0, nullptr, err);
        snapshot(n, B);
        std::fprintf(stderr, "[pfcheck] n=%d argmax decode %d prefill %d\n", n, dec_best, last_best);
        const char* part[] = {"khist", "vhist", "ahist", "mhist", "kcache", "vcache"};
        for (int v = 0; v < c.n_visits; ++v) {
            // per GPU layout: khist 3*LKD, vhist 3*LKD, ahist 3D, mhist 3D, kc n*LKD, vc n*LKD
            const size_t sz[6] = {3 * (size_t) LKD, 3 * (size_t) LKD, 3 * (size_t) D, 3 * (size_t) D, (size_t) n * LKD, (size_t) n * LKD};
            size_t off = 0;
            std::string line;
            for (int g = 0; g < NG; ++g)
                for (int k2 = 0; k2 < 6; ++k2) {
                    double num = 0, den = 0;
                    for (size_t i = 0; i < sz[k2]; ++i) { const double d = A[v][off + i] - B[v][off + i]; num += d * d; den += (double) A[v][off + i] * A[v][off + i]; }
                    off += sz[k2];
                    const double rel = std::sqrt(num / (den + 1e-30));
                    if (rel > 1e-3) { char buf[96]; std::snprintf(buf, 96, " g%d:%s=%.2e", g, part[k2], rel); line += buf; }
                }
            std::fprintf(stderr, "[pfcheck] visit %2d (phys %2d pass %d %s)%s\n", v, c.visit_phys[v], c.visit_pass[v],
                         c.is_swa[c.visit_phys[v]] ? "swa" : "glb", line.empty() ? " ok" : line.c_str());
        }
    }

    // ================================================================ speculative verification (M <= VMT tokens)
    void alloc_verify() {
        const size_t RD = (size_t) VMT * D;
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            VBuf& b = vb[g];
            b.tok = dalloc<int>(VMT); b.pos = dalloc<int>(1); b.nacc = dalloc<int>(1); b.base = dalloc<unsigned>(1);
            b.cur = dalloc<float>(RD); b.prelude = dalloc<float>(RD); b.bank_out = dalloc<float>(RD);
            b.blocks = dalloc<float>(16 * RD);
            for (auto& p : b.in) p = dalloc<float>(RD);
            b.mlp_in = dalloc<float>(RD); b.msgs = dalloc<float>(4 * RD); b.cat = dalloc<float>(3 * 2 * RD);
            b.cgate = dalloc<float>(3 * VMT * 64); b.cG = dalloc<float>(3 * RD); b.cF = dalloc<float>(3 * RD);
            for (auto& p : b.ctrl_out) p = dalloc<float>(RD);
            b.q = dalloc<float>(VMT * LQD); b.gate = dalloc<float>(VMT * LQD); b.r = dalloc<float>(VMT * LQH * DREL);
            b.sink = dalloc<float>(VMT * LQH); b.kdyn = dalloc<float>(VMT * 16); b.vdyn = dalloc<float>(VMT * 16);
            b.attn = dalloc<float>(VMT * LQD); b.part = dalloc<float>(RD); b.rlog = dalloc<float>(VMT * 128);
            b.wts = dalloc<float>(VMT * TOPK); b.ids = dalloc<int>(VMT * TOPK);
            b.cnt = dalloc<int>(128); b.off = dalloc<int>(128); b.list = dalloc<int>(VMT * TOPK); b.posof = dalloc<int>(VMT * TOPK);
            b.tiles = dalloc<int>(VMT * TOPK + 16); b.routectr = dalloc<unsigned>(1);
            b.act = dalloc<float>((size_t) VMT * TOPK * LINTER); b.ybuf = dalloc<float>((size_t) VMT * TOPK * D);
            b.hn = dalloc<float>(RD); b.logits = dalloc<float>((size_t) VMT * VLOC);
            b.bestv = dalloc<float>(VMT); b.besti = dalloc<int>(VMT);
            const size_t np = (size_t) VMT * DS_H * 64;     // rows x splits (drafter: 24 heads)
            b.pm = dalloc<float>(np); b.pl = dalloc<float>(np); b.po = dalloc<float>(np * HD);
            b.sk = dalloc<float>((size_t) c.n_visits * VMT * LKD); b.sv = dalloc<float>((size_t) c.n_visits * VMT * LKD);
            b.sa = dalloc<float>((size_t) c.n_visits * RD); b.sm = dalloc<float>((size_t) c.n_visits * RD);
            b.recv = dalloc<float>(2 * RD); b.flag = dalloc<unsigned>(2 * ARV_NB); b.flag2 = dalloc<unsigned>(2 * VMT * 16);
            for (auto& p : b.taps) p = dalloc<float>(RD);
            gv_part[g] = dalloc<float>(GV_PART); gv_ctr[g] = dalloc<unsigned>(GV_CTRS);
            b.gc = dalloc<float>(4 * VMT * 64); b.gm = dalloc<float>(4 * VMT * 64); b.inv = dalloc<float>(8 * VMT);
            b.mixpart = dalloc<float>((size_t) VMT * MIX_PART); b.mixctr = dalloc<unsigned>(VMT);
            b.msgs_all = dalloc<float>(48 * RD); b.mt = dalloc<float>(48 * CMT); b.minv = dalloc<float>(48 * VMT);
            b.mmpart = dalloc<float>((size_t) 12 * VMT * MIX_PART); b.mmctr = dalloc<unsigned>(12 * VMT);
            for (auto& p : b.cin) p = dalloc<float>(RD);
            b.cmlp = dalloc<float>(RD); b.ctrctr = dalloc<unsigned>(32);
        }
        CK(cudaMallocHost(&h_vio, 64 * sizeof(int32_t)));
        CK(cudaMallocHost(&h_vbest, 4 * VMT * sizeof(float)));
    }
    static int gv_mt(int M) { return M <= 2 ? 2 : M <= 4 ? 4 : M <= 8 ? 8 : 16; }
    // multi-row GEMV launch: {W, sc, x, y, rows, cols, ldw, ldx, ldy, fmt, accum}. Rows per warp 8; K is split across
    // blocks until the launch has ~224 blocks (partials in per-GPU scratch, reduced by the last block of each row group).
    struct GV { const void* W; const float* sc; const float* x; float* y; int rows, cols, ldw, ldx, ldy, fmt, accum; };
    float* gv_part[NG] = {}; unsigned* gv_ctr[NG] = {};
    static constexpr size_t GV_PART = (size_t) 1 << 24; static constexpr int GV_CTRS = 16384;
    void gemv_v(Shard& s, std::initializer_list<GV> segs, int M, float softcap = 0.f) { gemv_vec(s, std::vector<GV>(segs), M, softcap); }
    void gemv_vec(Shard& s, const std::vector<GV>& segs, int M, float softcap = 0.f) {
        const int MT = gv_mt(M);
        if (M <= 4) {   // warp-per-row kernels: 2 rows per warp up to 3 tokens, 4 at 4 (measured), int8 rows 1 per warp
            bool ok = true, nofmt2 = true;
            for (const GV& g : segs) { ok = ok && g.cols % 8 == 0 && g.ldw % 8 == 0 && g.ldx % 4 == 0; nofmt2 = nofmt2 && g.fmt != 2; }
            if (ok && nofmt2) {
                const int rp = M <= 3 ? 2 : 4, rpb = 8 * rp;
                GvArgs a{}; int blk = 0;
                for (const GV& g : segs) {
                    if (a.nseg == GV_MAXSEG) throw std::runtime_error("gemv_v: too many segments");
                    a.s[a.nseg++] = GvSeg{g.W, g.sc, g.x, g.y, g.rows, g.cols, g.ldw, g.ldx, g.ldy, g.fmt, g.accum, g.cols, 1,
                                          (g.rows + rpb - 1) / rpb, rpb, blk, nullptr, nullptr};
                    blk += (g.rows + rpb - 1) / rpb;
                }
                a.M = M; a.softcap = softcap;
                if (M == 1) k_gemv_wr<1, 2><<<blk, 256, 0, s.st>>>(a);
                else if (M == 2) k_gemv_wr<2, 2><<<blk, 256, 0, s.st>>>(a);
                else if (M == 3) k_gemv_wr<3, 2><<<blk, 256, 0, s.st>>>(a);
                else k_gemv_wr<4, 4><<<blk, 256, 0, s.st>>>(a);
                return;
            }
            if (ok && M <= 2) {
                GvArgs a{}; int blk = 0;
                for (const GV& g : segs) {
                    if (a.nseg == GV_MAXSEG) throw std::runtime_error("gemv_v: too many segments");
                    a.s[a.nseg++] = GvSeg{g.W, g.sc, g.x, g.y, g.rows, g.cols, g.ldw, g.ldx, g.ldy, g.fmt, g.accum, g.cols, 1,
                                          (g.rows + 7) / 8, 8, blk, nullptr, nullptr};
                    blk += (g.rows + 7) / 8;
                }
                a.M = M; a.softcap = softcap;
                if (M == 1) k_gemv_w<1><<<blk, 256, 0, s.st>>>(a);
                else if (M == 2) k_gemv_w<2><<<blk, 256, 0, s.st>>>(a);
                else if (M == 3) k_gemv_w<3><<<blk, 256, 0, s.st>>>(a);
                else k_gemv_w<4><<<blk, 256, 0, s.st>>>(a);
                return;
            }
        }
        if (gv_rowlane && MT >= 8) {   // measured: wins at 16 tokens from ~1k rows, at 8 tokens only for the unembed
            int rows = 0;
            for (const GV& g : segs) rows += g.rows;
            if ((MT == 16 && rows >= 1024) || rows >= 16384) { gemv_rowlane(s, segs, M, MT, softcap); return; }
        }
        // K range per block from the staging budget; rows per block: the largest of 128/64/32 that still gives ~200 blocks
        int rpb = 128, blocks = 0;
        const int smf = MT == 2 ? 4608 : GV_SMEM_F;
        auto plan = [&](int r) {
            int n = 0;
            for (const GV& g : segs) {
                int kr = std::min(g.cols, std::max(256, (smf / MT) / 256 * 256));
                const int nks = (g.cols + kr - 1) / kr;
                n += ((g.rows + r - 1) / r) * nks;
            }
            return n;
        };
        while (rpb > 16 && (blocks = plan(rpb)) < 200) rpb /= 2;
        GvArgs a{}; int blk = 0; size_t poff = 0; int coff = 0, kmax = 0;
        for (const GV& g : segs) {
            if (a.nseg == GV_MAXSEG) throw std::runtime_error("gemv_v: too many segments");
            int kr = std::min(g.cols, std::max(256, (smf / MT) / 256 * 256));
            const int nks = (g.cols + kr - 1) / kr;
            kr = ((g.cols + nks - 1) / nks + 255) / 256 * 256;
            const int nrb = (g.rows + rpb - 1) / rpb;
            GvSeg& q = a.s[a.nseg++];
            q = GvSeg{g.W, g.sc, g.x, g.y, g.rows, g.cols, g.ldw, g.ldx, g.ldy, g.fmt, g.accum, kr, nks, nrb, rpb, blk, nullptr, nullptr};
            if (nks > 1) {
                q.part = gv_part[s.dev] + poff; q.ctr = gv_ctr[s.dev] + coff;
                poff += (size_t) nks * nrb * rpb * MT; coff += nrb;
                if (poff > GV_PART || coff > GV_CTRS) throw std::runtime_error("gemv_v: scratch too small");
            }
            blk += nrb * nks; kmax = std::max(kmax, kr);
        }
        a.M = M; a.softcap = softcap;
        const size_t sm = (size_t) MT * kmax * 4;
        if (sm > 48 * 1024) throw std::runtime_error("gemv_v: staging too large");
        if (MT == 2) k_gemv_m<2, 2><<<blk, 256, sm, s.st>>>(a);
        else if (MT == 4) k_gemv_m<4, 2><<<blk, 256, sm, s.st>>>(a);
        else if (MT == 8) k_gemv_m<8, 2><<<blk, 256, sm, s.st>>>(a);
        else k_gemv_m<16, 2><<<blk, 256, sm, s.st>>>(a);
    }
    bool exp_v2 = [] { const char* e = std::getenv("DUET_EXP2"); return !e || std::atoi(e) != 0; }();
    bool gv_rowlane = [] { const char* e = std::getenv("DUET_GVR"); return !e || std::atoi(e) != 0; }();
    // row-per-lane kernel (k_gemv_r64): 128 rows per block, light split-K (~68 blocks; one block per row group when the
    // segments have enough rows)
    void gemv_rowlane(Shard& s, const std::vector<GV>& segs, int M, int MT, float softcap) {
        int base = 0;
        for (const GV& g : segs) base += (g.rows + 127) / 128;
        GvArgs a{}; int blk = 0; size_t poff = 0; int coff = 0;
        for (const GV& g : segs) {
            if (a.nseg == GV_MAXSEG) throw std::runtime_error("gemv_v: too many segments");
            const int nch = (g.cols + 15) / 16;
            int nks = std::max(1, std::min(nch / 8, (68 + base - 1) / base));
            const int kr = (nch + nks - 1) / nks * 16;
            nks = (g.cols + kr - 1) / kr;
            const int nrb = (g.rows + 127) / 128;
            GvSeg& q = a.s[a.nseg++];
            q = GvSeg{g.W, g.sc, g.x, g.y, g.rows, g.cols, g.ldw, g.ldx, g.ldy, g.fmt, g.accum, kr, nks, nrb, 128, blk, nullptr, nullptr};
            if (nks > 1) {
                q.part = gv_part[s.dev] + poff; q.ctr = gv_ctr[s.dev] + coff;
                poff += (size_t) nks * nrb * 128 * MT; coff += nrb;
                if (poff > GV_PART || coff > GV_CTRS) throw std::runtime_error("gemv_v: scratch too small");
            }
            blk += nrb * nks;
        }
        a.M = M; a.softcap = softcap;
        if (MT == 8) k_gemv_r64<8><<<blk, 128, 0, s.st>>>(a);
        else k_gemv_r64<16><<<blk, 128, 0, s.st>>>(a);
    }
    void attn_v(Shard& s, const AttnMArgs& a, int nkv, int M) {
        if (M <= attn_small2 && attn_small) k_attn_m<2><<<dim3(nkv, a.nsplit, (M + 1) / 2), 128, 0, s.st>>>(a);
        else if (M <= attn_small4 && attn_small) k_attn_m<4><<<dim3(nkv, a.nsplit, (M + 3) / 4), 128, 0, s.st>>>(a);
        else k_attn_m<8><<<dim3(nkv, a.nsplit, (M + 7) / 8), 128, 0, s.st>>>(a);
        k_attn_merge_m<<<dim3(M, a.nqh), HD, 0, s.st>>>(a);
    }
    // depth mix of M token rows (9 blocks per token); inv[q] (optional) receives the inverse RMS of output q
    void mix_v(Shard& s, VBuf& b, const std::vector<const float*>& st, const float* q, int nq, std::vector<float*> outs,
               std::vector<const float*> nw, std::vector<float*> inv, int M) {
        MixVArgs a{};
        if ((int) st.size() > MIX_MAXS) throw std::runtime_error("mix: too many states");
        for (size_t i = 0; i < st.size(); ++i) a.s[i] = st[i];
        a.ns = (int) st.size(); a.q = q; a.nq = nq; a.eps = c.eps;
        for (int i = 0; i < nq; ++i) {
            a.out[i] = outs[i]; a.nw[i] = i < (int) nw.size() ? nw[i] : nullptr; a.inv[i] = i < (int) inv.size() ? inv[i] : nullptr;
        }
        a.part = b.mixpart; a.ctr = b.mixctr;
        const int g = (int) (&s - sh);
        if (vpend[g].on) {   // the pending all-reduce runs in the same kernel
            vpend[g].on = false;
            vpend[g].a.m = a;
            k_armix_v<<<dim3(MIX_NB, M), MIX_T, 0, s.st>>>(vpend[g].a);
            return;
        }
        k_mix_v<<<dim3(MIX_NB, M), MIX_T, 0, s.st>>>(a);
    }
    // verify all-reduces are deferred into the next depth mix (k_armix_v); anything else in between flushes them first
    struct PendArV { bool on = false; ArMixVArgs a; int M = 0; };
    PendArV vpend[NG];
    int fuse_arv = [] { const char* e = std::getenv("DUET_FUSE_ARV"); return e ? std::atoi(e) : 1; }();
    void flush_arv(int g) {
        if (!vpend[g].on) return;
        vpend[g].on = false;
        vpend[g].a.m.ns = 0;
        k_armix_v<<<dim3(MIX_NB, vpend[g].M), MIX_T, 0, sh[g].st>>>(vpend[g].a);
    }
    // controllers j in js: out_j = (1 - tanh(Wf g)) cur_j + tanh(Wg g) msg_j, g = Wd [rms(cur_j), rms(msg_j)];
    // the Wd halves run as GEMV segments on the raw rows, the inverse RMS (ic, im) comes from the mixes
    void ctrl_v(Shard& s, VBuf& b, const LayerW& W, std::initializer_list<int> js, const float* const* cur, const float* const* msg,
                const float* const* ic, const float* const* im, float* const* out, int M) {
        CtrlMArgs a{};
        std::vector<GV> segs;
        int i = 0;
        for (int j : js) {
            float* gc = b.gc + (size_t) i * VMT * 64; float* gm = b.gm + (size_t) i * VMT * 64;
            segs.push_back(GV{W.cw[j][0], nullptr, cur[i], gc, 64, D, 2 * D, D, 64, 1, 0});
            segs.push_back(GV{W.cw[j][0] + D, nullptr, msg[i], gm, 64, D, 2 * D, D, 64, 1, 0});
            a.cur[i] = cur[i]; a.msg[i] = msg[i]; a.wg[i] = W.cw[j][1]; a.wf[i] = W.cw[j][2];
            a.gc[i] = gc; a.gm[i] = gm; a.ic[i] = ic[i]; a.im[i] = im[i]; a.out[i] = out[i];
            ++i;
        }
        a.M = M;
        gemv_vec(s, segs, M);
        k_ctrl_out_mv<<<dim3(D / 8, i), 256, 0, s.st>>>(a);
    }
    void ar_v(int g, int idx, int M, float* hist, const float* cw, float* cur, float* block_dst, int boundary, float* stage, bool moe = false) {
        VBuf& b = vb[g]; VBuf& p = vb[1 - g];
        flush_arv(g);
        if (fuse_arv) {
            ArMixVArgs f{};
            f.local = b.part; f.peer_recv = p.recv; f.own_recv = b.recv; f.peer_flag = p.flag2; f.own_flag = b.flag2;
            f.base = b.base; f.idx = idx; f.hist = hist; f.cw = cw; f.cur = cur; f.block_dst = block_dst; f.boundary = boundary;
            f.stage = stage; f.tap = nullptr;
            if (moe) { f.ybuf = b.ybuf; f.posof = b.posof; f.wts = b.wts; }
            vpend[g].on = true; vpend[g].a = f; vpend[g].M = M;
            return;
        }
        ArVArgs a{b.part, p.recv, b.recv, p.flag, b.flag, b.base, idx, M, hist, cw, cur, block_dst, boundary, stage, nullptr,
                  moe ? b.ybuf : nullptr, b.posof, b.wts};
        k_ar_v<<<ARV_NB, ARV_T, 0, sh[g].st>>>(a);
    }
    int cdown_max = [] { const char* e = std::getenv("DUET_CDOWN"); return e ? std::atoi(e) : 4; }();
    int cmsg_max = [] { const char* e = std::getenv("DUET_CMSG"); return e ? std::atoi(e) : 2; }();
    int ctrlv_max = [] { const char* e = std::getenv("DUET_CTRLV"); return e ? std::atoi(e) : 16; }();
    void pass_messages_v(int g, const Plan& pl, int M) {
        Shard& s = sh[g]; VBuf& b = vb[g];
        const size_t RD = (size_t) VMT * D;
        const int ncore = c.core_end - c.core_start;
        if (ncore > 12) throw std::runtime_error("pass_messages: too many core layers");
        MixVMultiArgs mm{};
        std::vector<GV> segs;
        for (int i = 0; i < ncore; ++i) {
            MixVArgs& a = mm.m[i];
            int ns = 0;
            for (int y : pl.bank) a.s[ns++] = b.blocks + (size_t) y * RD;
            a.s[ns++] = b.bank_out;
            if (ns > MIX_MAXS) throw std::runtime_error("mix: too many states");
            a.ns = ns; a.q = s.msg_q[c.core_start + i]; a.nq = 4; a.eps = c.eps;
            for (int j = 0; j < 4; ++j) {
                const int ci = i * 4 + j;
                a.out[j] = b.msgs_all + (size_t) ci * RD; a.inv[j] = b.minv + ci * VMT;
                segs.push_back(GV{s.L[c.core_start + i].cw[j][0] + D, nullptr, a.out[j], b.mt + (size_t) ci * CMT, 64, D, 2 * D, D, 65, 1, 0});
            }
            a.part = b.mmpart + (size_t) i * VMT * MIX_PART; a.ctr = b.mmctr + i * VMT;
        }
        k_mix_multi_v<<<dim3(MIX_NB, M, ncore), MIX_T, 0, s.st>>>(mm);
        if (M <= cmsg_max) {
            CtrlMsgVArgs cm{};
            for (int i = 0; i < ncore * 4; ++i) { cm.msg[i] = segs[i].x; cm.wd[i] = (const float*) segs[i].W - D; }
            cm.mt = b.mt; cm.M = M;
            k_ctrl_msg_v<<<dim3(64, ncore * 4), 256, 0, s.st>>>(cm);
            return;
        }
        for (size_t i0 = 0; i0 < segs.size(); i0 += GV_MAXSEG)
            gemv_vec(s, std::vector<GV>(segs.begin() + i0, segs.begin() + std::min(segs.size(), i0 + GV_MAXSEG)), M);
    }
    void vvisit(int g, int v, Plan& pl, int M, int ar0) {
        Shard& s = sh[g]; VBuf& b = vb[g];
        const PV x = pv_info(v, pl);
        const LayerW& W = s.L[x.ip];
        const bool swa = x.swa, ctrl = x.ctrl;
        const size_t RD = (size_t) VMT * D;
        auto blk = [&](int i) -> float* { return b.blocks + (size_t) i * RD; };
        std::vector<const float*> st;
        for (int y : pl.blocks) st.push_back(blk(y));
        st.push_back(b.cur);
        const int nin = swa ? 1 : 3;
        std::vector<const float*> nws;
        if (swa) nws = {W.attn_norm}; else nws = {W.qn, W.kn, W.vn};
        float* inv_in = b.inv;                 // [3][VMT]
        float* inv_msg = b.inv + 3 * VMT;      // [4][VMT]
        float* inv_mlp = b.inv + 7 * VMT;
        const bool cf = ctrl && fuse_ctrl && M <= ctrlv_max;
        if (x.ip > 0) mix_v(s, b, st, s.attn_q[x.ip], nin, {b.in[0], b.in[1], b.in[2]}, ctrl ? std::vector<const float*>{} : nws,
                            ctrl && !(cf && M <= cdown_max) ? std::vector<float*>{inv_in, inv_in + VMT, inv_in + 2 * VMT} : std::vector<float*>{}, M);
        else {
            flush_arv(g);
            NormArgs n{}; n.eps = c.eps; n.n = nin;
            for (int j = 0; j < nin; ++j) { n.x[j] = b.cur; n.w[j] = nws[j]; n.y[j] = b.in[j]; }
            k_rmsnorm_mv<<<dim3(M, nin), 256, 0, s.st>>>(n);
        }
        auto ctrlx = [&](std::initializer_list<int> js, const float* const* cu, const float* const* ic, float* const* y, int ci0) {
            const int li = x.ip - c.core_start;
            CtrlM3Args a{};
            std::vector<GV> segs;
            int i = 0;
            for (int j : js) {
                const int ci = li * 4 + j;
                float* gc = b.gc + (size_t) i * VMT * 64;
                segs.push_back(GV{W.cw[j][0], nullptr, cu[i], gc, 64, D, 2 * D, D, 64, 1, 0});
                a.cur[i] = cu[i]; a.msg[i] = b.msgs_all + (size_t) ci * RD; a.wg[i] = W.cw[j][1]; a.wf[i] = W.cw[j][2];
                a.gc[i] = gc; a.mt[i] = b.mt + (size_t) ci * CMT; a.ic[i] = ic[i]; a.im[i] = b.minv + ci * VMT;
                a.out[i] = b.ctrl_out[i]; a.y[i] = y[i]; a.nw[i] = j == 3 ? W.mlp_norm : swa ? W.attn_norm : nws[j];
                ++i;
            }
            a.eps = c.eps; a.ctr = b.ctrctr + ci0; a.M = M;
            if (M <= cdown_max) {   // decode-style: block per gate row (split K), all tokens
                CtrlXVArgs d{};
                for (int k = 0; k < i; ++k) { d.cur[k] = a.cur[k]; d.wd[k] = (const float*) segs[k].W; d.mt[k] = a.mt[k]; d.im[k] = a.im[k]; }
                d.gate = b.cgate; d.eps = c.eps; d.M = M;
                k_ctrl_down2_v<<<dim3(64, i), 256, 0, s.st>>>(d);
                a.gate = b.cgate;
            } else gemv_vec(s, segs, M);
            const dim3 gr(D / 8, i);
            if (M == 1) k_ctrl_out3_v<1><<<gr, 256, 0, s.st>>>(a);
            else if (M == 2) k_ctrl_out3_v<2><<<gr, 256, 0, s.st>>>(a);
            else if (M <= 4) k_ctrl_out3_v<4><<<gr, 256, 0, s.st>>>(a);
            else if (M <= 8) k_ctrl_out3_v<8><<<gr, 256, 0, s.st>>>(a);
            else k_ctrl_out3_v<16><<<gr, 256, 0, s.st>>>(a);
        };
        if (cf) {
            const float* cu[3] = {b.in[0], b.in[swa ? 0 : 1], b.in[swa ? 0 : 2]};
            const float* ic[3] = {inv_in, inv_in + (swa ? 0 : 1) * VMT, inv_in + (swa ? 0 : 2) * VMT};
            ctrlx({0, 1, 2}, cu, ic, b.cin, 0);
        } else if (ctrl) {
            std::vector<const float*> bs;
            for (int y : pl.bank) bs.push_back(blk(y));
            bs.push_back(b.bank_out);
            mix_v(s, b, bs, s.msg_q[x.ip], 4, {b.msgs, b.msgs + RD, b.msgs + 2 * RD, b.msgs + 3 * RD}, {},
                  {inv_msg, inv_msg + VMT, inv_msg + 2 * VMT, inv_msg + 3 * VMT}, M);
            const int k1 = swa ? 0 : 1, k2 = swa ? 0 : 2;
            const float* cu[3] = {b.in[0], b.in[k1], b.in[k2]};
            const float* ms[3] = {b.msgs, b.msgs + RD, b.msgs + 2 * RD};
            const float* ic[3] = {inv_in, inv_in + k1 * VMT, inv_in + k2 * VMT};
            const float* im[3] = {inv_msg, inv_msg + VMT, inv_msg + 2 * VMT};
            ctrl_v(s, b, W, {0, 1, 2}, cu, ms, ic, im, b.ctrl_out, M);
            NormArgs n{}; n.eps = c.eps; n.n = 3;
            for (int j = 0; j < 3; ++j) { n.x[j] = b.ctrl_out[j]; n.w[j] = swa ? W.attn_norm : nws[j]; n.y[j] = b.in[j]; }
            k_rmsnorm_mv<<<dim3(M, 3), 256, 0, s.st>>>(n);
        }
        const float* x0 = cf ? b.cin[0] : b.in[0];
        const float* x1 = cf ? b.cin[1] : (swa && !ctrl) ? b.in[0] : b.in[1];
        const float* x2 = cf ? b.cin[2] : (swa && !ctrl) ? b.in[0] : b.in[2];
        float* skv = b.sk + (size_t) v * VMT * LKD;
        float* svv = b.sv + (size_t) v * VMT * LKD;
        if (swa) gemv_v(s, {{W.wq, nullptr, x0, b.q, LQD, D, D, D, LQD, 0, 0}, {W.wg, nullptr, x0, b.gate, LQD, D, D, D, LQD, 0, 0},
                            {W.wr, nullptr, x0, b.r, LQH * DREL, D, D, D, LQH * DREL, 0, 0}, {W.sink, nullptr, x0, b.sink, LQH, D, D, D, LQH, 1, 0},
                            {W.wk, nullptr, x1, skv, LKD, D, D, D, LKD, 0, 0}, {W.wv, nullptr, x2, svv, LKD, D, D, D, LKD, 0, 0}}, M);
        else gemv_v(s, {{W.wq, nullptr, x0, b.q, LQD, D, D, D, LQD, 0, 0}, {W.wg, nullptr, x0, b.gate, LQD, D, D, D, LQD, 0, 0},
                        {W.wr, nullptr, x0, b.r, LQH * DREL, D, D, D, LQH * DREL, 0, 0}, {W.sink, nullptr, x0, b.sink, LQH, D, D, D, LQH, 1, 0},
                        {W.wk, nullptr, x1, skv, LKD, D, D, D, LKD, 0, 0}, {W.wv, nullptr, x2, svv, LKD, D, D, D, LKD, 0, 0},
                        {W.kdyn, nullptr, x1, b.kdyn, 16, D, D, D, 16, 1, 0}, {W.vdyn, nullptr, x2, b.vdyn, 16, D, D, D, 16, 1, 0}}, M);
        __half* kc = kcache(s, swa, x.kvslot);
        __half* vc = vcache(s, swa, x.kvslot);
        const int ring = swa ? swa_ring() : o.max_ctx;
        k_qrkv_m<<<dim3(M, LQH + LKV), HD, 0, s.st>>>(b.q, b.r, W.qclip, W.rclip, skv, svv, b.kdyn, b.vdyn, W.kconv, W.vconv,
                                                      s.khist + (size_t) v * 3 * LKD, s.vhist + (size_t) v * 3 * LKD, kc, vc, ring,
                                                      swa ? 0 : 1, c.qk_clip, c.rel_clip, c.log_alpha, c.log_floor, c.eps, b.pos);
        AttnMArgs aa{b.q, LQD, b.r, LQH * DREL, W.relp, kc, vc, LKD, ring, b.pos, M, swa ? c.swa : 0, -1,
                     swa ? 32 : s.nsplit_glb, LQH, b.pm, b.pl, b.po, b.sink, LQH, b.gate, LQD, b.attn, LQD};
        attn_v(s, aa, LKV, M);
        gemv_v(s, {{W.wo, nullptr, b.attn, b.part, D, LQD, LQD, LQD, D, 0, 0}}, M);
        ar_v(g, ar0, M, s.ahist + (size_t) v * 3 * D, W.aconv, b.cur, x.boundary ? blk(x.slot) : nullptr, x.boundary ? 1 : 0,
             b.sa + (size_t) v * RD);
        std::vector<const float*> st2;
        for (int y : pl.blocks) st2.push_back(blk(y));
        if (x.boundary) st2.push_back(blk(x.slot));
        st2.push_back(b.cur);
        mix_v(s, b, st2, s.mlp_q[x.ip], 1, {b.mlp_in}, ctrl ? std::vector<const float*>{} : std::vector<const float*>{W.mlp_norm},
              ctrl && !(cf && M <= cdown_max) ? std::vector<float*>{inv_mlp} : std::vector<float*>{}, M);
        if (cf) {
            const float* cu[1] = {b.mlp_in};
            float* y[1] = {b.cmlp};
            const float* ic[1] = {inv_mlp};
            ctrlx({3}, cu, ic, y, 16);
        } else if (ctrl) {
            const float* cu[1] = {b.mlp_in};
            const float* ms[1] = {b.msgs + 3 * RD};
            const float* ic[1] = {inv_mlp};
            const float* im[1] = {inv_msg + 3 * VMT};
            ctrl_v(s, b, W, {3}, cu, ms, ic, im, b.ctrl_out, M);
            NormArgs n{}; n.eps = c.eps; n.n = 1; n.x[0] = b.ctrl_out[0]; n.w[0] = W.mlp_norm; n.y[0] = b.mlp_in;
            k_rmsnorm_mv<<<dim3(M, 1), 256, 0, s.st>>>(n);
        }
        const float* mlp_x = cf ? b.cmlp : b.mlp_in;
        if (route_v && M <= 4) {   // one kernel; its per-token loop loses to the batched GEMV beyond 4 tokens
            RouteVArgs ra{W.router, mlp_x, b.rlog, W.rbias, b.ids, b.wts, b.routectr, c.route_scale, M, b.cnt, b.off, b.list, b.posof, b.tiles};
            if (route_v4) k_route_v4<<<8, 512, 0, s.st>>>(ra);
            else k_route_v<<<32, 128, 0, s.st>>>(ra);
        } else {
            gemv_v(s, {{W.router, nullptr, mlp_x, b.rlog, 128, D, D, D, 128, 1, 0}}, M);
            k_topk_m<<<(M + 7) / 8, 256, 0, s.st>>>(b.rlog, W.rbias, b.ids, b.wts, M, c.route_scale);
            k_moe_group<<<1, 1024, 0, s.st>>>(b.ids, M, b.cnt, b.off, b.list, b.posof, b.tiles, VMT, M * TOPK);
        }
        ExpMArgs ea{W.experts, W.estride, W.efmt, W.eouter, b.cnt, b.off, b.list, b.tiles, M * TOPK, mlp_x, b.act, b.ybuf,
                    c.situ_beta, c.situ_lb};
        if (W.efmt == 0) {
            if (exp_v2) {   // single-token tiles exactly as decode, the rest with the weights decoded once per token pair
                k_exp_gu_m1<<<dim3(LINTER / 16, M * TOPK), 256, 0, s.st>>>(ea);
                ExpMArgs eb = ea; eb.skip1 = 1;
                if (M > 1) {
                    if (M >= gu_tg4) k_exp_gu_m<0, 4><<<dim3(LINTER / (8 * GU_PW), M * TOPK), 256, 0, s.st>>>(eb);
                    else k_exp_gu_m<0><<<dim3(LINTER / (8 * GU_PW), M * TOPK), 256, 0, s.st>>>(eb);
                }
            } else k_exp_gu_m<0><<<dim3(LINTER / (8 * GU_PW), M * TOPK), 256, 0, s.st>>>(ea);
            if (exp_v2) k_exp_dn_m2<<<dim3(D / 256, M * TOPK), 256, 0, s.st>>>(ea);
            else k_exp_dn_m<0><<<dim3(D / DN_RB, M * TOPK), 256, 0, s.st>>>(ea);
        } else {
            k_exp_gu_m<1><<<dim3(LINTER / (8 * GU_PW), M * TOPK), 256, 0, s.st>>>(ea);
            k_exp_dn_m<1><<<dim3(D / DN_RB, M * TOPK), 256, 0, s.st>>>(ea);
        }
        ar_v(g, ar0 + 1, M, s.mhist + (size_t) v * 3 * D, W.mconv, b.cur, nullptr, 0, b.sm + (size_t) v * RD, true);
    }
    // graph body: forward of M tokens vb.tok at positions *vb.pos.. on both GPUs; per-row logits + argmax
    bool venqueue(int M, std::string& err) {
        const size_t RD = (size_t) VMT * D, nb = (size_t) M * D * 4;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; VBuf& b = vb[g];
            CK(cudaSetDevice(s.dev));
            k_step_begin<<<1, 32, 0, s.st>>>(b.base);
            k_embed_norm_m<<<M, 256, 0, s.st>>>(s.embed, b.tok, s.embed_norm, b.cur, c.eps);
        }
        Plan pl;
        int ar = 0;
        for (int v = 0; v < c.n_visits; ++v) {
            const int ip = c.visit_phys[v], pass = c.visit_pass[v];
            if (v == c.core_start) {
                for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); flush_arv(g); CK(cudaMemcpyAsync(vb[g].prelude, vb[g].cur, nb, cudaMemcpyDeviceToDevice, sh[g].st)); }
                pl.prelude_blocks = pl.blocks;
            }
            if (ip == c.core_start && pass > 0) {
                pl.bank.assign(pl.blocks.begin() + pl.prelude_blocks.size() + 1, pl.blocks.end());
                for (int g = 0; g < NG; ++g) {
                    CK(cudaSetDevice(sh[g].dev));
                    flush_arv(g);
                    CK(cudaMemcpyAsync(vb[g].bank_out, vb[g].cur, nb, cudaMemcpyDeviceToDevice, sh[g].st));
                    CK(cudaMemcpyAsync(vb[g].cur, vb[g].prelude, nb, cudaMemcpyDeviceToDevice, sh[g].st));
                    if (fuse_ctrl && M <= ctrlv_max) pass_messages_v(g, pl, M);
                }
                pl.blocks = pl.prelude_blocks;
            }
            const int tap = tap_index(v);
            if (tap >= 0 && ds_on)
                for (int g = 0; g < NG; ++g) {
                    CK(cudaSetDevice(sh[g].dev));
                    if (vpend[g].on && !vpend[g].a.tap) vpend[g].a.tap = vb[g].taps[tap];
                    else { flush_arv(g); CK(cudaMemcpyAsync(vb[g].taps[tap], vb[g].cur, nb, cudaMemcpyDeviceToDevice, sh[g].st)); }
                }
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); vvisit(g, v, pl, M, ar); }
            ar += 2;
            if (ip % c.block == 0) { pl.blocks.push_back(pl.next_slot++); if (pl.next_slot > 16) { err = "block slots"; return false; } }
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; VBuf& b = vb[g];
            CK(cudaSetDevice(s.dev));
            std::vector<const float*> st;
            for (int x : pl.blocks) st.push_back(b.blocks + (size_t) x * RD);
            st.push_back(b.cur);
            mix_v(s, b, st, s.out_query, 1, {b.hn}, {s.out_norm}, {}, M);
            gemv_v(s, {{s.unembed, nullptr, b.hn, b.logits, VLOC, D, D, D, VLOC, 0, 0}}, M, c.softcap);
            const int nvalid = std::min(VLOC, c.vocab - VLOC * g);
            k_argmax_m<<<M, 1024, 0, s.st>>>(b.logits, VLOC, nvalid, VLOC * g, b.bestv, b.besti);
            if (ds_on) ds_ingest(g, (const float* const*) b.taps, b.hn, M, b.pos, 0);
        }
        for (int g = 0; g < NG; ++g) if (vpend[g].on) { err = "unconsumed verify all-reduce"; return false; }
        return true;
    }
    // record (without running) the verify graphs for M = 2..8 and the draft graph
    bool prepare_spec(std::string& err) {
        if (!use_graphs) return true;
        for (int M = 2; M <= VMT; ++M) if (!vgexec[M][0] && !vcapture(M, err)) return false;   // lookup rounds use up to 16
        if (ds_on && !dgexec[0]) dcapture();
        return true;
    }
    bool vcapture(int M, std::string& err) {
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamBeginCapture(sh[g].st, cudaStreamCaptureModeRelaxed)); }
        if (!venqueue(M, err)) return false;
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            cudaGraph_t gr;
            CK(cudaStreamEndCapture(sh[g].st, &gr));
            CK(cudaGraphInstantiate(&vgexec[M][g], gr, 0));
            CK(cudaGraphDestroy(gr));
        }
        return true;
    }
    void dcapture() {
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamBeginCapture(sh[g].st, cudaStreamCaptureModeRelaxed)); }
        ds_enqueue();
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            cudaGraph_t gr;
            CK(cudaStreamEndCapture(sh[g].st, &gr));
            CK(cudaGraphInstantiate(&dgexec[g], gr, 0));
            CK(cudaGraphDestroy(gr));
        }
    }
    bool vlaunch(int M, std::string& err) {
        if (!use_graphs) return venqueue(M, err);
        if (!vgexec[M][0]) {
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamBeginCapture(sh[g].st, cudaStreamCaptureModeRelaxed)); }
            if (!venqueue(M, err)) return false;
            for (int g = 0; g < NG; ++g) {
                CK(cudaSetDevice(sh[g].dev));
                cudaGraph_t gr;
                CK(cudaStreamEndCapture(sh[g].st, &gr));
                CK(cudaGraphInstantiate(&vgexec[M][g], gr, 0));
                CK(cudaGraphDestroy(gr));
            }
        }
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaGraphLaunch(vgexec[M][g], sh[g].st)); }
        return true;
    }
    // per-row argmax (+ optional logits rows) after a verify forward
    void vfinish(int M, int32_t* argmax, float* logits) {
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            VBuf& b = vb[g];
            if (logits) {
                const int nvalid = std::min(VLOC, c.vocab - VLOC * g);
                CK(cudaMemcpy2DAsync(logits + (size_t) VLOC * g, (size_t) c.vocab * 4, b.logits, (size_t) VLOC * 4, (size_t) nvalid * 4, M,
                                     cudaMemcpyDeviceToHost, sh[g].st));
            }
            CK(cudaMemcpyAsync(h_vbest + g * VMT, b.bestv, M * 4, cudaMemcpyDeviceToHost, sh[g].st));
            CK(cudaMemcpyAsync(h_vbest + (NG + g) * VMT, b.besti, M * 4, cudaMemcpyDeviceToHost, sh[g].st));
        }
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamSynchronize(sh[g].st)); }
        if (std::getenv("DUET_DBG_EXPERTS")) {
            int cnt[128]; CK(cudaMemcpy(cnt, vb[0].cnt, sizeof cnt, cudaMemcpyDeviceToHost));
            int nd = 0, mx = 0; for (int e = 0; e < 128; ++e) { nd += cnt[e] > 0; mx = std::max(mx, cnt[e]); }
            std::fprintf(stderr, "[dbg] M=%d last visit: %d distinct experts, max %d tokens/expert\n", M, nd, mx);
        }
        for (int m = 0; m < M; ++m) {
            int i0, i1; std::memcpy(&i0, &h_vbest[NG * VMT + m], 4); std::memcpy(&i1, &h_vbest[(NG + 1) * VMT + m], 4);
            argmax[m] = h_vbest[VMT + m] > h_vbest[m] ? i1 : i0;
        }
    }
    bool verify(const int32_t* toks, int M, int pos, float* logits, int32_t* argmax, std::string& err) {
        if (M < 1 || M > VMT) { err = "verify: 1..16 tokens"; return false; }
        if (pos + M > o.max_ctx) { err = "verify beyond max_ctx"; return false; }
        if (toks) std::memcpy(h_vio, toks, M * 4);
        h_vio[VMT] = pos;
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            if (toks) CK(cudaMemcpyAsync(vb[g].tok, h_vio, M * 4, cudaMemcpyHostToDevice, sh[g].st));
            CK(cudaMemcpyAsync(vb[g].pos, &h_vio[VMT], 4, cudaMemcpyHostToDevice, sh[g].st));
        }
        if (!vlaunch(M, err)) return false;
        vfinish(M, argmax, logits);
        return true;
    }
    // accept the first n verified tokens: advance every conv history by those rows (KV beyond them is overwritten later)
    bool commit(int n, std::string& err) {
        if (n < 1 || n > VMT) { err = "commit: 1..16"; return false; }
        h_vio[VMT + 1] = n;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; VBuf& b = vb[g];
            CK(cudaSetDevice(s.dev));
            CK(cudaMemcpyAsync(b.nacc, &h_vio[VMT + 1], 4, cudaMemcpyHostToDevice, s.st));
            CommitArgs a{{s.khist, s.vhist, s.ahist, s.mhist}, {b.sk, b.sv, b.sa, b.sm}, {LKD, LKD, D, D}, b.nacc};
            k_commit_hist<<<dim3(c.n_visits, 4), 256, 0, s.st>>>(a);
        }
        if (ds_on) ds_frow = n - 1;
        return true;
    }

    // ================================================================ DSpark drafter (replicated on both GPUs)
    static int tap_index(int v) { return v == 5 ? 0 : v == 23 ? 1 : v == 41 ? 2 : -1; }
    // Q8ROW tensors concatenated by rows -> (int8 [rows][cols], f32 scale [rows]) on device
    void q8rows(std::initializer_list<const char*> names, int8_t*& w, float*& sc, int cols) {
        std::vector<int8_t> W; std::vector<float> S;
        for (const char* nm : names) {
            const TensorInfo& t = pack.get(nm);
            if (t.fmt != WFmt::Q8ROW || t.shape.size() != 2 || t.shape[1] != cols) throw std::runtime_error(std::string("drafter tensor ") + nm);
            const std::vector<uint8_t> raw = this->raw(nm);
            const size_t rows = (size_t) t.shape[0];
            const size_t s0 = S.size(), w0 = W.size();
            S.resize(s0 + rows); W.resize(w0 + rows * cols);
            std::memcpy(S.data() + s0, raw.data(), rows * 4);
            std::memcpy(W.data() + w0, raw.data() + rows * 4, rows * cols);
        }
        w = upload(W.data(), W.size()); sc = upload(S.data(), S.size());
    }
    void load_drafter() {
        if (!pack.find("dspark.fuse_weight")) throw std::runtime_error("pack has no DSpark drafter");
        const Json& mc = pack.manifest()["config"]["mtp_config"];
        if (mc["num_hidden_layers"].i64() != 3 || mc["hidden_size"].i64() != D || mc["num_attention_heads"].i64() != DS_H ||
            mc["num_key_value_heads"].i64() != DS_KV || mc["head_dim"].i64() != HD || mc["intermediate_size"].i64() != DS_INTER ||
            mc["block_size"].i64() != DS_B || mc["markov_rank"].i64() != DS_RANK)
            throw std::runtime_error("drafter shape differs from the compiled kernels");
        ds_win = (int) mc["sliding_window_size"].i64() + 1;
        ds_theta = (float) mc["rope_theta"].num();
        ds_eps = (float) mc["rms_norm_eps"].num();
        bool swa[3] = {false, false, false};
        for (const Json& j : mc["local_layer_ids"].a) swa[(size_t) j.i64()] = true;
        std::vector<uint16_t> une;
        const std::vector<int> tv = {5, 23, 41, 48};
        for (size_t i = 0; i < 4; ++i) if (mc["target_layer_ids"][i].i64() != tv[i]) throw std::runtime_error("drafter taps differ");
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            DsW& W = dw[g];
            for (int il = 0; il < 3; ++il) {
                const std::string p = "dspark.layers." + std::to_string(il) + ".";
                DsLayer& L = W.L[il];
                const std::string q = p + "self_attn.q_proj.weight", k = p + "self_attn.k_proj.weight", v = p + "self_attn.v_proj.weight";
                q8rows({q.c_str(), k.c_str(), v.c_str()}, L.qkv, L.qkv_s, D);
                const std::string on = p + "self_attn.o_proj.weight";
                q8rows({on.c_str()}, L.o, L.o_s, DS_Q);
                const std::string ga = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight", dn = p + "mlp.down_proj.weight";
                q8rows({ga.c_str(), up.c_str()}, L.gu, L.gu_s, D);
                q8rows({dn.c_str()}, L.dn, L.dn_s, DS_INTER);
                const std::string kc = p + "self_attn.k_proj_ctx.weight", vc = p + "self_attn.v_proj_ctx.weight";
                q8rows({kc.c_str(), vc.c_str()}, L.kvc, L.kvc_s, D);
                auto up32 = [&](const std::string& n) { const auto x = f32(n); return upload(x.data(), x.size()); };
                L.in_ln = up32(p + "input_layernorm.weight"); L.post_ln = up32(p + "post_attention_layernorm.weight");
                L.fl_norm = up32(p + "dflare_norm.weight"); L.qn = up32(p + "self_attn.q_norm.weight");
                L.kn = up32(p + "self_attn.k_norm.weight"); L.kn_ctx = up32(p + "self_attn.k_norm_ctx.weight");
                L.swa = swa[il];
                L.ring = swa[il] ? ds_win + 32 : o.max_ctx + 16;
                L.kc = dalloc<__half>((size_t) L.ring * DS_KVD); L.vc = dalloc<__half>((size_t) L.ring * DS_KVD);
            }
            auto up32 = [&](const std::string& n) { const auto x = f32(n); return upload(x.data(), x.size()); };
            auto up16 = [&](const std::string& n) { const auto x = bf16v(n); return upload(x.data(), x.size()); };
            W.fw = up32("dspark.fuse_weight"); W.mk_norm = up32("dspark.markov_head.dflare_norm.weight");
            W.mask = up32("dspark.mask_embed"); W.norm = up32("dspark.norm.weight");
            W.who = up16("dspark.markov_head.hidden_out.weight"); W.bho = up32("dspark.markov_head.hidden_out.bias");
            W.mw1 = up16("dspark.markov_head.markov_w1.weight");
            W.wr = up16("dspark.markov_head.rnn_proj.weight"); W.wr_b = up32("dspark.markov_head.rnn_proj.bias");
            if (pack.get("dspark.markov_head.rnn_proj.weight").shape[1] != DS_JOINT) throw std::runtime_error("rnn_proj shape");
            {   // int8 copy of the local unembedding rows for the candidate screen (per-row absmax scale)
                if (une.empty()) une = bf16v("model.llm.unembed.weight");
                std::vector<int8_t> q((size_t) VLOC * D);
                std::vector<float> sc(VLOC);
                for (int r = 0; r < VLOC; ++r) {
                    const uint16_t* src = une.data() + ((size_t) VLOC * g + r) * D;
                    float mx = 0.f;
                    for (int d = 0; d < D; ++d) mx = std::max(mx, std::fabs(bf16_to_f(src[d])));
                    const float s1 = mx > 0 ? mx / 127.f : 1.f;
                    sc[r] = s1;
                    for (int d = 0; d < D; ++d) q[(size_t) r * D + d] = (int8_t) std::lrintf(bf16_to_f(src[d]) / s1);
                }
                W.une_q = upload(q.data(), q.size()); W.une_s = upload(sc.data(), sc.size());
            }
            DsBuf& B = db[g];
            B.cur = dalloc<float>(DS_B * D); B.h = dalloc<float>(DS_B * D); B.qkv = dalloc<float>(DS_B * (DS_Q + 2 * DS_KVD));
            B.attn = dalloc<float>(DS_B * DS_Q); B.gu = dalloc<float>((size_t) DS_B * 2 * DS_INTER); B.act = dalloc<float>((size_t) DS_B * DS_INTER);
            B.xf = dalloc<float>(DS_B * 2 * D); B.pf = dalloc<float>(DS_B * 3 * DS_RANK);
            for (auto& p : B.ctx) p = dalloc<float>((size_t) VMT * D);
            for (auto& p : B.kvbuf) p = dalloc<float>((size_t) VMT * 2 * DS_KVD);
            B.frnn = dalloc<float>((size_t) VMT * D);
            B.anchor = dalloc<int>(1); B.apos = dalloc<int>(1); B.frow = dalloc<int>(1);
            B.nch = (VLOC + TK_CH - 1) / TK_CH;
            B.cand = dalloc<int>(DS_B * TK_KC); B.cv = dalloc<float>((size_t) DS_B * B.nch * TK_S1); B.ci = dalloc<int>((size_t) DS_B * B.nch * TK_S1);
            B.proj = dalloc<float>(3 * DS_RANK); B.comb = dalloc<float>(D); B.cs = dalloc<float>(TK_KC); B.prev = dalloc<int>(1);
            B.mctr = dalloc<unsigned>(1); B.mdone = dalloc<unsigned>(1); B.mbase = dalloc<unsigned>(1);
            B.xrecv = dalloc<float>(2 * 16); B.xflag = dalloc<unsigned>(1);
        }
        if (o.max_batch > 0) for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            for (auto& p : db[g].ptap) p = dalloc<float>((size_t) o.max_batch * D);
        }
        CK(cudaMallocHost(&h_ds, 8 * sizeof(int32_t)));
        ds_on = true;
    }
    // drafter context for M target rows at positions *ppos + pos_add + m: per-layer K/V (ctx projections) + Markov context
    void ds_ingest(int g, const float* const* taps, const float* hn, int M, const int* ppos, int pos_add) {
        Shard& s = sh[g]; DsW& W = dw[g]; DsBuf& B = db[g];
        DsFuseArgs fa{{taps[0], taps[1], taps[2], hn}, W.fw, {W.L[0].fl_norm, W.L[1].fl_norm, W.L[2].fl_norm, W.mk_norm},
                      {B.ctx[0], B.ctx[1], B.ctx[2], B.frnn}, {D, D, D, D}, ds_eps};
        k_ds_fuse<<<dim3(M, 4), 256, 0, s.st>>>(fa);
        gemv_v(s, {{W.L[0].kvc, W.L[0].kvc_s, B.ctx[0], B.kvbuf[0], 2 * DS_KVD, D, D, D, 2 * DS_KVD, 2, 0},
                   {W.L[1].kvc, W.L[1].kvc_s, B.ctx[1], B.kvbuf[1], 2 * DS_KVD, D, D, D, 2 * DS_KVD, 2, 0},
                   {W.L[2].kvc, W.L[2].kvc_s, B.ctx[2], B.kvbuf[2], 2 * DS_KVD, D, D, D, 2 * DS_KVD, 2, 0}}, M);
        for (int il = 0; il < 3; ++il) {
            const DsLayer& L = W.L[il];
            DsPrepArgs pa{B.kvbuf[il], 2 * DS_KVD, 0, 0, DS_KVD, 0, nullptr, L.kn_ctx, L.kc, L.vc, L.ring, ppos, pos_add, ds_theta, ds_eps};
            k_ds_prep<<<dim3(M, 2 * DS_KV), HD, 0, s.st>>>(pa);
        }
    }
    // graph body: 8-slot block forward from (anchor, apos) + 7 Markov steps -> vb.tok[0..7] on both GPUs
    void ds_enqueue() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; DsW& W = dw[g]; DsBuf& B = db[g]; VBuf& V = vb[g];
            CK(cudaSetDevice(s.dev));
            k_step_begin<<<1, 32, 0, s.st>>>(B.mbase);
            k_ds_init<<<DS_B, 256, 0, s.st>>>(s.embed, B.anchor, s.embed_norm, W.mask, B.cur, c.eps);
            constexpr int QKVD = DS_Q + 2 * DS_KVD;
            for (int il = 0; il < 3; ++il) {
                const DsLayer& L = W.L[il];
                k_rmsnorm_m<<<DS_B, 256, 0, s.st>>>(B.cur, L.in_ln, B.h, D, ds_eps);
                gemv_v(s, {{L.qkv, L.qkv_s, B.h, B.qkv, QKVD, D, D, D, QKVD, 2, 0}}, DS_B);
                DsPrepArgs pa{B.qkv, QKVD, 0, DS_Q, DS_Q + DS_KVD, DS_H, L.qn, L.kn, L.kc, L.vc, L.ring, B.apos, 0, ds_theta, ds_eps};
                k_ds_prep<<<dim3(DS_B, DS_H + 2 * DS_KV), HD, 0, s.st>>>(pa);
                AttnMArgs aa{B.qkv, QKVD, nullptr, 0, nullptr, L.kc, L.vc, DS_KVD, L.ring, B.apos, DS_B, L.swa ? ds_win : 0, DS_B - 1,
                             L.swa ? 16 : 64, DS_H, V.pm, V.pl, V.po, nullptr, 0, nullptr, 0, B.attn, DS_Q};
                attn_v(s, aa, DS_KV, DS_B);
                gemv_v(s, {{L.o, L.o_s, B.attn, B.cur, D, DS_Q, DS_Q, DS_Q, D, 2, 1}}, DS_B);
                k_rmsnorm_m<<<DS_B, 256, 0, s.st>>>(B.cur, L.post_ln, B.h, D, ds_eps);
                gemv_v(s, {{L.gu, L.gu_s, B.h, B.gu, 2 * DS_INTER, D, D, D, 2 * DS_INTER, 2, 0}}, DS_B);
                k_ds_swiglu<<<(DS_B * DS_INTER + 255) / 256, 256, 0, s.st>>>(B.gu, B.act, DS_B);
                gemv_v(s, {{L.dn, L.dn_s, B.act, B.cur, D, DS_INTER, DS_INTER, DS_INTER, D, 2, 1}}, DS_B);
            }
            k_rmsnorm_m<<<DS_B, 256, 0, s.st>>>(B.cur, W.norm, B.xf, 2 * D, ds_eps);
            k_ds_ctx_bcast<<<DS_B, 256, 0, s.st>>>(B.frnn, B.frow, B.xf);
            gemv_v(s, {{W.une_q, W.une_s, B.xf, V.logits, VLOC, D, D, 2 * D, VLOC, 2, 0}}, DS_B);   // int8 screen
            const int nvalid = std::min(VLOC, c.vocab - VLOC * g);
            const int nch = (nvalid + TK_CH - 1) / TK_CH;
            k_topk_s1<<<dim3(nch, DS_B - 1), 256, 0, s.st>>>(V.logits, VLOC, nvalid, B.cv, B.ci);
            k_topk_s2<<<DS_B - 1, 512, 0, s.st>>>(B.cv, B.ci, nch, VLOC * g, B.cand);
            gemv_v(s, {{W.wr + 2 * DS_RANK, nullptr, B.xf, B.pf, 3 * DS_RANK, 2 * D, DS_JOINT, 2 * D, 3 * DS_RANK, 0, 0}}, DS_B);
            DsBuf& P = db[1 - g];
            MarkovArgs ma{B.pf, W.wr_b, W.wr, W.mw1, W.who, W.bho, B.xf, B.cand, s.unembed, VLOC * g, B.proj, B.comb, B.cs, B.prev,
                          B.mctr, B.mdone, B.anchor, V.tok, DS_B - 1, P.xrecv, B.xrecv, P.xflag, B.xflag, B.mbase};
            k_markov<<<MK_NB, 256, 0, s.st>>>(ma);
        }
    }
    bool ds_launch(std::string& err) {
        if (!use_graphs) { ds_enqueue(); return true; }
        if (!dgexec[0]) dcapture();
        for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaGraphLaunch(dgexec[g], sh[g].st)); }
        (void) err;
        return true;
    }
    // draft nd <= 7 tokens after `anchor` (at `pos`, not yet processed), verify [anchor, drafts] in one forward.
    // Fills drafts[0..nd), argmax[0..nd] (target prediction after each verified token) and optionally logits rows.
    bool spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err) {
        if (!ds_on) { err = "drafter not loaded"; return false; }
        if (nd < 1 || nd > DS_B - 1) { err = "spec: 1..7 drafts"; return false; }
        const int M = nd + 1;
        if (pos + DS_B > o.max_ctx || pos < 1) { err = "spec: position out of range"; return false; }
        h_ds[0] = anchor; h_ds[1] = pos; h_ds[2] = ds_frow;
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(sh[g].dev));
            CK(cudaMemcpyAsync(db[g].anchor, &h_ds[0], 4, cudaMemcpyHostToDevice, sh[g].st));
            CK(cudaMemcpyAsync(db[g].apos, &h_ds[1], 4, cudaMemcpyHostToDevice, sh[g].st));
            CK(cudaMemcpyAsync(db[g].frow, &h_ds[2], 4, cudaMemcpyHostToDevice, sh[g].st));
            CK(cudaMemcpyAsync(vb[g].pos, &h_ds[1], 4, cudaMemcpyHostToDevice, sh[g].st));
        }
        if (!ds_launch(err)) return false;
        if (!vlaunch(M, err)) return false;
        CK(cudaSetDevice(sh[0].dev));
        CK(cudaMemcpyAsync(h_vio + 32, vb[0].tok, M * 4, cudaMemcpyDeviceToHost, sh[0].st));
        vfinish(M, argmax, logits);
        for (int i = 0; i < nd; ++i) drafts[i] = h_vio[32 + 1 + i];
        return true;
    }

    bool decode(int32_t token, int pos, float* logits, std::string& err) {
        if (pos >= o.max_ctx) { err = "position beyond max_ctx"; return false; }
        h_in[0] = token; h_in[1] = pos;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            CK(cudaSetDevice(s.dev));
            CK(cudaMemcpyAsync(s.tok, &h_in[0], 4, cudaMemcpyHostToDevice, s.st));
            CK(cudaMemcpyAsync(s.pos, &h_in[1], 4, cudaMemcpyHostToDevice, s.st));
        }
        if (!use_graphs) {
            if (!enqueue_token(err)) return false;
        } else {
            if (!gexec[0]) {
                // capture both GPUs' streams at once (their all-reduces wait on each other)
                for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaStreamBeginCapture(sh[g].st, cudaStreamCaptureModeRelaxed)); }
                if (!enqueue_token(err)) return false;
                for (int g = 0; g < NG; ++g) {
                    CK(cudaSetDevice(sh[g].dev));
                    cudaGraph_t gr;
                    CK(cudaStreamEndCapture(sh[g].st, &gr));
                    CK(cudaGraphInstantiate(&gexec[g], gr, 0));
                    CK(cudaGraphDestroy(gr));
                }
            }
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaGraphLaunch(gexec[g], sh[g].st)); }
        }
        finish(logits);
        ds_frow = 0;
        return true;
    }
};

InkEngine::InkEngine() : p_(new Impl) {}
InkEngine::~InkEngine() = default;
const InkConfig& InkEngine::config() const { return p_->c; }
int32_t InkEngine::last_argmax() { return p_->last_best; }

void InkEngine::reset() {
    Impl& I = *p_;
    for (int g = 0; g < NG; ++g) {
        Shard& s = I.sh[g];
        CK(cudaSetDevice(s.dev));
        CK(cudaMemsetAsync(s.khist, 0, (size_t) I.c.n_visits * 3 * LKD * 4, s.st));
        CK(cudaMemsetAsync(s.vhist, 0, (size_t) I.c.n_visits * 3 * LKD * 4, s.st));
        CK(cudaMemsetAsync(s.ahist, 0, (size_t) I.c.n_visits * 3 * D * 4, s.st));
        CK(cudaMemsetAsync(s.mhist, 0, (size_t) I.c.n_visits * 3 * D * 4, s.st));
        CK(cudaStreamSynchronize(s.st));
    }
}

bool InkEngine::decode(int32_t token, int pos, float* logits, std::string& err) { return p_->decode(token, pos, logits, err); }
bool InkEngine::verify(const int32_t* tokens, int m, int pos, float* logits, int32_t* argmax, std::string& err) {
    return p_->verify(tokens, m, pos, logits, argmax, err);
}
bool InkEngine::commit(int n, std::string& err) { return p_->commit(n, err); }
bool InkEngine::spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err) {
    return p_->spec_round(anchor, pos, nd, drafts, argmax, logits, err);
}
bool InkEngine::has_drafter() const { return p_->ds_on; }
bool InkEngine::prepare_speculative(std::string& err) { return p_->prepare_spec(err); }
void InkEngine::debug_prefill_check(const int32_t* tokens, int n) { p_->pf_check(tokens, n); }
bool InkEngine::save_checkpoint(int slot, int pos, std::string& err) { return p_->ckpt_save(slot, pos, err); }
bool InkEngine::restore_checkpoint(int slot, int& pos, std::string& err) { return p_->ckpt_restore(slot, pos, err); }
int InkEngine::park_checkpoint(int slot, std::string& err) { return p_->park(slot, err); }
bool InkEngine::restore_parked(int id, int& pos, std::string& err) { return p_->unpark(id, pos, err); }
bool InkEngine::parked_alive(int id) const {
    for (const auto& r : p_->parked) if (r.id == id) return true;
    return false;
}

bool InkEngine::parked_data(int id, const void*& data, size_t& bytes, int& pos) const {
    for (const auto& r : p_->parked)
        if (r.id == id) { data = p_->park_mem + r.off; bytes = r.size; pos = r.pos; return true; }
    return false;
}
int InkEngine::import_parked(const void* data, size_t bytes, int pos, std::string& err) {
    if (!p_->park_mem) { err = "no parking pool"; return 0; }
    if (pos <= 0 || pos > p_->o.max_ctx || bytes != (size_t) NG * p_->park_gpu_bytes(pos)) { err = "parked record does not match this model / context"; return 0; }
    size_t off = 0;
    if (!p_->park_alloc(bytes, off)) { err = "parking pool full"; return 0; }
    std::memcpy(p_->park_mem + off, data, bytes);
    Impl::ParkRec r; r.id = p_->park_next++; r.pos = pos; r.off = off; r.size = bytes; r.used = ++p_->park_clock;
    p_->parked.push_back(r);
    return r.id;
}
void InkEngine::set_park_evict(bool on) { p_->park_evict = on; }
size_t InkEngine::park_record_bytes(int pos) const { return NG * p_->park_gpu_bytes(pos); }
bool InkEngine::park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err) {
    return p_->park_file(slot, path, pos, bytes, err);
}
bool InkEngine::restore_file(const std::string& path, int pos, size_t bytes, std::string& err) { return p_->unpark_file(path, pos, bytes, err); }
void InkEngine::drop_parked(int id) {
    auto& v = p_->parked;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Impl::ParkRec& r) { return r.id == id; }), v.end());
}
bool InkEngine::prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err) {
    return p_->prefill(tokens, n, pos, logits, err);
}
void InkEngine::set_image_rows(const float* rows) { p_->img_rows = rows; }

bool InkEngine::load(const std::string& path, const EngineOpts& opts, std::string& err) {
    Impl& I = *p_;
    I.o = opts;
    if (!I.pack.open(path, err)) return false;
    try {
        I.build_config();
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        if (ndev < 2) { err = "duet needs 2 GPUs"; return false; }
        for (int g = 0; g < NG; ++g) {
            I.sh[g].dev = g;
            CK(cudaSetDevice(g));
            CK(cudaStreamCreateWithFlags(&I.sh[g].st, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&I.sh[g].cst, cudaStreamNonBlocking));
            for (int k2 = 0; k2 < 2; ++k2)
                for (int h = 0; h < 3; ++h) {
                    CK(cudaEventCreateWithFlags(&I.sh[g].ev_ready[k2][h], cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&I.sh[g].ev_sent[k2][h], cudaEventDisableTiming));
                }
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, g, 1 - g));
            if (!can) { err = "GPUs cannot access each other (P2P)"; return false; }
            const cudaError_t pe = cudaDeviceEnablePeerAccess(1 - g, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
            (void) cudaGetLastError();
        }
        const double t0 = now_s();
        I.load_trunk();
        if (opts.verbose) std::fprintf(stderr, "[duet] trunk loaded (%.1f s)\n", now_s() - t0);
        I.load_experts();
        I.alloc_state();
        I.alloc_prefill();
        I.alloc_verify();
        if (opts.park_bytes) {
            if (cudaHostAlloc((void**) &I.park_mem, opts.park_bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError(); err = "cannot pin " + std::to_string(opts.park_bytes >> 20) + " MiB of host memory for parked sequences"; return false;
            }
            I.park_cap = opts.park_bytes;
        }
        if (opts.drafter) { I.load_drafter(); if (opts.verbose) std::fprintf(stderr, "[duet] DSpark drafter loaded\n"); }
        CK(cudaMallocHost(&I.h_in, 2 * sizeof(int32_t)));
        CK(cudaMallocHost(&I.h_best, 4 * sizeof(float)));
        if (const char* e = std::getenv("DUET_GRAPHS")) I.use_graphs = std::atoi(e) != 0;
        if (const char* e = std::getenv("DUET_FP16_MOE")) I.o.fp16_moe = std::atoi(e) != 0;
        if (const char* e = std::getenv("DUET_FP16_TRUNK")) I.o.fp16_trunk = std::atoi(e) != 0;
        if (const char* e = std::getenv("DUET_FP16_ATTN")) I.o.fp16_attn = std::atoi(e) != 0;
        for (int g = 0; g < NG; ++g) {
            CK(cudaSetDevice(g));
            size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
            if (opts.verbose) std::fprintf(stderr, "[duet] GPU%d: %.2f GiB used, %.2f GiB free\n", g, (tot - fr) / 1073741824.0, fr / 1073741824.0);
        }
        if (opts.verbose) std::fprintf(stderr, "[duet] loaded in %.1f s\n", now_s() - t0);
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
    return true;
}

}  // namespace duet
