// ink_engine.cu - Inkling-2-Mini engine for 2x P100: weight slicing, state, per-token schedule.
#include "ink_engine.h"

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
    // device checkpoints: conv histories + SWA window (last `swa` positions) at position `pos`
    struct Ckpt { int pos = -1; float* hist[NG] = {}; __half* swa[NG] = {}; };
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
            s.recv = dalloc<float>(2 * (size_t) D); s.flag = dalloc<unsigned>(2);
            s.bestv = dalloc<float>(1); s.besti = dalloc<int>(1);
            s.mixpart = dalloc<float>((size_t) MIX_NB * (MIX_NV + MIX_MAXQ)); s.mixctr = dalloc<unsigned>(1); s.routerctr = dalloc<unsigned>(1);
        }
    }

    // ---------------------------------------------------------------- launch helpers (on shard s's stream)
    void gemv(Shard& s, std::initializer_list<GemvSeg> segs, float softcap = 0.f) {
        GemvArgs a{}; int blk = 0;
        for (const GemvSeg& g : segs) { a.s[a.nseg] = g; a.s[a.nseg].blk0 = blk; blk += (g.rows + GEMV_WARPS - 1) / GEMV_WARPS; ++a.nseg; }
        a.softcap = softcap;
        k_gemv<<<blk, GEMV_WARPS * 32, 0, s.st>>>(a);
    }
    void allreduce(int g, const float* local, float* out, float* hist = nullptr, const float* cw = nullptr,
                   float* cur = nullptr, float* block_dst = nullptr, int boundary = 0) {
        Shard& s = sh[g]; Shard& p = sh[1 - g];
        ArArgs a{local, out, p.recv, s.recv, p.flag, s.flag, s.step_base, ar_idx, D, hist, cw, cur, block_dst, boundary};
        k_allreduce<<<1, 1024, 0, s.st>>>(a);
        ++ar_idx;
    }
    void mix(Shard& s, const std::vector<const float*>& states, const float* q, int nq, std::vector<float*> outs,
             std::vector<const float*> nw = {}) {
        MixArgs a{};
        if ((int) states.size() > MIX_MAXS) throw std::runtime_error("mix: too many states");
        for (size_t i = 0; i < states.size(); ++i) a.s[i] = states[i];
        a.ns = (int) states.size(); a.q = q; a.nq = nq; a.eps = c.eps;
        for (int i = 0; i < nq; ++i) { a.out[i] = outs[i]; a.nw[i] = i < (int) nw.size() ? nw[i] : nullptr; }
        a.part = s.mixpart; a.ctr = s.mixctr;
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
            NormArgs n{}; n.eps = c.eps; n.n = nin;
            for (int j = 0; j < nin; ++j) { n.x[j] = s.cur; n.w[j] = nws[j]; n.y[j] = s.in[j]; }
            k_rmsnorm3<<<n.n, 256, 0, s.st>>>(n);
        }
        // 2. loop controllers (passes > 0): messages from the previous pass, then the input norms
        if (ctrl) {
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
        const float* x0 = s.in[0];
        const float* x1 = (swa && !ctrl) ? s.in[0] : s.in[1];
        const float* x2 = (swa && !ctrl) ? s.in[0] : s.in[2];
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
        if (ctrl) {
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
        k_router<<<ROUTER_NB, 256, 0, s.st>>>(W.router, s.mlp_in, s.rlog, W.rbias, s.ids, s.wts, s.routerctr, c.route_scale);
        ExpArgs ea{W.experts, W.estride, W.efmt, W.eouter, s.ids, s.wts, s.mlp_in, s.act, s.part, c.situ_beta, c.situ_lb};
        k_exp_gu<<<TOPK * LINTER / 8, 256, 0, s.st>>>(ea);
        k_exp_dn<<<D / (DN_T / 32), DN_T, 0, s.st>>>(ea);
        allreduce(g, s.part, s.red, s.mhist + (size_t) v * 3 * D, W.mconv, s.cur, nullptr, 0);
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
                for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); CK(cudaMemcpyAsync(sh[g].prelude, sh[g].cur, D * 4, cudaMemcpyDeviceToDevice, sh[g].st)); }
                pl.prelude_blocks = pl.blocks;
            }
            if (ip == c.core_start && pass > 0) {
                pl.bank.assign(pl.blocks.begin() + pl.prelude_blocks.size() + 1, pl.blocks.end());
                for (int g = 0; g < NG; ++g) {
                    CK(cudaSetDevice(sh[g].dev));
                    CK(cudaMemcpyAsync(sh[g].bank_out, sh[g].cur, D * 4, cudaMemcpyDeviceToDevice, sh[g].st));
                    CK(cudaMemcpyAsync(sh[g].cur, sh[g].prelude, D * 4, cudaMemcpyDeviceToDevice, sh[g].st));
                }
                pl.blocks = pl.prelude_blocks;
            }
            (void) core;
            const int ar0 = ar_idx;
            for (int g = 0; g < NG; ++g) {
                CK(cudaSetDevice(sh[g].dev));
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
        }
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
                    if (to_ckpt) CK(cudaMemcpyAsync(b, a, (size_t) n * LKD * 2, cudaMemcpyDeviceToDevice, s.st));
                    else CK(cudaMemcpyAsync(a, b, (size_t) n * LKD * 2, cudaMemcpyDeviceToDevice, s.st));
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
            if (to_ckpt) CK(cudaMemcpyAsync(buf + off, parts[i], sz[i] * 4, cudaMemcpyDeviceToDevice, s.st));
            else CK(cudaMemcpyAsync(parts[i], buf + off, sz[i] * 4, cudaMemcpyDeviceToDevice, s.st));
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
        }
        pos = k.pos;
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
        if (splits == 1) { k_sgemm_nt<BT><<<grid, 256, 0, s.st>>>(A, lda, B, ldb, C, ldc, M, N, K); return; }
        PBuf& b = pb[s.dev];
        k_sgemm_nt<BT><<<grid, 256, 0, s.st>>>(A, lda, B, ldb, b.splitk, N, M, N, K);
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
            a.s[a.nseg++] = GSeg{j.A, j.B, j.C, j.lda, j.K, j.ldc, j.N, j.K, j.bt, tiles};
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
        k_flash<<<dim3((M + FA_BQ - 1) / FA_BQ, LQH), 128, 0, s.st>>>(fa);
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
        if (bm == 64) k_moe_gemm<false, 64><<<dim3(2 * LINTER / GM_BN, tcap), 256, 0, s.st>>>(ma);
        else k_moe_gemm<false, 32><<<dim3(2 * LINTER / GM_BN, tcap), 128, 0, s.st>>>(ma);
        const int cg = D / AR_MOE_G, tpg = cg / GM_BN;
        for (int h = 0; h < AR_MOE_G; ++h) {
            ma.ntile0 = h * tpg;
            if (bm == 64) k_moe_gemm<true, 64><<<dim3(tpg, tcap), 256, 0, s.st>>>(ma);
            else k_moe_gemm<true, 32><<<dim3(tpg, tcap), 128, 0, s.st>>>(ma);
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
            k_embed_norm_m<<<M, 256, 0, s.st>>>(s.embed, b.tok, s.embed_norm, b.cur, c.eps);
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
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); pvisit_a(g, v, pl, M, pos0, seq0); }
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); pvisit_b(g, v, pl, M, seq0); }
            for (int g = 0; g < NG; ++g) { CK(cudaSetDevice(sh[g].dev)); pvisit_c(g, v, pl, M, seq0 + 1); }
            pf_seq += 2;
            if (ip % c.block == 0) { pl.blocks.push_back(pl.next_slot++); if (pl.next_slot > 16) { err = "block slots"; return false; } }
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
    bool prefill(const int32_t* toks, int n, int pos, float* logits, std::string& err) {
        if (n <= 0) { err = "empty prefill"; return false; }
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
void InkEngine::debug_prefill_check(const int32_t* tokens, int n) { p_->pf_check(tokens, n); }
bool InkEngine::save_checkpoint(int slot, int pos, std::string& err) { return p_->ckpt_save(slot, pos, err); }
bool InkEngine::restore_checkpoint(int slot, int& pos, std::string& err) { return p_->ckpt_restore(slot, pos, err); }
bool InkEngine::prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err) {
    return p_->prefill(tokens, n, pos, logits, err);
}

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
        CK(cudaMallocHost(&I.h_in, 2 * sizeof(int32_t)));
        CK(cudaMallocHost(&I.h_best, 4 * sizeof(float)));
        if (const char* e = std::getenv("DUET_GRAPHS")) I.use_graphs = std::atoi(e) != 0;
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
