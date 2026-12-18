// q4 - test driver for the Qwen4 MoE engine.
//   q4 acc   <model.gguf> <ids.txt> <ref.bin> [ctx]   decode logits vs reference logits (llref): KLD, top-1, PPL
//   q4 bench <model.gguf> [n_tokens]                  decode speed
//   q4 gen   <model.gguf> <ids.txt> [n]               greedy continuation of the ids (prints ids)
//   q4 dump  <model.gguf> <ids.txt> <out.bin> [first] decode logits of ids[first..] in the reference format (q4 acc / cmp)
//   q4 nll   <model.gguf> <ids.txt> [first] [bucket]  prefill ids[0, first), decode the rest: NLL / top-1 of the next token
//                                                    per bucket of positions (Q4_VERBOSE: every token)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "q4_engine.h"

using namespace duet;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<int32_t> read_ids(const char* path) {
    std::vector<int32_t> ids;
    std::ifstream f(path);
    for (int v; f >> v;) ids.push_back(v);
    return ids;
}

static void log_softmax(const float* x, int n, std::vector<double>& out) {
    out.resize(n);
    double m = -1e300;
    for (int i = 0; i < n; ++i) m = std::max(m, (double) x[i]);
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp((double) x[i] - m);
    const double ls = std::log(s) + m;
    for (int i = 0; i < n; ++i) out[i] = (double) x[i] - ls;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: q4 acc|bench|gen model.gguf ...\n"); return 2; }
    const std::string mode = argv[1];
    if (mode == "cmp") {   // q4 cmp ref_a.bin ref_b.bin : KLD(a || b), top-1 agreement
        FILE* fa = std::fopen(argv[2], "rb"); FILE* fb = std::fopen(argv[3], "rb");
        if (!fa || !fb) { std::fprintf(stderr, "cannot open\n"); return 1; }
        int ha[3], hb[3];
        if (std::fread(ha, 4, 3, fa) != 3 || std::fread(hb, 4, 3, fb) != 3 || ha[1] != hb[1] || ha[2] != hb[2]) { std::fprintf(stderr, "header mismatch\n"); return 1; }
        const int V = ha[1], rows = std::min(ha[0], hb[0]);
        std::vector<float> a(V), b(V);
        std::vector<double> la, lb;
        double kld = 0, mx = 0; int top1 = 0;
        for (int i = 0; i < rows; ++i) {
            if (std::fread(a.data(), 4, V, fa) != (size_t) V || std::fread(b.data(), 4, V, fb) != (size_t) V) break;
            log_softmax(a.data(), V, la); log_softmax(b.data(), V, lb);
            double kl = 0; int ia = 0, ib = 0;
            for (int k = 0; k < V; ++k) { kl += std::exp(la[k]) * (la[k] - lb[k]); if (a[k] > a[ia]) ia = k; if (b[k] > b[ib]) ib = k; }
            kld += kl; mx = std::max(mx, kl); top1 += ia == ib;
        }
        std::printf("[cmp] rows %d: meanKLD=%.6f maxKLD=%.6f top1=%.2f%%\n", rows, kld / rows, mx, 100.0 * top1 / rows);
        return 0;
    }
    Q4Opts o;
    if (mode == "acc" && argc > 5) o.max_ctx = std::atoi(argv[5]);
    if (const char* e = std::getenv("Q4_GRAPHS")) o.graphs = std::atoi(e) != 0;
    if (const char* e = std::getenv("Q4_CTX")) o.max_ctx = std::atoi(e);
    if (const char* e = std::getenv("Q4_BATCH")) o.max_batch = std::atoi(e);
    if (const char* e = std::getenv("Q4_MTP")) o.mtp_path = e;
    if (const char* e = std::getenv("Q4_STEER")) o.steer_path = e;   // steering file; Q4_STEER_SCALE the scale (default 1)
    Q4Engine eng;
    std::string err;
    if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    if (eng.has_steer()) {
        const float sc = std::getenv("Q4_STEER_SCALE") ? (float) std::atof(std::getenv("Q4_STEER_SCALE")) : 1.f;
        if (!eng.set_steer(sc, err)) { std::fprintf(stderr, "steer: %s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "[q4] steering scale %g\n", sc);
    }
    const int V = eng.config().vocab;
    std::vector<float> logits(V);
    if (mode == "acc") {
        const std::vector<int32_t> ids = read_ids(argv[3]);
        FILE* f = std::fopen(argv[4], "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[4]); return 1; }
        int hdr[3];
        if (std::fread(hdr, 4, 3, f) != 3 || hdr[1] != V) { std::fprintf(stderr, "bad reference header\n"); return 1; }
        const int rows = hdr[0], first = hdr[2];
        const double t0 = now_s();
        if (std::getenv("Q4_STEP")) {
            for (int p = 0; p < first; ++p)
                if (!eng.decode(ids[p], p, nullptr, err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
        } else if (first > 0 && !eng.prefill(ids.data(), first, 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        const double t1 = now_s();
        std::vector<float> ref(V);
        std::vector<double> lr, lg;
        double kld_sum = 0, kld_max = 0, nll_ref = 0, nll_got = 0;
        std::vector<double> klds;
        int top1 = 0, n = 0, nonfinite = 0;
        for (int i = 0; i < rows && first + i + 1 < (int) ids.size(); ++i) {
            const int p = first + i;
            if (!eng.decode(ids[p], p, logits.data(), err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
            if (std::fread(ref.data(), 4, V, f) != (size_t) V) break;
            for (int k = 0; k < V; ++k) if (!std::isfinite(logits[k])) { ++nonfinite; break; }
            log_softmax(ref.data(), V, lr);
            log_softmax(logits.data(), V, lg);
            double kl = 0;
            int ar = 0, ag = 0;
            for (int k = 0; k < V; ++k) {
                kl += std::exp(lr[k]) * (lr[k] - lg[k]);
                if (ref[k] > ref[ar]) ar = k;
                if (logits[k] > logits[ag]) ag = k;
            }
            if (std::getenv("Q4_VERBOSE")) std::printf("pos %d: kld %.5f ref %d got %d\n", p, kl, ar, ag);
            klds.push_back(kl);
            kld_sum += kl; kld_max = std::max(kld_max, kl);
            top1 += ar == ag;
            nll_ref -= lr[ids[p + 1]]; nll_got -= lg[ids[p + 1]];
            ++n;
        }
        std::sort(klds.begin(), klds.end());
        const double p99 = klds.empty() ? 0 : klds[std::min(klds.size() - 1, (size_t) (0.99 * klds.size()))];
        std::printf("[q4 acc] P=%d n=%d | meanKLD=%.6f p99KLD=%.6f maxKLD=%.6f | top1=%.2f%% | PPL ref=%.4f got=%.4f | nonfinite=%d | "
                    "prompt %.1f s (%.1f t/s), eval %.1f s\n",
                    first, n, kld_sum / n, p99, kld_max, 100.0 * top1 / n, std::exp(nll_ref / n), std::exp(nll_got / n), nonfinite,
                    t1 - t0, first / (t1 - t0), now_s() - t1);
        return 0;
    }
    if (mode == "nll") {   // q4 nll model ids.txt first [bucket] : prefill ids[0, first), decode the rest; NLL of the next token per bucket
        const std::vector<int32_t> ids = read_ids(argv[3]);
        const int first = argc > 4 ? std::atoi(argv[4]) : 0, bucket = argc > 5 ? std::atoi(argv[5]) : 256;
        if (first > 0 && !eng.prefill(ids.data(), first, 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        std::vector<double> lg;
        double s = 0, tot = 0; int hit = 0, n = 0, ntot = 0, eot = 0;
        for (int p = first; p + 1 < (int) ids.size(); ++p) {
            if (!eng.decode(ids[p], p, logits.data(), err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
            log_softmax(logits.data(), V, lg);
            const int am = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
            s -= lg[ids[p + 1]]; hit += am == ids[p + 1]; eot += am == 248044; ++n;
            if (std::getenv("Q4_VERBOSE")) std::printf("  pos %d: next %d nll %.2f argmax %d (p %.3f)\n", p, ids[p + 1], -lg[ids[p + 1]], am, std::exp(lg[am]));
            if (n == bucket || p + 2 == (int) ids.size()) {
                std::printf("[q4 nll] pos %d-%d: meanNLL %.3f PPL %.2f top1 %.1f%% argmax-eot %d\n", p + 1 - n, p, s / n, std::exp(s / n), 100.0 * hit / n, eot);
                std::fflush(stdout);
                tot += s; ntot += n; s = 0; hit = 0; n = 0; eot = 0;
            }
        }
        std::printf("[q4 nll] all %d: PPL %.2f\n", ntot, std::exp(tot / ntot));
        return 0;
    }
    if (mode == "dump") {   // q4 dump model ids.txt out.bin first : prefill ids[0, first), decode the rest, logits as llref writes them
        const std::vector<int32_t> ids = read_ids(argv[3]);
        const int first = argc > 5 ? std::atoi(argv[5]) : 0, rows = (int) ids.size() - 1 - first;
        FILE* f = std::fopen(argv[4], "wb");
        if (!f || rows <= 0) { std::fprintf(stderr, "cannot write %s / no rows\n", argv[4]); return 1; }
        const int hdr[3] = {rows, V, first};
        std::fwrite(hdr, 4, 3, f);
        if (first > 0 && !eng.prefill(ids.data(), first, 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        for (int p = first; p < first + rows; ++p) {
            if (!eng.decode(ids[p], p, logits.data(), err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
            std::fwrite(logits.data(), 4, V, f);
        }
        std::fclose(f);
        return 0;
    }
    if (mode == "bench") {
        const int n = argc > 3 ? std::atoi(argv[3]) : 128;
        int32_t t = 248045;
        const int p0 = std::getenv("Q4_POS0") ? std::atoi(std::getenv("Q4_POS0")) : 0;   // decode at a deep position (cost of the indexer)
        for (int p = p0; p < p0 + 4; ++p) { if (!eng.decode(t, p, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; } t = eng.last_argmax(); }
        const double t0 = now_s();
        for (int p = p0 + 4; p < p0 + 4 + n; ++p) { if (!eng.decode(t, p, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; } t = eng.last_argmax(); }
        const double dt = now_s() - t0;
        std::printf("[q4 bench] %d tokens in %.3f s: %.2f t/s (%.2f ms/token)\n", n, dt, n / dt, 1000 * dt / n);
        return 0;
    }
    if (mode == "gen") {
        const std::vector<int32_t> ids = read_ids(argv[3]);
        const int n = argc > 4 ? std::atoi(argv[4]) : 32;
        int p = (int) ids.size();
        const double tp = now_s();
        if (std::getenv("Q4_STEP")) {
            for (int q = 0; q < p; ++q) if (!eng.decode(ids[q], q, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        } else if (!eng.prefill(ids.data(), p, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "[q4 gen] prompt %d tokens in %.3f s (%.1f t/s)\n", p, now_s() - tp, p / (now_s() - tp));
        int32_t t = eng.last_argmax();
        for (int i = 0; i < n; ++i, ++p) {
            std::printf("%d ", t);
            std::fflush(stdout);
            if (!eng.decode(t, p, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            t = eng.last_argmax();
        }
        std::printf("\n");
        eng.dump_print();
        return 0;
    }
    if (mode == "vcheck") {   // q4 vcheck model ids.txt P [reps] : verify rows vs sequential decode logits (KLD, top-1) for m = 1..max
        const std::vector<int32_t> ids = read_ids(argv[3]);
        const int P = std::atoi(argv[4]), reps = argc > 5 ? std::atoi(argv[5]) : 4;
        if (!eng.has_mtp()) { std::fprintf(stderr, "no MTP layer (set Q4_MTP)\n"); return 1; }
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const int VM = eng.max_verify();
        std::vector<float> vl((size_t) VM * V), dl((size_t) VM * V);
        std::vector<double> la, lb;
        int32_t am[32];
        for (int m = 1; m <= VM; ++m) {
            double kmax = 0, ksum = 0; int top = 0, n = 0;
            for (int r = 0; r < reps; ++r) {
                const int p = P + r * 37;
                if (p + m >= (int) ids.size()) break;
                if (!eng.save_checkpoint(0, p, err)) { std::fprintf(stderr, "ckpt: %s\n", err.c_str()); return 1; }
                if (!eng.verify(ids.data() + p, m, p, vl.data(), am, err) || !eng.commit(1, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                int pp;
                if (!eng.restore_checkpoint(0, pp, err)) { std::fprintf(stderr, "restore: %s\n", err.c_str()); return 1; }
                for (int i = 0; i < m; ++i) if (!eng.decode(ids[p + i], p + i, dl.data() + (size_t) i * V, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                for (int i = 0; i < m; ++i) {
                    log_softmax(dl.data() + (size_t) i * V, V, la); log_softmax(vl.data() + (size_t) i * V, V, lb);
                    double kl = 0; int ia = 0, ib = 0;
                    for (int k = 0; k < V; ++k) { kl += std::exp(la[k]) * (la[k] - lb[k]); if (la[k] > la[ia]) ia = k; if (lb[k] > lb[ib]) ib = k; }
                    kmax = std::max(kmax, kl); ksum += kl; top += ia == ib; ++n;
                    if (std::getenv("Q4_VROWS") && m == std::atoi(std::getenv("Q4_VROWS"))) std::printf("  rep %d row %2d kld %.2e\n", r, i, kl);
                }
                // back to p for the next rep's prefix: replay ids[p + m .. next p)
                const int np = P + (r + 1) * 37;
                for (int q = p + m; q < np && q < (int) ids.size(); ++q) if (!eng.decode(ids[q], q, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            }
            std::printf("vcheck m=%2d: rows %3d meanKLD %.2e maxKLD %.2e top1 %d/%d\n", m, n, ksum / std::max(n, 1), kmax, top, n);
        }
        return 0;
    }
    if (mode == "vbench") {   // q4 vbench model ids.txt [reps] : verify cost per token count (verify m + commit 1)
        const std::vector<int32_t> ids = read_ids(argv[3]);
        const int reps = argc > 4 ? std::atoi(argv[4]) : 20;
        if (!eng.has_mtp()) { std::fprintf(stderr, "no MTP layer (set Q4_MTP)\n"); return 1; }
        int p = (int) ids.size();
        if (!eng.prefill(ids.data(), p, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int32_t t = eng.last_argmax(), am[32], toks[32];
        const int only = std::getenv("Q4_VB_ONLY") ? std::atoi(std::getenv("Q4_VB_ONLY")) : 0;
        for (int m = 1; m <= eng.max_verify(); ++m) {
            if (only && m != only) continue;
            double tot = 0;
            for (int r = 0; r < reps + 2; ++r) {
                toks[0] = t;
                for (int i = 1; i < m; ++i) toks[i] = ids[(p + i) % ids.size()];
                const double r0 = now_s();
                if (!eng.verify(toks, m, p, nullptr, am, err) || !eng.commit(1, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                if (r >= 2) tot += now_s() - r0;
                t = am[0]; ++p;
            }
            std::printf("verify m=%2d: %.2f ms\n", m, 1e3 * tot / reps);
        }
        return 0;
    }
    if (mode == "spec") {   // q4 spec model ids.txt n nd : greedy speculative generation (MTP drafts), ids + acceptance
        const std::vector<int32_t> ids = read_ids(argv[3]);
        const int n = argc > 4 ? std::atoi(argv[4]) : 128, nd = argc > 5 ? std::atoi(argv[5]) : 3;
        if (!eng.has_mtp()) { std::fprintf(stderr, "no MTP layer (set Q4_MTP)\n"); return 1; }
        int p = (int) ids.size();
        if (!eng.prefill(ids.data(), p, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int32_t t = eng.last_argmax();
        std::vector<int32_t> out;
        int rounds = 0, acc = 0;
        const double t0 = now_s();
        while ((int) out.size() < n) {
            int32_t drafts[16], am[16];
            const double r0 = now_s();
            if (!eng.spec_round(t, p, nd, drafts, am, nullptr, err)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            const double r1 = now_s();
            int k = 0;
            while (k < nd && drafts[k] == am[k]) ++k;
            if (!eng.commit(k + 1, err)) { std::fprintf(stderr, "commit: %s\n", err.c_str()); return 1; }
            if (std::getenv("Q4_TRACE")) {
                std::fprintf(stderr, "round @%d: drafts", p);
                for (int i = 0; i < nd; ++i) std::fprintf(stderr, " %d/%d", drafts[i], am[i]);
                std::fprintf(stderr, " -> k %d | draft+verify %.1f ms commit %.1f ms\n", k, 1e3 * (r1 - r0), 1e3 * (now_s() - r1));
            }
            out.push_back(t);
            for (int i = 0; i < k; ++i) out.push_back(drafts[i]);
            p += k + 1; t = am[k]; ++rounds; acc += k;
        }
        const double dt = now_s() - t0;
        for (size_t i = 0; i < out.size() && i < (size_t) n; ++i) std::printf("%d ", out[i]);
        std::printf("\n");
        std::fprintf(stderr, "[q4 spec] %zu tokens in %.3f s: %.2f t/s, %d rounds, %.2f drafts accepted / round (of %d)\n", out.size(), dt,
                     out.size() / dt, rounds, (double) acc / rounds, nd);
        return 0;
    }
    std::fprintf(stderr, "unknown mode\n");
    return 2;
}
