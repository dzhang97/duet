// qw - test driver for the Qwen3.5/3.8 engine.
//   qw acc   <model.gguf> <ids.txt> <ref.bin> [ctx]   decode logits vs reference logits (llref): KLD, top-1, PPL
//   qw bench <model.gguf> [n_tokens] [prompt_len]     decode speed
//   qw gen   <model.gguf> <ids.txt> [n]               greedy continuation of the ids (prints ids)
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "qw_engine.h"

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
    if (argc < 3) { std::fprintf(stderr, "usage: qw acc|bench|gen model.gguf ...\n"); return 2; }
    const std::string mode = argv[1];
    QwOpts o;
    if (mode == "acc" && argc > 5) o.max_ctx = std::atoi(argv[5]);
    if (mode == "pbench" && argc > 3) o.max_ctx = std::max(o.max_ctx, std::atoi(argv[3]) + 16);
    if (const char* e = std::getenv("QW_BATCH")) o.max_batch = std::atoi(e);
    if (mode == "ckcheck") o.park_bytes = (size_t) 2 << 30;
    if (std::getenv("QW_NO_MTP")) o.mtp = false;
    if (const char* e = std::getenv("QW_GRAPHS")) o.graphs = std::atoi(e) != 0;
    QwEngine eng;
    std::string err;
    if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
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
        if (!eng.prefill(ids.data(), first, 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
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
            klds.push_back(kl);
            kld_sum += kl; kld_max = std::max(kld_max, kl);
            top1 += ar == ag;
            nll_ref -= lr[ids[p + 1]]; nll_got -= lg[ids[p + 1]];
            ++n;
        }
        std::sort(klds.begin(), klds.end());
        const double p99 = klds.empty() ? 0 : klds[std::min(klds.size() - 1, (size_t) (0.99 * klds.size()))];
        std::printf("[qw acc] P=%d n=%d | meanKLD=%.6f p99KLD=%.6f maxKLD=%.6f | top1=%.2f%% | PPL ref=%.4f got=%.4f | nonfinite=%d | "
                    "prompt %.1f s (%.1f t/s), eval %.1f s\n",
                    first, n, kld_sum / n, p99, kld_max, 100.0 * top1 / n, std::exp(nll_ref / n), std::exp(nll_got / n), nonfinite,
                    t1 - t0, first / (t1 - t0), now_s() - t1);
        return 0;
    }
    if (mode == "ckcheck") {   // qw ckcheck model ids.txt P E : checkpoint / parking round trips must reproduce greedy decode
        std::vector<int32_t> ids = read_ids(argv[3]);
        const int P = argc > 4 ? std::atoi(argv[4]) : 512, E = argc > 5 ? std::atoi(argv[5]) : 32;
        auto run = [&](std::vector<int32_t>& out) {
            int32_t t = eng.last_argmax();
            out.clear();
            for (int i = 0; i < E; ++i) { out.push_back(t); if (!eng.decode(t, P + i, nullptr, err)) return false; t = eng.last_argmax(); }
            return true;
        };
        std::vector<int32_t> a, b, c;
        if (!eng.prefill(ids.data(), P, 0, nullptr, err) || !eng.save_checkpoint(0, P, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const int32_t first = eng.last_argmax();
        if (!run(a)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int pos = 0;
        if (!eng.restore_checkpoint(0, pos, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        // last_argmax refers to the last decode: re-seed with the first token
        std::vector<int32_t> tmp = {first};
        { int32_t t = first; b.clear(); for (int i = 0; i < E; ++i) { b.push_back(t); if (!eng.decode(t, P + i, nullptr, err)) return 1; t = eng.last_argmax(); } }
        const int id = eng.park_checkpoint(0, err);
        if (!id) { std::fprintf(stderr, "park failed: %s\n", err.c_str()); return 1; }
        // overwrite everything with another prompt
        eng.reset();
        std::vector<int32_t> other(ids.begin() + 100, ids.begin() + 100 + P);
        if (!eng.prefill(other.data(), P, 0, nullptr, err)) return 1;
        if (!eng.restore_parked(id, pos, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        { int32_t t = first; c.clear(); for (int i = 0; i < E; ++i) { c.push_back(t); if (!eng.decode(t, P + i, nullptr, err)) return 1; t = eng.last_argmax(); } }
        int db = 0, dc = 0;
        for (int i = 0; i < E; ++i) { db += a[i] != b[i]; dc += a[i] != c[i]; }
        std::printf("[qw ckcheck] P=%d E=%d restored-checkpoint mismatches %d, parked mismatches %d (pos %d)\n", P, E, db, dc, pos);
        return db || dc;
    }
    if (mode == "snapcheck") {   // qw snapcheck model ids.txt P S E : snapshot at S inside a P-token prefill
        std::vector<int32_t> ids = read_ids(argv[3]);
        const int P = std::atoi(argv[4]), S = std::atoi(argv[5]), E = argc > 6 ? std::atoi(argv[6]) : 32;
        auto gen = [&](std::vector<int32_t>& out) {
            int32_t t = eng.last_argmax(); out.clear();
            for (int i = 0; i < E; ++i) { out.push_back(t); if (!eng.decode(t, P + i, nullptr, err)) return false; t = eng.last_argmax(); }
            return true;
        };
        std::vector<int32_t> a, b;
        eng.reset();
        if (!eng.prefill(ids.data(), P, 0, nullptr, err, S, 1) || !gen(a)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int pos = 0;
        if (!eng.restore_checkpoint(1, pos, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (!eng.prefill(ids.data() + S, P - S, S, nullptr, err) || !gen(b)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int d = 0; for (int i = 0; i < E; ++i) d += a[i] != b[i];
        std::printf("[qw snapcheck] P=%d S=%d (restored pos %d): %d/%d greedy tokens differ\n", P, S, pos, d, E);
        return d != 0;
    }
    if (mode == "spec" || mode == "vcheck") {
        // qw spec model ids.txt P E nd : greedy plain vs MTP speculative (nd drafts per round)
        // qw vcheck model ids.txt P M  : verify logits of M tokens vs decode logits (KLD)
        std::vector<int32_t> ids = read_ids(argv[3]);
        const int P = std::atoi(argv[4]), E = std::atoi(argv[5]);
        if (mode == "vcheck") {
            const int M = E;
            eng.reset();
            if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            std::vector<float> dec((size_t) M * V);
            int32_t t = eng.last_argmax();
            std::vector<int32_t> toks;
            for (int i = 0; i < M; ++i) { toks.push_back(t); if (!eng.decode(t, P + i, dec.data() + (size_t) i * V, err)) return 1; t = eng.last_argmax(); }
            eng.reset();
            if (!eng.prefill(ids.data(), P, 0, nullptr, err)) return 1;
            std::vector<float> ver((size_t) M * V); std::vector<int32_t> am(M);
            if (!eng.verify(toks.data(), M, P, ver.data(), am.data(), err)) { std::fprintf(stderr, "verify: %s\n", err.c_str()); return 1; }
            std::vector<double> a, b;
            for (int i = 0; i < M; ++i) {
                log_softmax(dec.data() + (size_t) i * V, V, a); log_softmax(ver.data() + (size_t) i * V, V, b);
                double kl = 0, md = 0; int ad = 0;
                for (int k = 0; k < V; ++k) { kl += std::exp(a[k]) * (a[k] - b[k]); md = std::max(md, (double) std::fabs(dec[(size_t) i * V + k] - ver[(size_t) i * V + k])); if (dec[(size_t) i * V + k] > dec[(size_t) i * V + ad]) ad = k; }
                std::printf("[qw vcheck] row %d: KLD %.2e max|dlogit| %.2e argmax dec %d ver %d\n", i, kl, md, ad, am[i]);
            }
            return 0;
        }
        const int nd = argc > 6 ? std::atoi(argv[6]) : 3;
        eng.reset();
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::vector<int32_t> plain;
        double t0 = now_s();
        { int32_t t = eng.last_argmax(); for (int i = 0; i < E; ++i) { plain.push_back(t); if (!eng.decode(t, P + i, nullptr, err)) return 1; t = eng.last_argmax(); } }
        const double t_plain = now_s() - t0;
        eng.reset();
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) return 1;
        std::vector<int32_t> out;
        int32_t anchor = eng.last_argmax();
        int pos = P, rounds = 0, acc = 0;
        t0 = now_s();
        while ((int) out.size() < E) {
            int32_t drafts[16], am[16];
            if (!eng.spec_round(anchor, pos, nd, drafts, am, nullptr, err)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            int k = 0;
            while (k < nd && drafts[k] == am[k]) ++k;
            if (!eng.commit(k + 1, err)) { std::fprintf(stderr, "commit: %s\n", err.c_str()); return 1; }
            out.push_back(anchor);
            for (int i = 0; i < k; ++i) out.push_back(drafts[i]);
            anchor = am[k];
            pos += k + 1; ++rounds; acc += k;
        }
        const double t_spec = now_s() - t0;
        out.resize(E);
        int same = 0; while (same < E && out[same] == plain[same]) ++same;
        std::printf("[qw spec] P=%d E=%d nd=%d | plain %.2f t/s | spec %.2f t/s (%d rounds, %.2f tok/round, accept %.2f) | identical prefix %d/%d\n",
                    P, E, nd, E / t_plain, E / t_spec, rounds, (double) E / rounds, (double) acc / (rounds * nd), same, E);
        return 0;
    }
    if (mode == "vtime") {   // qw vtime model ids.txt P : timing of decode, verify(M), commit, spec_round(nd)
        std::vector<int32_t> ids = read_ids(argv[3]);
        const int P = std::atoi(argv[4]);
        eng.reset();
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int pos = P; int32_t t = eng.last_argmax();
        auto dec = [&](int n) { double t0 = now_s(); for (int i = 0; i < n; ++i) { eng.decode(t, pos++, nullptr, err); t = eng.last_argmax(); } return (now_s() - t0) / n * 1e3; };
        dec(4);
        std::printf("[qw vtime] decode %.2f ms\n", dec(16));
        const int R = 8;
        for (int M = 1; M <= eng.max_verify(); ++M) {
            double tv = 0, tc = 0, tr = 0;
            for (int r = 0; r < R; ++r) {
                int32_t toks[16], am[16], dr[16];
                for (int i = 0; i < M; ++i) toks[i] = t;
                double t0 = now_s();
                eng.verify(toks, M, pos, nullptr, am, err);
                double t1 = now_s();
                eng.commit(1, err);
                double t2 = now_s();
                tv += t1 - t0; tc += t2 - t1; pos += 1; t = am[0];
                if (M >= 2) {
                    t0 = now_s();
                    eng.spec_round(t, pos, M - 1, dr, am, nullptr, err);
                    eng.commit(1, err);
                    tr += now_s() - t0; pos += 1; t = am[0];
                }
            }
            std::printf("[qw vtime] M=%d verify %.2f ms  commit(1) %.2f ms  spec_round(nd=%d)+commit %.2f ms\n", M, tv / R * 1e3, tc / R * 1e3, M - 1, tr / R * 1e3);
        }
        return 0;
    }
    if (mode == "pbench") {   // prefill speed: qw pbench model P
        const int P = argc > 3 ? std::atoi(argv[3]) : 512;
        std::vector<int32_t> ids(P);
        for (int i = 0; i < P; ++i) ids[i] = 1000 + (i * 7919) % 50000;
        eng.reset();
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        eng.reset();
        const double t0 = now_s();
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const double dt = now_s() - t0;
        std::printf("[qw pbench] P=%d prefill %.1f t/s (%.2f s)\n", P, P / dt, dt);
        return 0;
    }
    if (mode == "bench") {
        const int n = argc > 3 ? std::atoi(argv[3]) : 128;
        const int P = argc > 4 ? std::atoi(argv[4]) : 16;
        for (int p = 0; p < P; ++p) if (!eng.decode(1000 + p, p, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int32_t t = eng.last_argmax();
        const double t0 = now_s();
        for (int i = 0; i < n; ++i) {
            if (!eng.decode(t, P + i, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            t = eng.last_argmax();
        }
        const double dt = now_s() - t0;
        std::printf("[qw bench] P=%d decode=%.2f t/s (%d tokens, %.2f ms/token)\n", P, n / dt, n, 1000 * dt / n);
        return 0;
    }
    if (mode == "gen") {
        std::vector<int32_t> ids = read_ids(argv[3]);
        const int n = argc > 4 ? std::atoi(argv[4]) : 32;
        for (size_t p = 0; p < ids.size(); ++p) if (!eng.decode(ids[p], (int) p, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int pos = (int) ids.size();
        for (int i = 0; i < n; ++i) {
            const int32_t t = eng.last_argmax();
            std::printf("%d ", t);
            if (!eng.decode(t, pos++, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        }
        std::printf("\n");
        return 0;
    }
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
