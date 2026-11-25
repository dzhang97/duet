// duet CLI: acc (KLD vs reference logits), gen (greedy stream), bench (decode speed)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ink_engine.h"
#include "tokenizer.h"

using namespace duet;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<int32_t> read_ids(const std::string& p) {
    std::vector<int32_t> v;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); std::exit(1); }
    int32_t t;
    while (std::fread(&t, 4, 1, f) == 1) v.push_back(t);
    std::fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "usage: duet <acc|gen|bench> --pack PATH [--ids IDS] [--ref REF] [--prompt N] [--gen N] [--ctx N] [--batch N] [--prefill] [--out FILE]\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "tokenize") {   // duet tokenize GGUF (--text TEXT | --roundtrip IDS N)
        if (argc < 4) { std::fprintf(stderr, "usage: duet tokenize GGUF --text TEXT | --roundtrip IDS N\n"); return 2; }
        Tokenizer tk; std::string err;
        if (!tk.load_gguf(argv[2], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (std::string(argv[3]) == "--text") {
            for (int32_t id : tk.encode(argv[4])) std::printf("%d ", id);
            std::printf("\n");
            return 0;
        }
        // decode a window of reference ids to text, re-encode, and compare
        const std::vector<int32_t> ref = read_ids(argv[4]);
        const size_t n = std::min(ref.size(), (size_t) std::atol(argv[5]));
        size_t pos = 0, segs = 0, bad = 0, toks = 0;
        // split at special tokens (they are never produced by plain-text encoding)
        while (pos < n) {
            size_t e = pos;
            while (e < n && !tk.is_special(ref[e])) ++e;
            if (e > pos) {
                std::vector<int32_t> seg(ref.begin() + pos, ref.begin() + e);
                const std::vector<int32_t> got = tk.encode(tk.decode(seg));
                ++segs; toks += seg.size();
                if (got != seg) {
                    if (bad < 5) {
                        size_t k = 0; while (k < seg.size() && k < got.size() && seg[k] == got[k]) ++k;
                        std::fprintf(stderr, "mismatch in segment %zu at token %zu: ref", segs, k);
                        for (size_t q = k; q < std::min(seg.size(), k + 6); ++q) std::fprintf(stderr, " %d[%s]", seg[q], tk.decode(seg[q]).c_str());
                        std::fprintf(stderr, " | got");
                        for (size_t q = k; q < std::min(got.size(), k + 6); ++q) std::fprintf(stderr, " %d[%s]", got[q], tk.decode(got[q]).c_str());
                        std::fprintf(stderr, "\n");
                    }
                    ++bad;
                }
            }
            pos = e + 1;
        }
        std::printf("[tokenize] roundtrip: %zu segments, %zu tokens, %zu mismatched segments\n", segs, toks, bad);
        return bad ? 1 : 0;
    }
    std::string pack, ids_path, ref_path, out_path;
    int prompt = 512, gen = 128, ctx = 0, batch = 2048;
    bool use_prefill = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--pack") pack = next();
        else if (a == "--ids") ids_path = next();
        else if (a == "--ref") ref_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--prompt") prompt = std::atoi(next().c_str());
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--batch") batch = std::atoi(next().c_str());
        else if (a == "--prefill") use_prefill = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }

    // reference header decides the positions for acc
    int P = prompt, E = gen, Vref = 0;
    FILE* rf = nullptr;
    if (mode == "acc") {
        rf = std::fopen(ref_path.c_str(), "rb");
        int32_t hdr[3];
        if (!rf || std::fread(hdr, 4, 3, rf) != 3) { std::fprintf(stderr, "bad ref %s\n", ref_path.c_str()); return 1; }
        P = hdr[0]; E = hdr[1]; Vref = hdr[2];
    }
    EngineOpts o;
    o.max_ctx = ctx > 0 ? ctx : ((P + E + 1023) / 1024 + 1) * 1024;
    o.max_batch = batch;
    InkEngine eng;
    std::string err;
    if (!eng.load(pack, o, err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    const int V = eng.config().vocab;
    std::vector<int32_t> ids;
    if (!ids_path.empty()) ids = read_ids(ids_path);

    if (mode == "acc") {
        if (Vref != V) { std::fprintf(stderr, "vocab mismatch %d vs %d\n", Vref, V); return 1; }
        std::vector<float> lg((size_t) V), rl((size_t) V);
        double kld_sum = 0, kld_max = 0, nll_ref = 0, nll_got = 0;
        int top1 = 0, n = 0, nonfinite = 0;
        std::vector<double> klds;
        const double t0 = now_s();
        int tstart = 0;
        if (use_prefill) {   // batched prefill of tokens [0, P]: its logits are the first reference row
            if (!eng.prefill(ids.data(), P + 1, 0, lg.data(), err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
            std::fprintf(stderr, "[duet acc] prefill of %d tokens: %.2f s\n", P + 1, now_s() - t0);
            tstart = P;
        }
        for (int t = tstart; t < P + E; ++t) {
            const bool want = t >= P;
            if (!(use_prefill && t == P) && !eng.decode(ids[t], t, want ? lg.data() : nullptr, err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
            if (!want) continue;
            if (std::fread(rl.data(), 4, V, rf) != (size_t) V) { std::fprintf(stderr, "short ref\n"); return 1; }
            if (t + 1 >= P + E) break;  // the last row predicts a token outside the window
            bool ok = true;
            for (int v = 0; v < V; ++v) if (!std::isfinite(lg[v])) { ok = false; break; }
            if (!ok) { ++nonfinite; continue; }
            const int bp = (int) (std::max_element(rl.begin(), rl.end()) - rl.begin());
            const int bq = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
            top1 += bp == bq;
            double zp = 0, zq = 0;
            for (int v = 0; v < V; ++v) { zp += std::exp((double) rl[v] - rl[bp]); zq += std::exp((double) lg[v] - lg[bq]); }
            const double lzp = rl[bp] + std::log(zp), lzq = lg[bq] + std::log(zq);
            double k = 0;
            for (int v = 0; v < V; ++v) { const double lp = rl[v] - lzp, lq = lg[v] - lzq; k += std::exp(lp) * (lp - lq); }
            kld_sum += k; kld_max = std::max(kld_max, k); klds.push_back(k);
            nll_ref += -(rl[ids[t + 1]] - lzp); nll_got += -(lg[ids[t + 1]] - lzq);
            ++n;
        }
        std::sort(klds.begin(), klds.end());
        const double p99 = klds.empty() ? 0 : klds[(size_t) (0.99 * (klds.size() - 1))];
        std::printf("[duet acc] P=%d n=%d | meanKLD=%.6f p99KLD=%.6f maxKLD=%.6f | top1=%.2f%% | PPL ref=%.4f got=%.4f | nonfinite=%d | %.1f s\n",
                    P, n, n ? kld_sum / n : 0.0, p99, kld_max, n ? 100.0 * top1 / n : 0.0,
                    std::exp(nll_ref / std::max(1, n)), std::exp(nll_got / std::max(1, n)), nonfinite, now_s() - t0);
        return 0;
    }
    if (mode == "pfcheck") { eng.debug_prefill_check(ids.data(), P); return 0; }
    if (mode == "ckcheck") {   // checkpoint at P, decode E tokens past it, restore, compare the next logits with a fresh run
        std::vector<float> a((size_t) V), b((size_t) V);
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (!eng.save_checkpoint(0, P, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        for (int t = P; t < P + E; ++t) eng.decode(ids[t], t, nullptr, err);
        int pos = -1;
        if (!eng.restore_checkpoint(0, pos, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        eng.decode(ids[pos], pos, a.data(), err);
        eng.decode(ids[pos + 1], pos + 1, a.data(), err);
        eng.reset();
        eng.prefill(ids.data(), P, 0, nullptr, err);
        eng.decode(ids[P], P, b.data(), err);
        eng.decode(ids[P + 1], P + 1, b.data(), err);
        double md = 0;
        for (int v = 0; v < V; ++v) md = std::max(md, (double) std::fabs(a[v] - b[v]));
        std::printf("[ckcheck] P=%d decoded %d past the checkpoint; restored pos %d; max |logit diff| = %g\n", P, E, pos, md);
        return md == 0 ? 0 : 1;
    }
    if (mode == "gen") {
        int32_t next = 0;
        for (int t = 0; t < P; ++t) {
            if (!eng.decode(ids[t], t, nullptr, err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
        }
        next = eng.last_argmax();
        std::vector<int32_t> outt{next};
        for (int i = 1; i < E; ++i) {
            if (!eng.decode(next, P + i - 1, nullptr, err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
            next = eng.last_argmax();
            outt.push_back(next);
        }
        FILE* f = out_path.empty() ? stdout : std::fopen(out_path.c_str(), "w");
        for (int32_t t : outt) std::fprintf(f, "%d\n", t);
        if (f != stdout) std::fclose(f);
        std::fprintf(stderr, "[duet gen] P=%d generated=%zu\n", P, outt.size());
        return 0;
    }
    if (mode == "bench") {
        std::vector<int32_t> pr(P);
        for (int i = 0; i < P; ++i) pr[i] = ids.empty() ? 100 + i % 1000 : ids[i % ids.size()];
        double t0 = now_s();
        if (use_prefill) {
            // warm-up chunk (allocations, first-launch costs), then timed prefill from position 0
            if (!eng.prefill(pr.data(), std::min(P, 64), 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            eng.reset();
            t0 = now_s();
            if (!eng.prefill(pr.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        } else {
            for (int t = 0; t < P; ++t) if (!eng.decode(pr[t], t, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        }
        const double t1 = now_s();
        int32_t next = eng.last_argmax();
        for (int i = 0; i < E; ++i) {
            if (!eng.decode(next, P + i, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            next = eng.last_argmax();
        }
        const double t2 = now_s();
        std::printf("[duet bench] prompt=%d (%s %.1f t/s) | decode=%.2f t/s (%d tokens, %.2f ms/token)\n",
                    P, use_prefill ? "prefill" : "token-by-token", P / (t1 - t0), E / (t2 - t1), E, 1000.0 * (t2 - t1) / E);
        return 0;
    }
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
