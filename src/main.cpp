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
#include "chat.h"
#include "spec.h"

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
    bool use_prefill = false, use_draft = false, use_lookup = false;
    int nd_arg = -1;   // spec: fixed draft length, or adaptive when < 0
    std::string tok_path, chat_q, effort;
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
        else if (a == "--draft") use_draft = true;
        else if (a == "--lookup") use_lookup = true;
        else if (a == "--nd") nd_arg = std::atoi(next().c_str());
        else if (a == "--tok") tok_path = next();
        else if (a == "--chat") chat_q = next();
        else if (a == "--effort") effort = next();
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
    o.drafter = use_draft || mode == "spec" || mode == "parkcheck";
    if (mode == "parkcheck") o.park_bytes = (size_t) 2048 << 20;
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
        FILE* dump = out_path.empty() ? nullptr : std::fopen(out_path.c_str(), "wb");   // own logits in the reference format
        if (dump) { const int32_t h[3] = {P, E, V}; std::fwrite(h, 4, 3, dump); }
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
            if (dump) std::fwrite(lg.data(), 4, V, dump);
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
        if (dump) std::fclose(dump);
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
    if (mode == "parkcheck") {   // park a checkpoint at P, overwrite every cache with another prompt, restore, compare
        std::vector<float> a((size_t) V), b((size_t) V);
        if ((int) ids.size() < 2 * P + 2) { std::fprintf(stderr, "need %d ids\n", 2 * P + 2); return 1; }
        if (!eng.prefill(ids.data(), P, 0, nullptr, err) || !eng.save_checkpoint(0, P, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const int id = eng.park_checkpoint(0, err);
        if (!id) { std::fprintf(stderr, "park failed: %s\n", err.c_str()); return 1; }
        eng.reset();
        if (!eng.prefill(ids.data() + P / 2 + 7, P + 2, 0, nullptr, err) || !eng.save_checkpoint(0, P + 2, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        for (int t = 0; t < 4; ++t) eng.decode(ids[t], P + 2 + t, nullptr, err);
        int pos = -1;
        if (!eng.restore_parked(id, pos, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        double md = 0;
        for (int t = 0; t < E; ++t) {
            eng.decode(ids[pos + t], pos + t, a.data(), err);
            if (t == E - 1) break;
        }
        eng.reset();
        eng.prefill(ids.data(), P, 0, nullptr, err);
        for (int t = 0; t < E; ++t) eng.decode(ids[P + t], P + t, b.data(), err);
        for (int v = 0; v < V; ++v) md = std::max(md, (double) std::fabs(a[v] - b[v]));
        std::printf("[parkcheck] P=%d parked, other prompt prefilled, restored pos %d, %d decodes: max |logit diff| = %g\n", P, pos, E, md);
        return md == 0 ? 0 : 1;
    }
    if (mode == "vcheck") {   // verify(M) rows vs M sequential decodes; commit(k) then decode the rest vs the same
        const int M = std::min(E, 16);
        std::vector<float> ref((size_t) M * V), got((size_t) M * V), tmp((size_t) V);
        std::vector<int32_t> am(16);
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        for (int i = 0; i < M; ++i) eng.decode(ids[P + i], P + i, ref.data() + (size_t) i * V, err);
        auto kld = [&](const float* p, const float* q) {
            double mp = -1e30, mq = -1e30, zp = 0, zq = 0, k = 0;
            for (int v = 0; v < V; ++v) { mp = std::max(mp, (double) p[v]); mq = std::max(mq, (double) q[v]); }
            for (int v = 0; v < V; ++v) { zp += std::exp(p[v] - mp); zq += std::exp(q[v] - mq); }
            for (int v = 0; v < V; ++v) { const double lp = p[v] - mp - std::log(zp), lq = q[v] - mq - std::log(zq); k += std::exp(lp) * (lp - lq); }
            return k;
        };
        const int kc = std::max(1, M / 2);
        for (int pass = 0; pass < 2; ++pass) {
            eng.reset();
            if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            if (!eng.verify(ids.data() + P, M, P, got.data(), am.data(), err)) { std::fprintf(stderr, "verify: %s\n", err.c_str()); return 1; }
            if (pass == 0) {
                for (int i = 0; i < M; ++i) {
                    const float* r = ref.data() + (size_t) i * V; const float* g = got.data() + (size_t) i * V;
                    double md = 0; for (int v = 0; v < V; ++v) md = std::max(md, (double) std::fabs(r[v] - g[v]));
                    const int br = (int) (std::max_element(r, r + V) - r);
                    std::printf("[vcheck] row %2d: max|dlogit| %.3g  KLD %.3g  argmax ref %d verify %d (gpu %d)\n", i, md, kld(r, g), br,
                                (int) (std::max_element(g, g + V) - g), am[i]);
                }
            } else {
                if (!eng.commit(kc, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                for (int i = kc; i < M; ++i) {
                    eng.decode(ids[P + i], P + i, tmp.data(), err);
                    const float* r = ref.data() + (size_t) i * V;
                    double md = 0; for (int v = 0; v < V; ++v) md = std::max(md, (double) std::fabs(r[v] - tmp[v]));
                    std::printf("[vcheck] commit %d, decode row %2d: max|dlogit| %.3g  KLD %.3g\n", kc, i, md, kld(r, tmp.data()));
                }
            }
        }
        // timing per M
        const char* vm = std::getenv("DUET_VM");
        for (int m = vm ? std::atoi(vm) : 1; m <= (vm ? std::atoi(vm) : 16); ++m) {
            eng.verify(ids.data() + P, m, P, nullptr, am.data(), err);
            const int iters = std::getenv("DUET_VITERS") ? std::atoi(std::getenv("DUET_VITERS")) : vm ? 50 : 10;
            const double t0 = now_s();
            for (int it = 0; it < iters; ++it) eng.verify(ids.data() + P, m, P, nullptr, am.data(), err);
            std::printf("[vcheck] verify M=%2d: %.2f ms\n", m, (now_s() - t0) * 1000.0 / iters);
        }
        return 0;
    }
    if (mode == "spec") {     // greedy: plain decode vs DSpark speculative decode of E tokens after a P-token prompt
        std::vector<int32_t> ref, out;
        Tokenizer tk;
        const bool have_tok = !tok_path.empty() && tk.load_gguf(tok_path, err);
        if (!chat_q.empty()) {    // prompt = rendered chat [{user: chat_q}]
            if (!have_tok) { std::fprintf(stderr, "--chat needs --tok GGUF\n"); return 1; }
            JV msgs = JV::arr(), m = JV::obj();
            m.set("role", JV::str("user")); m.set("content", JV::str(chat_q)); msgs.push(m);
            std::vector<int32_t> pr;
            if (!render_chat(tk, msgs, JV(), effort.empty() ? JV() : JV::str(effort), pr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            ids = pr; P = (int) pr.size();
        }
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        int32_t next = eng.last_argmax();
        double t0 = now_s();
        ref.push_back(next);
        for (int i = 1; i < E; ++i) { eng.decode(next, P + i - 1, nullptr, err); next = eng.last_argmax(); ref.push_back(next); }
        const double t_plain = now_s() - t0;
        eng.reset();
        if (!eng.prefill(ids.data(), P, 0, nullptr, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        next = eng.last_argmax();
        out.push_back(next);
        if (!eng.prepare_speculative(err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }   // graph capture, untimed
        int pos = P, rounds = 0, plain = 0;
        int32_t drafts[16], am[16];
        std::vector<int> hist_n(17, 0);
        SpecPolicy pol;
        pol.t_plain = t_plain / E;
        SampleParams g; g.temperature = 0;
        std::mt19937_64 rng(1);
        t0 = now_s();
        std::vector<int32_t> hist(ids.begin(), ids.begin() + P);
        hist.push_back(next);
        SpecPolicy lpols[2] = {lookup_policy(), lookup_policy()};   // prompt-lookup rounds, short / long matches
        int lk_rounds = 0, lk_tokens = 0;
        while ((int) out.size() < E) {
            const int room = std::min(7, E - (int) out.size());
            const int lroom = std::min(SpecPolicy::ND_MAX, E - (int) out.size());
            if (use_lookup && lroom >= 1) {
                int32_t ld[SpecPolicy::ND_MAX + 1];
                int ml = 0;
                const int k = lookup_draft(hist, 4, lroom, ld, 16384, &ml);
                SpecPolicy& lpol = lpols[lookup_bucket(ml)];
                lpol.t_plain = pol.t_plain;
                int best = 0; double br = 0;
                for (int nd = 1; nd <= k; ++nd) { const double r = lpol.rate(nd); if (r > br) { br = r; best = nd; } }
                if (best > 0 && br > pol.plain_rate() * 1.03 && (nd_arg >= 0 || br >= pol.rate(std::max(1, pol.choose(room) ))))  {
                    int32_t toks[SpecPolicy::ND_MAX + 1]; toks[0] = next;
                    for (int i = 0; i < best; ++i) toks[1 + i] = ld[i];
                    const double t1 = now_s();
                    if (!eng.verify(toks, best + 1, pos, nullptr, am, err)) { std::fprintf(stderr, "verify: %s\n", err.c_str()); return 1; }
                    int32_t nx = 0;
                    const int acc = accept_round(best, ld, am, nullptr, V, g, rng, nx);
                    eng.commit(acc + 1, err);
                    lpol.on_round(best, acc, now_s() - t1);
                    if (std::getenv("DUET_SPEC_TRACE")) std::fprintf(stderr, "[trace] lookup ml=%d k=%d nd=%d acc=%d %.1f ms E=%.2f\n", ml, k, best, acc, (now_s() - t1) * 1e3, lpol.expect(best));
                    for (int i = 0; i < acc; ++i) { out.push_back(ld[i]); hist.push_back(ld[i]); }
                    out.push_back(nx); hist.push_back(nx);
                    next = nx; pos += acc + 1; ++lk_rounds; lk_tokens += acc + 1; ++hist_n[acc + 1];
                    continue;
                }
            }
            const int nd = nd_arg >= 0 ? nd_arg : pol.choose(room);
            if (std::getenv("DUET_SPEC_TRACE") && nd > 0) std::fprintf(stderr, "[trace] dspark choose nd=%d acc=%.2f E=%.2f t=%.1f ms tp=%.1f ms\n", nd, pol.acc(), pol.expect(nd), pol.round_time(nd) * 1e3, pol.t_plain * 1e3);
            if (nd == 0) {
                const double t1 = now_s();
                eng.decode(next, pos, nullptr, err);
                pol.on_plain(now_s() - t1);
                next = eng.last_argmax(); out.push_back(next); hist.push_back(next); ++pos; ++plain;
                continue;
            }
            const double t1 = now_s();
            if (!eng.spec_round(next, pos, nd, drafts, am, nullptr, err)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            int32_t nx = 0;
            const int k = accept_round(nd, drafts, am, nullptr, V, g, rng, nx);
            for (int i = 0; i < k; ++i) { out.push_back(drafts[i]); hist.push_back(drafts[i]); }
            out.push_back(nx); hist.push_back(nx);
            eng.commit(k + 1, err);
            pol.on_round(nd, k, now_s() - t1);
            next = nx;
            pos += k + 1; ++rounds; ++hist_n[k + 1];
        }
        const double t_spec = now_s() - t0;
        out.resize(E);
        int same = 0; while (same < E && out[same] == ref[same]) ++same;
        std::printf("[duet spec] P=%d E=%d nd=%s | plain %.2f t/s | spec %.2f t/s (%d rounds, %.2f tok/round, %d plain steps, acc %.2f) | identical prefix %d/%d\n",
                    P, E, nd_arg >= 0 ? std::to_string(nd_arg).c_str() : "auto", E / t_plain, E / t_spec, rounds,
                    rounds ? (double) (E - plain - lk_tokens) / rounds : 0.0, plain, pol.acc(), same, E);
        if (nd_arg < 0) { std::printf("[duet spec] round ms by nd:"); for (int k = 1; k <= 7; ++k) std::printf(" %d:%.1f", k, pol.t_round[k] * 1e3); std::printf(" | plain %.1f\n", pol.t_plain * 1e3); }
        if (have_tok) std::printf("[duet spec] output: %s\n", tk.decode(out).c_str());
        std::printf("[duet spec] accepted-per-round histogram:");
        for (int i = 1; i <= 8; ++i) std::printf(" %d:%d", i, hist_n[i]);
        std::printf(" | lookup rounds %d (%d tokens)", lk_rounds, lk_tokens);
        std::printf("\n");
        return 0;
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
