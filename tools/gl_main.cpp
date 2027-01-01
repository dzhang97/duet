// gl_main.cpp - CLI test / accuracy / benchmark tool for Muse Glimmer 1.5 + DFlash-2 (GlEngine).
//   gl acc     <model.gguf> <ids.txt> <ref.bin> [max_ctx]
//   gl bench   <model.gguf> <prompt_len> [gen_len] [max_ctx] [batch]
//   gl spec    <model.gguf> <dflash.gguf> <ids.txt> <prompt_len> <gen_len> [nd]
//   gl vcheck  <model.gguf> <ids.txt> <prompt_len> [m]
//   gl ckcheck <model.gguf> <ids.txt> <prompt_len>
//   gl gen     <model.gguf> [dflash.gguf] <prompt_text> <gen_len> [nd]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "gl_engine.h"
#include "kv15_codec.h"
#include "spec.h"
#include "tokenizer.h"

using namespace duet;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<int32_t> read_ids(const std::string& path) {
    std::vector<int32_t> out;
    std::ifstream f(path);
    for (int32_t v; f >> v;) out.push_back(v);
    return out;
}

double kld_row(const float* p_logits, const float* q_logits, int V, bool& top1_eq, double& nll_p, double& nll_q, int32_t next_tok) {
    float mp = -1e30f, mq = -1e30f;
    int ap = 0, aq = 0;
    for (int i = 0; i < V; ++i) {
        if (p_logits[i] > mp) { mp = p_logits[i]; ap = i; }
        if (q_logits[i] > mq) { mq = q_logits[i]; aq = i; }
    }
    top1_eq = (ap == aq);
    double sp = 0, sq = 0;
    for (int i = 0; i < V; ++i) { sp += std::exp((double) (p_logits[i] - mp)); sq += std::exp((double) (q_logits[i] - mq)); }
    const double lp = std::log(sp), lq = std::log(sq);
    double kl = 0;
    for (int i = 0; i < V; ++i) {
        const double logp = (double) (p_logits[i] - mp) - lp;
        const double logq = (double) (q_logits[i] - mq) - lq;
        const double p = std::exp(logp);
        if (p > 1e-12) kl += p * (logp - logq);
    }
    if (next_tok >= 0 && next_tok < V) {
        nll_p = -((double) (p_logits[next_tok] - mp) - lp);
        nll_q = -((double) (q_logits[next_tok] - mq) - lq);
    }
    return kl;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
            "usage:\n"
            "  gl acc     <model.gguf> <ids.txt> <ref.bin> [max_ctx]\n"
            "  gl bench   <model.gguf> <prompt_len> [gen_len=128] [max_ctx=32768] [batch=2048]\n"
            "  gl spec    <model.gguf> <dflash.gguf> <ids.txt> <prompt_len> <gen_len> [nd=8]\n"
            "  gl vcheck  <model.gguf> <ids.txt> <prompt_len> [m=16]\n"
            "  gl ckcheck <model.gguf> <ids.txt> <prompt_len>\n"
            "  gl gen     <model.gguf> <dflash.gguf|none> <text> <gen_len> [nd=8]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    std::string err;

    if (cmd == "acc") {
        if (argc < 5) { std::fprintf(stderr, "gl acc model ids.txt ref.bin [max_ctx]\n"); return 2; }
        auto ids = read_ids(argv[3]);
        FILE* rf = std::fopen(argv[4], "rb");
        if (!rf) { std::fprintf(stderr, "cannot open %s\n", argv[4]); return 1; }
        int32_t rows = 0, vocab = 0, first = 0;
        if (std::fread(&rows, 4, 1, rf) != 1 || std::fread(&vocab, 4, 1, rf) != 1 || std::fread(&first, 4, 1, rf) != 1) return 1;
        GlEngine eng;
        GlOpts o;
        o.max_ctx = argc > 5 ? std::atoi(argv[5]) : std::max<int>(4096, (int) ids.size() + 256);
        o.max_batch = 2048;
        o.max_checkpoints = 1;
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        if (first > 0) {
            if (!eng.prefill(ids.data(), first, 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        }
        std::vector<float> ref(vocab), got(vocab);
        std::vector<double> kls;
        int t1 = 0; double nll_r = 0, nll_g = 0; int nll_n = 0;
        for (int r = 0; r < rows; ++r) {
            if (std::fread(ref.data(), 4, vocab, rf) != (size_t) vocab) break;
            const int pos = first + r;
            if (!eng.decode(ids[pos], pos, got.data(), err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
            bool eq = false; double nr = 0, ng = 0;
            const int32_t nxt = (pos + 1 < (int) ids.size()) ? ids[pos + 1] : -1;
            const double kl = kld_row(ref.data(), got.data(), vocab, eq, nr, ng, nxt);
            kls.push_back(kl);
            if (eq) ++t1;
            if (nxt >= 0) { nll_r += nr; nll_g += ng; ++nll_n; }
        }
        std::fclose(rf);
        std::sort(kls.begin(), kls.end());
        double mean = std::accumulate(kls.begin(), kls.end(), 0.0) / std::max<size_t>(1, kls.size());
        double p99 = kls.empty() ? 0 : kls[(size_t) (0.99 * (kls.size() - 1))];
        double mx = kls.empty() ? 0 : kls.back();
        std::printf("rows=%zu mean_KLD=%.6f p99_KLD=%.6f max_KLD=%.6f top1=%.2f%% (%d/%zu) PPL_ref=%.4f PPL_duet=%.4f\n",
                    kls.size(), mean, p99, mx, 100.0 * t1 / std::max<size_t>(1, kls.size()), t1, kls.size(),
                    nll_n ? std::exp(nll_r / nll_n) : 0.0, nll_n ? std::exp(nll_g / nll_n) : 0.0);
        return 0;
    }

    if (cmd == "bench") {
        if (argc < 4) return 2;
        const int plen = std::atoi(argv[3]);
        const int glen = argc > 4 ? std::atoi(argv[4]) : 128;
        const int ctx  = argc > 5 ? std::atoi(argv[5]) : std::max(32768, plen + glen + 256);
        const int bat  = argc > 6 ? std::atoi(argv[6]) : 2048;
        GlEngine eng;
        GlOpts o; o.max_ctx = ctx; o.max_batch = bat; o.max_checkpoints = 2;
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        std::vector<int32_t> prompt(plen);
        for (int i = 0; i < plen; ++i) prompt[i] = 100 + (i * 37) % 10000;
        // warmup
        if (!eng.decode(100, 0, nullptr, err)) { std::fprintf(stderr, "warmup: %s\n", err.c_str()); return 1; }
        eng.reset();
        const double tp0 = now_s();
        if (!eng.prefill(prompt.data(), plen, 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        const double tp1 = now_s();
        int32_t tok = eng.last_argmax();
        // 1 warm decode step (graph capture for this bucket)
        if (!eng.decode(tok, plen, nullptr, err)) { std::fprintf(stderr, "dec0: %s\n", err.c_str()); return 1; }
        tok = eng.last_argmax();
        const double td0 = now_s();
        for (int i = 1; i < glen; ++i) {
            if (!eng.decode(tok, plen + i, nullptr, err)) { std::fprintf(stderr, "dec: %s\n", err.c_str()); return 1; }
            tok = eng.last_argmax();
        }
        const double td1 = now_s();
        std::printf("prefill %d tokens: %.2f s (%.1f t/s)\n", plen, tp1 - tp0, plen / (tp1 - tp0));
        std::printf("decode  %d tokens at pos %d: %.2f s (%.1f t/s, %.2f ms/tok)\n",
                    glen - 1, plen, td1 - td0, (glen - 1) / (td1 - td0), 1e3 * (td1 - td0) / (glen - 1));
        return 0;
    }

    if (cmd == "bench-ctx") {
        if (argc < 3) return 2;
        const int ctx = argc > 3 ? std::atoi(argv[3]) : 1048576;
        const int glen = argc > 4 ? std::atoi(argv[4]) : 64;
        GlEngine eng;
        GlOpts o; o.max_ctx = ctx; o.max_batch = 2048; o.max_checkpoints = 2;
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        if (!eng.decode(100, 0, nullptr, err)) { std::fprintf(stderr, "warmup: %s\n", err.c_str()); return 1; }
        for (int pos : {512, 4096, 32768, 150000, 262144, 512000, 1048000}) {
            if (pos + glen >= ctx) continue;
            int32_t tok = 100;
            if (!eng.decode(tok, pos, nullptr, err)) { std::fprintf(stderr, "dec0@%d: %s\n", pos, err.c_str()); return 1; }
            tok = eng.last_argmax();
            const double td0 = now_s();
            for (int i = 1; i < glen; ++i) {
                if (!eng.decode(tok, pos + i, nullptr, err)) { std::fprintf(stderr, "dec@%d: %s\n", pos + i, err.c_str()); return 1; }
                tok = eng.last_argmax();
            }
            const double td1 = now_s();
            std::printf("decode %3d tokens at pos %7d: %5.2f s (%5.1f t/s, %6.2f ms/tok)\n",
                        glen - 1, pos, td1 - td0, (glen - 1) / (td1 - td0), 1e3 * (td1 - td0) / (glen - 1));
            std::fflush(stdout);
        }
        return 0;
    }

    if (cmd == "spec") {
        if (argc < 7) return 2;
        auto ids = read_ids(argv[4]);
        const int plen = std::min<int>((int) ids.size(), std::atoi(argv[5]));
        const int glen = std::atoi(argv[6]);
        const int nd = argc > 7 ? std::atoi(argv[7]) : 8;
        GlEngine eng;
        GlOpts o; o.max_ctx = std::max(32768, plen + glen + 256); o.max_batch = 2048; o.dflash_path = argv[3];
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        if (!eng.prepare_speculative(err)) { std::fprintf(stderr, "prep: %s\n", err.c_str()); return 1; }
        // Plain greedy reference
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        std::vector<int32_t> plain;
        int32_t tok = eng.last_argmax();
        plain.push_back(tok);
        const double t0 = now_s();
        for (int i = 1; i < glen; ++i) {
            if (!eng.decode(tok, plen + i - 1, nullptr, err)) { std::fprintf(stderr, "dec: %s\n", err.c_str()); return 1; }
            tok = eng.last_argmax();
            plain.push_back(tok);
        }
        const double dt_plain = now_s() - t0;

        // Speculative DFlash-2 greedy
        eng.reset();
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) { std::fprintf(stderr, "prefill2: %s\n", err.c_str()); return 1; }
        std::vector<int32_t> spec_out;
        tok = eng.last_argmax();
        spec_out.push_back(tok);
        int pos = plen, rounds = 0, total_drafts = 0, total_acc = 0;
        const double ts0 = now_s();
        while ((int) spec_out.size() < glen) {
            int32_t drafts[16], am[16];
            const int cur_nd = std::min(nd, glen - (int) spec_out.size());
            if (cur_nd < 1) break;
            if (!eng.spec_round(tok, pos, cur_nd, drafts, am, nullptr, err)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            int acc = 0;
            while (acc < cur_nd && drafts[acc] == am[acc]) ++acc;
            const int32_t next = am[acc];
            if (!eng.commit(acc + 1, err)) { std::fprintf(stderr, "commit: %s\n", err.c_str()); return 1; }
            for (int i = 0; i < acc; ++i) spec_out.push_back(drafts[i]);
            spec_out.push_back(next);
            tok = next;
            pos += acc + 1;
            ++rounds;
            total_drafts += cur_nd;
            total_acc += acc;
        }
        const double dt_spec = now_s() - ts0;
        int match = 0;
        const int cmp_n = std::min<int>((int) plain.size(), (int) spec_out.size());
        while (match < cmp_n && plain[match] == spec_out[match]) ++match;
        std::printf("plain: %.1f t/s (%.2f ms/tok)\n", (glen - 1) / dt_plain, 1e3 * dt_plain / (glen - 1));
        std::printf("dflash2 (nd=%d): %.1f t/s (%.2f ms/round, %d rounds, mean %.2f tok/round, acc %.1f%% = %d/%d, exact greedy match %d/%d)\n",
                    nd, (spec_out.size() - 1) / dt_spec, 1e3 * dt_spec / std::max(1, rounds), rounds,
                    (double) (spec_out.size() - 1) / std::max(1, rounds),
                    100.0 * total_acc / std::max(1, total_drafts), total_acc, total_drafts, match, cmp_n);
        return 0;
    }

    if (cmd == "vcheck") {
        if (argc < 5) return 2;
        auto ids = read_ids(argv[3]);
        const int plen = std::atoi(argv[4]);
        const int m = argc > 5 ? std::atoi(argv[5]) : 16;
        GlEngine eng;
        GlOpts o; o.max_ctx = std::max(4096, plen + m + 64); o.max_batch = 2048;
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        const int V = eng.config().vocab;
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) return 1;
        std::vector<float> seq_l((size_t) m * V), ver_l((size_t) m * V);
        for (int i = 0; i < m; ++i)
            if (!eng.decode(ids[plen + i], plen + i, seq_l.data() + (size_t) i * V, err)) return 1;
        eng.reset();
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) return 1;
        std::vector<int32_t> am(m);
        const double tv0 = now_s();
        if (!eng.verify(ids.data() + plen, m, plen, ver_l.data(), am.data(), err)) return 1;
        const double tv1 = now_s();
        double max_kl = 0; int eq_n = 0;
        for (int i = 0; i < m; ++i) {
            bool eq = false; double a = 0, b = 0;
            const double kl = kld_row(seq_l.data() + (size_t) i * V, ver_l.data() + (size_t) i * V, V, eq, a, b, -1);
            max_kl = std::max(max_kl, kl);
            if (eq) ++eq_n;
        }
        std::printf("vcheck m=%d: %.2f ms, max_KLD=%.6e, top1=%d/%d\n", m, (tv1 - tv0) * 1e3, max_kl, eq_n, m);
        return 0;
    }

    if (cmd == "tcheck") {
        // Verify tree attention (verify_tree) and non-prefix KV compaction (commit_tree) match sequential decode!
        // Usage: gl tcheck MODEL.gguf [DFLASH.gguf|none] TOKENS.ids PLEN
        if (argc < 6) return 2;
        auto ids = read_ids(argv[4]);
        const int plen = std::atoi(argv[5]);
        GlEngine eng;
        GlOpts o; o.max_ctx = std::max(4096, plen + 128); o.max_batch = 2048;
        if (std::string(argv[3]) != "none") o.dflash_path = argv[3];
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        const int V = eng.config().vocab;
        // Build a non-trivial branching 16-node tree (3 branches at depth 1, 2 at depth 2, up to depth 5)
        const int parent[16] = {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 9, 11, 14};
        int depth[16] = {};
        uint16_t mask[16] = {};
        int32_t ttoks[16] = {};
        for (int i = 0; i < 16; ++i) {
            depth[i] = (parent[i] < 0) ? 0 : (depth[parent[i]] + 1);
            mask[i] = (uint16_t) ((parent[i] < 0 ? 0u : mask[parent[i]]) | (1u << i));
            ttoks[i] = ids[plen + i];
        }
        // 1. Ground-truth sequential logits for every node i = 0..15 along its ancestor path
        std::vector<float> ref_l((size_t) 16 * V);
        for (int i = 0; i < 16; ++i) {
            std::vector<int> path;
            for (int cur = i; cur >= 0; cur = parent[cur]) path.push_back(cur);
            std::reverse(path.begin(), path.end());
            eng.reset();
            if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) return 1;
            for (size_t j = 0; j < path.size(); ++j) {
                float* dst = (j + 1 == path.size()) ? (ref_l.data() + (size_t) i * V) : nullptr;
                if (!eng.decode(ttoks[path[j]], plen + (int) j, dst, err)) return 1;
            }
        }
        // 2. Single verify_tree call
        eng.reset();
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) return 1;
        std::vector<float> tree_l((size_t) 16 * V);
        int32_t am[16];
        const double tv0 = now_s();
        if (!eng.verify_tree(ttoks, depth, mask, 16, plen, tree_l.data(), am, err)) {
            std::fprintf(stderr, "verify_tree: %s\n", err.c_str()); return 1;
        }
        const double tv1 = now_s();
        double max_kl = 0.0; int eq_n = 0;
        for (int i = 0; i < 16; ++i) {
            bool eq = false; double a = 0, b = 0;
            const double kl = kld_row(ref_l.data() + (size_t) i * V, tree_l.data() + (size_t) i * V, V, eq, a, b, -1);
            max_kl = std::max(max_kl, kl);
            if (eq) ++eq_n;
        }
        // 3. Commit a non-prefix branch {0, 2, 6, 11, 14, 15} (depth 5!) and check 16 follow-up decode steps!
        const int acc_slots[6] = {0, 2, 6, 11, 14, 15};
        if (!eng.commit_tree(acc_slots, 6, err)) { std::fprintf(stderr, "commit_tree: %s\n", err.c_str()); return 1; }
        std::vector<int32_t> got_follow(16);
        int32_t tok = am[15];
        for (int i = 0; i < 16; ++i) {
            if (!eng.decode(tok, plen + 6 + i, nullptr, err)) return 1;
            tok = eng.last_argmax();
            got_follow[i] = tok;
        }
        // Reference sequential decode of the same branch + 16 follow-up steps
        eng.reset();
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) return 1;
        for (int j = 0; j < 6; ++j) {
            if (!eng.decode(ttoks[acc_slots[j]], plen + j, nullptr, err)) return 1;
        }
        std::vector<int32_t> ref_follow(16);
        tok = eng.last_argmax();
        for (int i = 0; i < 16; ++i) {
            if (!eng.decode(tok, plen + 6 + i, nullptr, err)) return 1;
            tok = eng.last_argmax();
            ref_follow[i] = tok;
        }
        int feq = 0;
        for (int i = 0; i < 16; ++i) if (got_follow[i] == ref_follow[i]) ++feq;
        std::printf("tcheck m=16: %.2f ms, max_KLD=%.6e, top1=%d/16, commit_tree({0,2,6,11,14,15}) follow=%d/16\n",
                    (tv1 - tv0) * 1e3, max_kl, eq_n, feq);
        return (max_kl < 1e-3 && feq == 16) ? 0 : 1;
    }

    if (cmd == "tspec") {
        // Sampled T=1.0 A/B benchmark: plain vs linear DFlash-2 vs tree DFlash-2 on the same prompt!
        // Usage: gl tspec MODEL.gguf DFLASH.gguf TOKENS.ids PLEN GLEN [TEMP]
        if (argc < 7) return 2;
        auto ids = read_ids(argv[4]);
        const int plen = std::atoi(argv[5]);
        const int glen = std::atoi(argv[6]);
        const double temp = argc > 7 ? std::atof(argv[7]) : 1.0;
        GlEngine eng;
        GlOpts o; o.max_ctx = std::max(4096, plen + glen + 64); o.max_batch = 2048; o.dflash_path = argv[3];
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        if (!eng.prepare_speculative(err)) { std::fprintf(stderr, "prep: %s\n", err.c_str()); return 1; }
        SampleParams sp; sp.temperature = temp; sp.top_p = 0.95; sp.min_p = 0.0; sp.top_k = 0;
        const int tk_k = 256;
        auto row_probs = [&](int row, const std::vector<std::pair<float, int32_t>>& cand, double sa,
                             std::vector<std::pair<int32_t, double>>& d) -> bool {
            if (filtered_probs_topk(cand, sa, sp, d)) return true;
            std::vector<float> full(eng.config().vocab);
            if (!eng.read_logits_row(row, full.data(), err)) return false;
            filtered_probs(full.data(), eng.config().vocab, sp, d);
            return true;
        };

        // 1. Plain decode_topk
        eng.reset();
        std::vector<float> init_l(eng.config().vocab);
        if (!eng.prefill(ids.data(), plen, 0, init_l.data(), err)) return 1;
        std::mt19937_64 rng0(42);
        int32_t tok = sample(init_l.data(), eng.config().vocab, sp, rng0);
        const double tp0 = now_s();
        for (int i = 1; i < glen; ++i) {
            std::vector<std::pair<float, int32_t>> cand; double sa = 0;
            if (!eng.decode_topk(tok, plen + i - 1, tk_k, (float) temp, cand, sa, err)) return 1;
            std::vector<std::pair<int32_t, double>> d;
            if (!row_probs(0, cand, sa, d)) return 1;
            tok = sample_from(d, rng0);
        }
        const double dt_plain = now_s() - tp0;

        // 2. Linear sampled DFlash-2 (nd_max = 11, pmin = 0.2)
        eng.reset();
        if (!eng.prefill(ids.data(), plen, 0, init_l.data(), err)) return 1;
        std::mt19937_64 rng1(42);
        tok = sample(init_l.data(), eng.config().vocab, sp, rng1);
        int pos = plen, gen = 1, rounds_lin = 0, acc_lin = 0;
        const double tl0 = now_s();
        while (gen < glen) {
            int32_t toks[16]; toks[0] = tok;
            std::vector<std::vector<std::pair<int32_t, double>>> dq(11);
            int nd = 0;
            for (int32_t t = tok; nd < std::min(11, glen - gen); ++nd) {
                std::vector<std::pair<float, int32_t>> dc;
                if (!eng.draft_topk(t, pos, nd, 20, dc, err)) return 1;
                draft_probs(dc, sp, 20, dq[nd]);
                if (dq[nd].empty() || dq[nd][0].second < 0.2) break;
                t = toks[1 + nd] = sample_from(dq[nd], rng1);
            }
            if (nd == 0) {
                std::vector<std::pair<float, int32_t>> cand; double sa = 0;
                if (!eng.decode_topk(tok, pos, tk_k, (float) temp, cand, sa, err)) return 1;
                std::vector<std::pair<int32_t, double>> d;
                if (!row_probs(0, cand, sa, d)) return 1;
                tok = sample_from(d, rng1); ++pos; ++gen; ++rounds_lin;
                continue;
            }
            std::vector<std::vector<std::pair<float, int32_t>>> tc; std::vector<double> ts;
            if (!eng.verify_topk(toks, nd + 1, pos, tk_k, (float) temp, tc, ts, err)) return 1;
            std::vector<std::pair<int32_t, double>> d, r;
            std::uniform_real_distribution<double> U(0.0, 1.0);
            int k = nd; int32_t next = 0;
            for (int j = 0; j <= nd; ++j) {
                if (!row_probs(j, tc[j], ts[j], d)) return 1;
                if (j == nd) { next = sample_from(d, rng1); k = j; break; }
                const double px = prob_of(d, toks[1 + j]), qx = prob_of(dq[j], toks[1 + j]);
                if (qx > 0.0 && U(rng1) * qx < px) continue;
                r.clear(); double tot = 0.0;
                for (const auto& x : d) { const double v = x.second - prob_of(dq[j], x.first); if (v > 0.0) { r.emplace_back(x.first, v); tot += v; } }
                next = tot > 0.0 ? sample_from(r, rng1) : sample_from(d, rng1);
                k = j; break;
            }
            if (!eng.commit(k + 1, err)) return 1;
            acc_lin += k; ++rounds_lin; pos += k + 1; gen += k + 1; tok = next;
        }
        const double dt_lin = now_s() - tl0;

        // 3. Tree sampled DFlash-2 (TreeSpecPolicy)
        eng.reset();
        if (!eng.prefill(ids.data(), plen, 0, init_l.data(), err)) return 1;
        std::mt19937_64 rng2(42);
        tok = sample(init_l.data(), eng.config().vocab, sp, rng2);
        pos = plen; gen = 1; int rounds_tr = 0, acc_tr = 0;
        TreeSpecPolicy tpol; tpol.t_plain = dt_plain / (glen - 1);
        int32_t lc[15][16]; float ls[15][16][16];
        DraftTree tr;
        const double tt0 = now_s();
        while (gen < glen) {
            const int lim = std::min(15, glen - gen);
            const int bnd = std::max(3, std::min(lim, tpol.choose(lim)));
            const double tr0 = now_s();
            if (!eng.draft_lattice(tok, pos, lc, ls, err)) return 1;
            build_dflash_tree(tok, lc, ls, sp, bnd + 1, bnd, tpol.step_acc, rng2, tr);
            std::vector<std::vector<std::pair<float, int32_t>>> tc; std::vector<double> ts;
            if (!eng.verify_tree_topk(tr.toks, tr.depth, tr.mask, tr.n, pos, tk_k, (float) temp, tc, ts, err)) return 1;
            int acc_slots[16]; acc_slots[0] = 0; int na = 1, ft = 0, fa = 0, cur = 0; int32_t next = 0;
            std::vector<std::pair<int32_t, double>> d;
            for (;;) {
                if (!row_probs(cur, tc[cur], ts[cur], d)) return 1;
                const int nn = accept_tree_node(tr, cur, d, rng2, next, ft, fa);
                if (nn < 0) break;
                acc_slots[na++] = nn; cur = nn;
            }
            if (!eng.commit_tree(acc_slots, na, err)) return 1;
            tpol.on_round(bnd, acc_slots, na, ft, fa, now_s() - tr0);
            acc_tr += na - 1; ++rounds_tr; pos += na; gen += na; tok = next;
        }
        const double dt_tr = now_s() - tt0;
        std::printf("tspec (T=%.2f, plen=%d, glen=%d):\n", temp, plen, glen);
        std::printf("  plain : %.1f t/s (%.2f ms/tok)\n", (glen - 1) / dt_plain, dt_plain * 1e3 / (glen - 1));
        std::printf("  linear: %.1f t/s (avg %.2f tok/rnd, %d rnds, %.1f ms/rnd)\n",
                    (glen - 1) / dt_lin, (double) (glen - 1) / rounds_lin, rounds_lin, dt_lin * 1e3 / rounds_lin);
        std::printf("  tree  : %.1f t/s (avg %.2f tok/rnd, %d rnds, %.1f ms/rnd)\n",
                    (glen - 1) / dt_tr, (double) (glen - 1) / rounds_tr, rounds_tr, dt_tr * 1e3 / rounds_tr);
        return 0;
    }

    if (cmd == "ckcheck") {
        if (argc < 5) return 2;
        auto ids = read_ids(argv[3]);
        const int plen = std::atoi(argv[4]);
        GlEngine eng;
        GlOpts o; o.max_ctx = std::max(4096, plen + 128); o.max_batch = 2048; o.max_checkpoints = 2; o.park_bytes = 256ull << 20;
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) return 1;
        if (!eng.save_checkpoint(0, plen, err)) { std::fprintf(stderr, "save_ckpt: %s\n", err.c_str()); return 1; }
        const int pid = eng.park_checkpoint(0, err);
        if (!pid) { std::fprintf(stderr, "park: %s\n", err.c_str()); return 1; }
        std::vector<int32_t> ref_g;
        int32_t tok = eng.last_argmax();
        for (int i = 0; i < 32; ++i) {
            if (!eng.decode(tok, plen + i, nullptr, err)) return 1;
            tok = eng.last_argmax();
            ref_g.push_back(tok);
        }
        // clobber state with unrelated prompt
        std::vector<int32_t> junk(64, 500);
        eng.reset();
        if (!eng.prefill(junk.data(), 64, 0, nullptr, err)) return 1;
        // restore parked
        int rpos = 0;
        if (!eng.restore_parked(pid, rpos, err)) { std::fprintf(stderr, "restore_parked: %s\n", err.c_str()); return 1; }
        std::vector<int32_t> got_g;
        tok = ref_g[0]; // wait: start from same first token
        if (!eng.prefill(ids.data() + plen - 1, 1, plen - 1, nullptr, err)) return 1; // re-get argmax at plen-1? No, just restore and use saved first token!
        if (!eng.restore_parked(pid, rpos, err)) return 1;
        // Re-check using last_argmax from original prefill
        eng.reset();
        if (!eng.prefill(ids.data(), plen, 0, nullptr, err)) return 1;
        const int32_t first_tok = eng.last_argmax();
        if (!eng.restore_parked(pid, rpos, err)) return 1;
        tok = first_tok;
        for (int i = 0; i < 32; ++i) {
            if (!eng.decode(tok, plen + i, nullptr, err)) return 1;
            tok = eng.last_argmax();
            got_g.push_back(tok);
        }
        int eq = 0;
        for (int i = 0; i < 32; ++i) if (ref_g[i] == got_g[i]) ++eq;
        std::printf("ckcheck/parkcheck (pos=%d): %d/32 exact match\n", rpos, eq);
        return eq == 32 ? 0 : 1;
    }

    if (cmd == "gen") {
        if (argc < 6) return 2;
        Tokenizer tk;
        if (!tk.load_gguf(argv[2], err)) { std::fprintf(stderr, "tok: %s\n", err.c_str()); return 1; }
        GlEngine eng;
        GlOpts o; o.max_ctx = 8192; o.max_batch = 2048;
        if (std::string(argv[3]) != "none") o.dflash_path = argv[3];
        if (!eng.load(argv[2], o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        const int glen = std::atoi(argv[5]);
        const int nd = argc > 6 ? std::atoi(argv[6]) : 8;
        std::vector<int32_t> ids;
        if (tk.bos() >= 0) ids.push_back(tk.bos());
        auto eids = tk.encode(argv[4]);
        ids.insert(ids.end(), eids.begin(), eids.end());
        if (!eng.prefill(ids.data(), (int) ids.size(), 0, nullptr, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
        int32_t tok = eng.last_argmax();
        std::printf("%s", tk.decode(tok).c_str());
        int pos = (int) ids.size(), gen = 1;
        const double t0 = now_s();
        if (eng.has_dflash() && nd > 0) {
            while (gen < glen) {
                int32_t drafts[16], am[16];
                const int cur_nd = std::min(nd, glen - gen);
                if (!eng.spec_round(tok, pos, cur_nd, drafts, am, nullptr, err)) { std::fprintf(stderr, "\nspec: %s\n", err.c_str()); return 1; }
                int acc = 0;
                while (acc < cur_nd && drafts[acc] == am[acc]) ++acc;
                if (!eng.commit(acc + 1, err)) return 1;
                for (int i = 0; i < acc; ++i) { std::printf("%s", tk.decode(drafts[i]).c_str()); ++gen; }
                tok = am[acc];
                std::printf("%s", tk.decode(tok).c_str());
                ++gen;
                pos += acc + 1;
                std::fflush(stdout);
            }
        } else {
            while (gen < glen) {
                if (!eng.decode(tok, pos, nullptr, err)) return 1;
                tok = eng.last_argmax();
                std::printf("%s", tk.decode(tok).c_str());
                ++gen; ++pos;
                std::fflush(stdout);
            }
        }
        std::printf("\n[%.1f t/s]\n", (gen - 1) / (now_s() - t0));
        return 0;
    }

    if (cmd == "kvcheck") {
        // Cross-machine parity check: ingest dumped KV15 v1/v2 slices (global + optional SWA & DFlash-2 taps)
        // for [0, P) + local P100 tail [P, N), and compare last-token logits (and optional DFlash-2 drafts)
        // against full local P100 prefill on [0, N).
        if (argc < 5) {
            std::fprintf(stderr, "usage: gl kvcheck MODEL.gguf IDS.txt KV_DUMP.bin [TAIL=2048] [CTX=32768] [DFLASH.gguf]\n");
            return 2;
        }
        const std::string model = argv[2], ids_path = argv[3], dump_path = argv[4];
        const int tail = argc > 5 ? std::max(1, std::atoi(argv[5])) : 2048;
        const int ctx  = argc > 6 ? std::atoi(argv[6]) : 32768;
        const std::string dflash_path = argc > 7 ? argv[7] : "";
        std::vector<int32_t> ids;
        {
            std::ifstream f(ids_path);
            int32_t x;
            while (f >> x) ids.push_back(x);
        }
        if ((int) ids.size() <= tail) {
            std::fprintf(stderr, "need > %d tokens in %s (got %zu)\n", tail, ids_path.c_str(), ids.size());
            return 2;
        }
        const int N = (int) ids.size();
        const int P = N - tail;
        GlEngine eng;
        GlOpts o; o.max_ctx = std::max(ctx, N + 64); o.max_batch = 2048; o.graphs = false; o.dflash_path = dflash_path;
        std::string err;
        if (!eng.load(model, o, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        const int V = eng.config().vocab;
        const int swa_win = eng.config().swa_window;
        const int swa_beg = (P > swa_win) ? (P - swa_win) : 0;

        // 1. Reference full local prefill on [0, N)
        std::vector<float> ref_lg(V), ing_lg(V);
        const double t0 = now_s();
        if (!eng.prefill(ids.data(), N, 0, ref_lg.data(), err)) { std::fprintf(stderr, "local prefill: %s\n", err.c_str()); return 1; }
        const double local_ms = (now_s() - t0) * 1e3;
        int32_t ref_df_cand[15][16]{}; float ref_df_sc[15][16][16]{};
        if (eng.has_dflash()) {
            if (!eng.draft_lattice(eng.last_argmax(), N, ref_df_cand, ref_df_sc, err)) {
                std::fprintf(stderr, "local dflash: %s\n", err.c_str()); return 1;
            }
        }

        // 2. Reset, ingest KV15 v1/v2 frames from KV_DUMP.bin covering [0, P), then local tail [P, N)
        eng.reset();
        FILE* f = std::fopen(dump_path.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", dump_path.c_str()); return 1; }
        int slices = 0, swa_slices = 0, df_slices = 0;
        std::vector<uint8_t> pl;
        const double t1 = now_s();
        for (;;) {
            kv15::Header h{};
            const size_t nr = std::fread(&h, 1, sizeof(h), f);
            if (nr == 0) break;
            if (nr != sizeof(h) || h.magic != kv15::MAGIC) { std::fprintf(stderr, "bad KV15 frame in %s\n", dump_path.c_str()); std::fclose(f); return 1; }
            pl.resize(h.payload_len);
            if (h.payload_len && std::fread(pl.data(), 1, h.payload_len, f) != h.payload_len) {
                std::fprintf(stderr, "truncated KV15 payload in %s\n", dump_path.c_str()); std::fclose(f); return 1;
            }
            if (!kv15::verify_frame_crc32c(h, pl.data(), pl.size())) {
                std::fprintf(stderr, "CRC32C mismatch in %s seq=%u\n", dump_path.c_str(), h.seq_no); std::fclose(f); return 1;
            }
            if (h.msg_type == kv15::MSG_KV_SLICE) {
                const int cnt = (int) (h.token_end - h.token_start);
                if (h.flags & kv15::FLAG_IS_DFLASH) {
                    if (eng.has_dflash()) {
                        if (!eng.ingest_dflash_tap(h.layer_idx, (int) h.token_start - swa_beg, cnt, h.dtype, pl.data(), pl.size(), err) ||
                            !eng.sync_kv_ingest(err)) {
                            std::fprintf(stderr, "dflash tap ingest: %s\n", err.c_str()); std::fclose(f); return 1;
                        }
                        ++df_slices;
                    }
                } else if (h.flags & kv15::FLAG_GLOBAL_ATTN) {
                    if (!eng.ingest_global_kv(h.layer_idx, (int) h.token_start, cnt, h.dtype, h.kv_layout, pl.data(), pl.size(), err) ||
                        !eng.sync_kv_ingest(err)) {
                        std::fprintf(stderr, "global ingest: %s\n", err.c_str()); std::fclose(f); return 1;
                    }
                } else {
                    if (!eng.ingest_swa_kv(h.layer_idx, (int) h.token_start, cnt, h.dtype, h.kv_layout, pl.data(), pl.size(), err) ||
                        !eng.sync_kv_ingest(err)) {
                        std::fprintf(stderr, "swa ingest: %s\n", err.c_str()); std::fclose(f); return 1;
                    }
                    ++swa_slices;
                }
                ++slices;
            }
        }
        std::fclose(f);
        if (!eng.sync_kv_ingest(err)) { std::fprintf(stderr, "sync: %s\n", err.c_str()); return 1; }
        double df_ms = 0.0;
        if (df_slices > 0 && eng.has_dflash()) {
            const double tdf = now_s();
            if (!eng.finalize_dflash_taps(swa_beg, P - swa_beg, err)) { std::fprintf(stderr, "finalize_dflash_taps: %s\n", err.c_str()); return 1; }
            df_ms = (now_s() - tdf) * 1e3;
        }
        const double ingest_ms = (now_s() - t1) * 1e3;
        const double t2 = now_s();
        if (!eng.prefill(ids.data() + P, tail, P, ing_lg.data(), err)) { std::fprintf(stderr, "tail prefill: %s\n", err.c_str()); return 1; }
        const double tail_ms = (now_s() - t2) * 1e3;

        // Compute KLD(ref || ing) and top-1 match
        float rmax = ref_lg[0], imax = ing_lg[0];
        int rtop = 0, itop = 0;
        for (int i = 1; i < V; ++i) {
            if (ref_lg[i] > rmax) { rmax = ref_lg[i]; rtop = i; }
            if (ing_lg[i] > imax) { imax = ing_lg[i]; itop = i; }
        }
        double rsum = 0, isum = 0;
        for (int i = 0; i < V; ++i) { rsum += std::exp((double) ref_lg[i] - rmax); isum += std::exp((double) ing_lg[i] - imax); }
        double kld = 0, max_abs = 0;
        for (int i = 0; i < V; ++i) {
            const double p = std::exp((double) ref_lg[i] - rmax) / rsum;
            const double q = std::exp((double) ing_lg[i] - imax) / isum;
            if (p > 1e-12) kld += p * std::log(p / std::max(q, 1e-30));
            max_abs = std::max(max_abs, (double) std::fabs(ref_lg[i] - ing_lg[i]));
        }
        std::string df_str;
        if (eng.has_dflash()) {
            int32_t ing_df_cand[15][16]{}; float ing_df_sc[15][16][16]{};
            if (!eng.draft_lattice(itop, N, ing_df_cand, ing_df_sc, err)) {
                std::fprintf(stderr, "ingested dflash: %s\n", err.c_str()); return 1;
            }
            int match15 = 0;
            for (int k = 0; k < 15; ++k) if (ref_df_cand[k][0] == ing_df_cand[k][0]) ++match15;
            char b[96];
            std::snprintf(b, sizeof b, " | dflash_top1=%d/15 (df_inj=%.1f ms)", match15, df_ms);
            df_str = b;
        }
        std::printf("kvcheck N=%d (remote=%d, tail=%d, slices=%d [swa=%d, df=%d]): local=%.0f ms | ingest=%.1f ms + tail=%.0f ms | KLD=%.6f max_abs=%.4f top1=%s (%d vs %d)%s\n",
                    N, P, tail, slices, swa_slices, df_slices, local_ms, ingest_ms, tail_ms, kld, max_abs, rtop == itop ? "MATCH" : "MISMATCH", itop, rtop, df_str.c_str());
        return 0;
    }

    std::fprintf(stderr, "unknown cmd %s\n", cmd.c_str());
    return 2;
}
