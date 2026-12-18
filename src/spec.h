// spec.h - adaptive speculative decoding policy and sampling helpers (host side).
//
// Each round either decodes one token (plain) or drafts nd tokens (DSpark or prompt lookup) and verifies them in one
// forward. The policy keeps decayed per-position acceptance statistics and the measured wall time of plain tokens and
// of rounds per draft length; it picks the nd that maximises expected tokens per second against 1 / t_plain, and
// probes with a short draft every so often while plain decoding wins.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <unordered_map>
#include <vector>

namespace duet {

struct SpecPolicy {
    static constexpr int ND_MAX = 15;   // verify forwards take up to 16 tokens
    // Survival model of draft acceptance: hazard h_k = P(draft k rejected | drafts 1..k-1 accepted), from decayed
    // per-position counts shrunk towards the pooled hazard. Captures both DSpark (roughly geometric) and prompt lookup
    // (long runs that are right until an edit point).
    double risk[ND_MAX + 2] = {}, fail[ND_MAX + 2] = {};
    double t_plain = 0.0;               // EMA seconds per plain token
    double t_round[ND_MAX + 1] = {};    // EMA seconds per round with nd drafts (1..max_nd)
    double draft_cost = 0.35;           // prior: drafting cost in plain-token units (0 for prompt lookup)
    int plain_run = 0;
    int probe_every = 32;               // plain steps between probe rounds; doubles after each probe that does not pay
    bool probing = false;
    int probe_nd = 1;                   // drafts per probe (a 2-token verify costs ~1.6 plain tokens, a 4-token one ~2.5)
    int max_nd = 7;                     // DSpark drafts at most 7; prompt lookup up to ND_MAX

    double prior_r = 7.0, prior_f = 1.0;   // pooled-hazard prior (draws, rejections)
    double decay = 0.9;                 // per-round decay of the acceptance evidence
    double pooled() const {             // pooled hazard with a prior (default optimistic: 1 rejection per 7 drafts)
        double r = prior_r, f = prior_f;
        for (int k = 1; k <= ND_MAX; ++k) { r += risk[k]; f += fail[k]; }
        return f / r;
    }
    double acc() const { return 1.0 - pooled(); }
    // expected tokens per round with nd drafts = 1 + sum_k P(drafts 1..k accepted)
    double expect(int nd) const {
        const double h0 = pooled();
        double surv = 1.0, e = 1.0;
        for (int k = 1; k <= nd; ++k) {
            const double h = (fail[k] + 2.0 * h0) / (risk[k] + 2.0);
            surv *= 1.0 - h;
            e += surv;
        }
        return e;
    }
    double round_time(int nd) const {
        if (t_round[nd] > 0) return t_round[nd];
        const double tp = t_plain > 0 ? t_plain : 0.0123;
        // prior from measurements (verify of nd + 1 tokens ~ (1.4 + 0.27 nd) plain tokens, plus drafting), refined online
        int lo = 0, hi = 0;
        for (int k = nd - 1; k >= 1; --k) if (t_round[k] > 0) { lo = k; break; }
        for (int k = nd + 1; k <= ND_MAX; ++k) if (t_round[k] > 0) { hi = k; break; }
        if (lo && hi) return t_round[lo] + (t_round[hi] - t_round[lo]) * (nd - lo) / (hi - lo);
        if (lo) return t_round[lo] + 0.22 * tp * (nd - lo);
        if (hi) return std::max(tp, t_round[hi] - 0.22 * tp * (hi - nd));
        return tp * (1.4 + draft_cost + 0.27 * nd);
    }
    // 0 = plain decode
    int choose(int limit) {
        limit = std::min(limit, max_nd);
        if (limit < 1) return 0;
        const double tp = t_plain > 0 ? t_plain : 0.0123;
        int best = 0;
        double best_rate = 1.0 / tp * 1.03;   // speculation must beat plain decoding by a margin
        for (int nd = 1; nd <= limit; ++nd) {
            const double r = expect(nd) / round_time(nd);
            if (r > best_rate) { best_rate = r; best = nd; }
        }
        if (best == 0 && ++plain_run >= probe_every) { plain_run = 0; probing = true; return std::min(limit, probe_nd); }   // probe
        if (best) plain_run = 0;
        return best;
    }
    double rate(int nd) const { return expect(nd) / round_time(nd); }
    double plain_rate() const { return 1.0 / (t_plain > 0 ? t_plain : 0.0123); }
    void on_round(int nd, int accepted, double dt) {
        for (int k = 1; k <= ND_MAX; ++k) { risk[k] *= decay; fail[k] *= decay; }
        for (int k = 1; k <= std::min(accepted + 1, nd); ++k) risk[k] += 1.0;
        if (accepted < nd) fail[accepted + 1] += 1.0;
        t_round[nd] = t_round[nd] > 0 ? 0.8 * t_round[nd] + 0.2 * dt : dt;
        if (probing) {   // back off while probes lose against plain decoding
            probing = false;
            const bool paid = (accepted + 1) / dt > plain_rate();
            probe_every = paid ? 32 : std::min(2 * probe_every, 512);
        }
    }
    void on_plain(double dt) {   // EMA; isolated spikes (first launches, host stalls) are clipped
        if (t_plain <= 0) { t_plain = dt; return; }
        t_plain = 0.95 * t_plain + 0.05 * std::min(dt, 1.5 * t_plain);
    }
    // acceptance depends on the content: keep only a fraction of the evidence when a new request starts
    void soften(double f) {
        for (int k = 0; k <= ND_MAX + 1; ++k) { risk[k] *= f; fail[k] *= f; }
        plain_run = 0;
        probe_every = std::max(32, probe_every / 2);
    }
};

inline SpecPolicy lookup_policy() { SpecPolicy p; p.draft_cost = 0.0; p.max_nd = SpecPolicy::ND_MAX; p.probe_nd = 3; return p; }
// prompt-lookup rounds keep separate statistics for short and long matched suffixes: a long match (copying code or a
// quoted passage) is far more reliable than a 4-gram hit in prose
constexpr int LOOKUP_LONG = 12;
inline int lookup_bucket(int match_len) { return match_len >= LOOKUP_LONG ? 1 : 0; }

// Prompt lookup: continuation of the most recent earlier occurrence of the longest suffix of `h` (>= min_match tokens,
// searched within the last max_back positions). h ends with the anchor (the next input token). Returns the number of
// drafted tokens (<= max_draft), 0 when there is no match; *match_len (optional) receives the matched suffix length.
inline int lookup_draft(const std::vector<int32_t>& h, int min_match, int max_draft, int32_t* out, int max_back = 16384,
                        int* match_len = nullptr) {
    const int n = (int) h.size();
    if (n < min_match + 1 || max_draft < 1) return 0;
    int best_j = -1, best_ml = 0;
    const int lo = std::max(min_match - 1, n - 1 - max_back);
    for (int j = n - 2; j >= lo; --j) {
        if (h[j] != h[n - 1]) continue;
        int ml = 1;
        while (ml < 32 && j - ml >= 0 && h[j - ml] == h[n - 1 - ml]) ++ml;
        if (ml >= min_match && ml > best_ml) { best_ml = ml; best_j = j; if (ml >= 32) break; }
    }
    if (match_len) *match_len = best_ml;
    if (best_j < 0) return 0;
    int k = 0;
    // picture placeholders (negative keys) are prompt-only: a draft stops before one
    while (k < max_draft && best_j + 1 + k < n && h[best_j + 1 + k] >= 0) { out[k] = h[best_j + 1 + k]; ++k; }
    return k;
}

// OpenAI presence / frequency penalties: logit -= presence (token generated before) + frequency * (times generated).
// Counts cover the tokens generated in this request (not the prompt), as OpenAI and vLLM count them; a verify round
// adds its accepted drafts while it scores the rows after them.
struct Penalties {
    std::unordered_map<int32_t, int> cnt;
    void add(int32_t t) { if (t >= 0) ++cnt[t]; }
    void sub(int32_t t) { auto it = cnt.find(t); if (it != cnt.end() && --it->second == 0) cnt.erase(it); }
};
struct SampleParams {
    double temperature = 0.6, top_p = 0.95, min_p = 0.0; int top_k = 0; uint64_t seed = 0; bool has_seed = false;
    double steer = 0.0;   // steering scale for the whole request (prompt and generation; engines with a steering file)
    double presence = 0.0, frequency = 0.0;
    Penalties* pen = nullptr;   // the request's generated-token counts (set by the generation loop)
    bool penalized() const { return pen && (presence != 0.0 || frequency != 0.0); }
};
// logits with the penalties applied (the input itself when there is nothing to apply)
inline const float* penalize(const float* logits, int n, const SampleParams& sp) {
    if (!sp.penalized() || sp.pen->cnt.empty()) return logits;
    thread_local std::vector<float> buf;
    buf.assign(logits, logits + n);
    for (const auto& [t, c] : sp.pen->cnt)
        if (t < n) buf[t] -= (float) (sp.presence + sp.frequency * c);
    return buf.data();
}
inline int32_t argmax_pen(const float* logits, int n, const SampleParams& sp) {
    const float* x = penalize(logits, n, sp);
    return (int32_t) (std::max_element(x, x + n) - x);
}

// filtered next-token distribution (temperature, top_k, min_p, top_p), sorted by probability, normalised
inline void filtered_probs(const float* logits, int n, const SampleParams& sp, std::vector<std::pair<int32_t, double>>& out) {
    logits = penalize(logits, n, sp);
    const int k = sp.top_k > 0 ? std::min(sp.top_k, n) : std::min(n, 1024);
    std::vector<int32_t> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(k);
    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    std::vector<double> p(k);
    const double mx = logits[idx[0]];
    double sum = 0;
    for (int i = 0; i < k; ++i) { p[i] = std::exp((logits[idx[i]] - mx) / sp.temperature); sum += p[i]; }
    int keep = k;
    if (sp.min_p > 0) { const double thr = sp.min_p * p[0]; keep = 1; while (keep < k && p[keep] >= thr) ++keep; }
    if (sp.top_p < 1.0) {
        double acc = 0; int kk = 0;
        while (kk < keep) { acc += p[kk] / sum; ++kk; if (acc >= sp.top_p) break; }
        keep = std::max(1, kk);
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    out.clear();
    for (int i = 0; i < keep; ++i) out.emplace_back(idx[i], p[i] / tot);
}
inline int32_t sample_from(const std::vector<std::pair<int32_t, double>>& d, std::mt19937_64& rng, int32_t exclude = -1) {
    double tot = 0;
    for (const auto& x : d) if (x.first != exclude) tot += x.second;
    std::uniform_real_distribution<double> U(0.0, tot);
    double r = U(rng);
    int32_t last = d.empty() ? 0 : d[0].first;
    for (const auto& x : d) {
        if (x.first == exclude) continue;
        last = x.first;
        r -= x.second;
        if (r <= 0) return x.first;
    }
    return last;
}
inline int32_t sample(const float* logits, int n, const SampleParams& sp, std::mt19937_64& rng) {
    if (sp.temperature <= 0.0) return argmax_pen(logits, n, sp);
    std::vector<std::pair<int32_t, double>> d;
    filtered_probs(logits, n, sp, d);
    return sample_from(d, rng);
}

// Speculative acceptance for one verified round. rows[i] = target logits after [anchor, drafts[0..i-1]] (sampling) or
// argmax[i] (greedy). Returns the number of accepted drafts k; out_next = the token that follows them (target sample /
// argmax at row k, conditioned on rejecting drafts[k] when k < nd). Lossless: the emitted sequence has exactly the
// target's (filtered) sampling distribution.
inline int accept_round(int nd, const int32_t* drafts, const int32_t* argmax, const float* rows, int vocab, const SampleParams& sp,
                        std::mt19937_64& rng, int32_t& out_next) {
    // row k follows drafts[0, k): those count for its penalties while the round is scored
    struct Undo { const SampleParams& sp; const int32_t* d; int n = 0; ~Undo() { if (sp.penalized()) for (int i = 0; i < n; ++i) sp.pen->sub(d[i]); } } undo{sp, drafts};
    auto accepted = [&](int k) { if (sp.penalized()) { sp.pen->add(drafts[k]); undo.n = k + 1; } };
    if (sp.temperature <= 0.0) {
        if (!sp.penalized()) {
            int k = 0;
            while (k < nd && drafts[k] == argmax[k]) ++k;
            out_next = argmax[k];
            return k;
        }
        for (int k = 0; k <= nd; ++k) {   // the penalised argmax of each row
            const int32_t a = argmax_pen(rows + (size_t) k * vocab, vocab, sp);
            if (k == nd || drafts[k] != a) { out_next = a; return k; }
            accepted(k);
        }
        return nd;
    }
    std::vector<std::pair<int32_t, double>> d;
    for (int k = 0; k <= nd; ++k) {
        filtered_probs(rows + (size_t) k * vocab, vocab, sp, d);
        if (k == nd) { out_next = sample_from(d, rng); return k; }
        double p = 0;
        for (const auto& x : d) if (x.first == drafts[k]) { p = x.second; break; }
        std::uniform_real_distribution<double> U(0.0, 1.0);
        if (p > 0 && U(rng) < p) { accepted(k); continue; }
        out_next = sample_from(d, rng, drafts[k]);
        return k;
    }
    return nd;
}

// Draft distribution q from candidate logits (descending): the request's temperature, top-k (capped at kmax), min-p
// and top-p applied to the candidates. Sorted by probability, normalised.
inline void draft_probs(const std::vector<std::pair<float, int32_t>>& cand, const SampleParams& sp, int kmax,
                        std::vector<std::pair<int32_t, double>>& out) {
    out.clear();
    if (cand.empty()) return;
    int k = std::min<int>(kmax, (int) cand.size());
    if (sp.top_k > 0) k = std::min(k, sp.top_k);
    std::vector<double> p(k);
    const double mx = cand[0].first;
    double sum = 0;
    for (int i = 0; i < k; ++i) { p[i] = std::exp((cand[i].first - mx) / sp.temperature); sum += p[i]; }
    int keep = k;
    if (sp.min_p > 0) { const double thr = sp.min_p * p[0]; keep = 1; while (keep < k && p[keep] >= thr) ++keep; }
    if (sp.top_p < 1.0) {
        double acc = 0; int kk = 0;
        while (kk < keep) { acc += p[kk] / sum; ++kk; if (acc >= sp.top_p) break; }
        keep = std::max(1, kk);
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    for (int i = 0; i < keep; ++i) out.emplace_back(cand[i].second, p[i] / tot);
}
inline double prob_of(const std::vector<std::pair<int32_t, double>>& d, int32_t t) {
    for (const auto& x : d) if (x.first == t) return x.second;
    return 0.0;
}
// Speculative sampling with sampled drafts: drafts[k] ~ q[k]. Accept with probability min(1, p / q); on rejection the
// next token is drawn from max(0, p - q) normalised. Lossless for any q (the target's filtered distribution p).
inline int accept_round_q(int nd, const int32_t* drafts, const std::vector<std::vector<std::pair<int32_t, double>>>& q,
                          const float* rows, int vocab, const SampleParams& sp, std::mt19937_64& rng, int32_t& out_next) {
    std::vector<std::pair<int32_t, double>> d, r;
    std::uniform_real_distribution<double> U(0.0, 1.0);
    struct Undo { const SampleParams& sp; const int32_t* d; int n = 0; ~Undo() { if (sp.penalized()) for (int i = 0; i < n; ++i) sp.pen->sub(d[i]); } } undo{sp, drafts};
    for (int k = 0; k <= nd; ++k) {
        filtered_probs(rows + (size_t) k * vocab, vocab, sp, d);
        if (k == nd) { out_next = sample_from(d, rng); return k; }
        const double px = prob_of(d, drafts[k]), qx = prob_of(q[k], drafts[k]);
        if (qx > 0 && U(rng) * qx < px) { if (sp.penalized()) { sp.pen->add(drafts[k]); undo.n = k + 1; } continue; }
        r.clear();
        double tot = 0;
        for (const auto& x : d) { const double v = x.second - prob_of(q[k], x.first); if (v > 0) { r.emplace_back(x.first, v); tot += v; } }
        out_next = tot > 0 ? sample_from(r, rng) : sample_from(d, rng);
        return k;
    }
    return nd;
}

}  // namespace duet
