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
    static constexpr int ND_MAX = 63;   // verify forwards take up to 64 tokens (wide prompt lookup)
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
    int max_nd = 7;                     // DSpark drafts at most 7; DFlash-2 up to 15; prompt lookup up to ND_MAX
    bool wide_gemm = false;             // true for prompt lookup: M > 16 uses fast 64x128 prefill GEMM (~0.13*tp/tok)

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
        if (wide_gemm && nd > 15) {
            // M = 17..64 uses 1 tile of 64x128 prefill HFMA2 GEMM (including 101k lm_head):
            // near-constant ~14-15*tp cost (~300-323 ms on 2x P100), so it only beats M=16 (~106 ms) for nd >= ~48.
            int lo = 0, hi = 0;
            for (int k = nd - 1; k >= 16; --k) if (t_round[k] > 0) { lo = k; break; }
            for (int k = nd + 1; k <= ND_MAX; ++k) if (t_round[k] > 0) { hi = k; break; }
            if (lo && hi) return t_round[lo] + (t_round[hi] - t_round[lo]) * (nd - lo) / (hi - lo);
            if (lo) return t_round[lo] + 0.025 * tp * (nd - lo);
            if (hi) return std::max(tp * 13.0, t_round[hi] - 0.025 * tp * (hi - nd));
            return tp * (13.8 + 0.025 * (nd - 15));
        }
        int lo = 0, hi = 0;
        for (int k = nd - 1; k >= 1; --k) if (t_round[k] > 0) { lo = k; break; }
        for (int k = nd + 1; k <= std::min(ND_MAX, 15); ++k) if (t_round[k] > 0) { hi = k; break; }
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

inline SpecPolicy lookup_policy() { SpecPolicy p; p.draft_cost = 0.0; p.max_nd = 15; p.probe_nd = 3; return p; }
// Long verbatim matches (>= 12 tokens: copying/editing code or quoting files) run cleanly for 30-60+ tokens until an
// edit point; give them an optimistic hazard prior + wide 64x128 prefill GEMM verify up to ND_MAX = 63 (M = 64).
inline SpecPolicy lookup_long_policy() {
    SpecPolicy p;
    p.draft_cost = 0.0; p.max_nd = SpecPolicy::ND_MAX; p.probe_nd = 3;
    p.prior_r = 60.0; p.prior_f = 1.0; p.wide_gemm = true;
    return p;
}
// prompt-lookup rounds keep separate statistics for short and long matched suffixes: a long match (copying code or a
// quoted passage) is far more reliable than a 4-gram hit in prose
constexpr int LOOKUP_LONG = 12;
inline int lookup_bucket(int match_len) { return match_len >= LOOKUP_LONG ? 1 : 0; }

// Prompt lookup: continuation of the most recent earlier occurrence of the longest suffix of `h` (>= min_match tokens,
// searched within the last max_back positions). h ends with the anchor (the next input token). Returns the number of
// drafted tokens (<= max_draft), 0 when there is no match; *match_len (optional) receives the matched suffix length.
inline int lookup_draft(const std::vector<int32_t>& h, int min_match, int max_draft, int32_t* out, int max_back = 32768,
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
// Filtered next-token distribution directly from GPU top-K candidates (sorted descending).
// When sp.top_k > 0: 100% exact. When sp.top_k <= 0: exact whenever min_p or top_p cuts off inside cand
// (using the full-vocab partition sum `sum_all`), returning false in the rare tail case so the caller can
// fall back to reading that single logits row from GPU.
inline bool filtered_probs_topk(const std::vector<std::pair<float, int32_t>>& cand, double sum_all,
                                const SampleParams& sp, std::vector<std::pair<int32_t, double>>& out) {
    out.clear();
    if (cand.empty()) return true;
    const int k = (sp.top_k > 0) ? std::min<int>(sp.top_k, (int) cand.size()) : (int) cand.size();
    std::vector<double> p(k);
    const double mx = cand[0].first;
    double sum_k = 0.0;
    for (int i = 0; i < k; ++i) { p[i] = std::exp((cand[i].first - mx) / sp.temperature); sum_k += p[i]; }
    double denom = sum_k;
    if (sp.top_k <= 0) {
        if (sum_all > denom) denom = sum_all;
        const bool minp_cut = (sp.min_p > 0.0) && (p[k - 1] < sp.min_p * p[0]);
        const bool topp_cut = (sp.top_p < 1.0) && (sum_k >= sp.top_p * denom);
        if (!minp_cut && !topp_cut) return false;
    }
    int keep = k;
    if (sp.min_p > 0.0) { const double thr = sp.min_p * p[0]; keep = 1; while (keep < k && p[keep] >= thr) ++keep; }
    if (sp.top_p < 1.0) {
        double acc = 0.0; int kk = 0;
        while (kk < keep) { acc += p[kk] / denom; ++kk; if (acc >= sp.top_p) break; }
        keep = std::max(1, kk);
    }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    for (int i = 0; i < keep; ++i) out.emplace_back(cand[i].second, p[i] / tot);
    return true;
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

// ---------------------------------------------------------------- Coupled Gumbel-Max Speculative Sampling
// Shared Gumbel(0, 1) noise keyed by (key, output_step, token_id):
//   target draw: argmax_{t in kept(p)} (log p(t) + g(key, step, t))  ~  exact p(t) (Gumbel-Max Theorem)
//   draft rank : sort candidates by log q(t) + g(key, step, t) descending
// Achieves near-maximal coupling between q and p (higher acceptance than independent sampling at T > 0),
// makes seeded generation invariant to speculation, and lets the draft tree branch specifically on close Gumbel races.
inline uint64_t gumbel_mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
inline double gumbel_noise(uint64_t key, uint64_t step, int32_t token) {
    const uint64_t h = gumbel_mix64(key ^ gumbel_mix64(step * 0x9e3779b97f4a7c15ull ^ (uint64_t) (uint32_t) token));
    // 53-bit uniform strictly in (0, 1) so -log(-log(u)) is always finite
    const double u = ((double) (h >> 11) + 0.5) * 0x1p-53;
    return -std::log(-std::log(u));
}
inline int32_t sample_gumbel(const std::vector<std::pair<int32_t, double>>& d, uint64_t key, uint64_t step) {
    int32_t best_id = d.empty() ? 0 : d[0].first;
    double best_sc = -1e300;
    for (const auto& x : d) {
        if (!(x.second > 0.0)) continue;
        const double sc = std::log(x.second) + gumbel_noise(key, step, x.first);
        if (sc > best_sc) { best_sc = sc; best_id = x.first; }
    }
    return best_id;
}
inline int32_t sample_gumbel_logits(const float* logits, int n, const SampleParams& sp, uint64_t key, uint64_t step) {
    if (sp.temperature <= 0.0) return argmax_pen(logits, n, sp);
    std::vector<std::pair<int32_t, double>> d;
    filtered_probs(logits, n, sp, d);
    return sample_gumbel(d, key, step);
}

// ---------------------------------------------------------------- Lossless DFlash-2 SpecInfer Tree Verification
// Builds an adaptive up-to-16-node draft tree from DFlash-2's 15x16x16 selector lattice using sampling WITHOUT
// replacement from q_u, then verifies with exact SpecInfer multi-child sequential rejection sampling.
// Lossless: because the decision to add child r to node u depends ONLY on already-sampled nodes (never peeking at t_r),
// conditional on the tree prior to drawing t_r, t_r ~ q^{(r)}_u identically, so P(emitted x) === p(x) exactly!
struct DraftTree {
    static constexpr int MAX_NODES = 16;
    int n = 0;
    int32_t toks[MAX_NODES] = {};
    int parent[MAX_NODES] = {};
    int depth[MAX_NODES] = {};
    uint16_t mask[MAX_NODES] = {};
    int pred_slot[MAX_NODES] = {};
    double reach[MAX_NODES] = {};
    std::vector<int> children[MAX_NODES];
    std::vector<std::pair<int32_t, double>> q[MAX_NODES];
    std::vector<int> q_slot[MAX_NODES];
    std::vector<double> g_win[MAX_NODES];   // coupled Gumbel-max per-candidate win-probability estimate
    uint32_t used_mask[MAX_NODES] = {};
    double rem_mass[MAX_NODES] = {};
};

inline void build_dflash_tree(int32_t anchor, const int32_t cand[15][16], const float scores[15][16][16],
                              const SampleParams& sp, int max_nodes, int max_depth, double alpha,
                              std::mt19937_64& rng, DraftTree& tr) {
    max_nodes = std::max(1, std::min(max_nodes, DraftTree::MAX_NODES));
    max_depth = std::max(0, std::min(max_depth, 15));
    alpha = std::max(0.25, std::min(0.90, alpha));

    auto init_node_q = [&](int u) {
        tr.q[u].clear();
        tr.q_slot[u].clear();
        tr.used_mask[u] = 0;
        tr.rem_mass[u] = 0.0;
        const int d = tr.depth[u];
        if (d >= max_depth) return;
        struct Item { float s; int32_t id; int slot; };
        Item items[16];
        for (int c = 0; c < 16; ++c) items[c] = {scores[d][tr.pred_slot[u]][c], cand[d][c], c};
        std::sort(items, items + 16, [](const Item& a, const Item& b) { return a.s > b.s; });
        // Deduplicate token IDs while preserving highest score
        Item uniq[16];
        int nu = 0;
        for (int i = 0; i < 16; ++i) {
            bool dup = false;
            for (int j = 0; j < nu; ++j) if (uniq[j].id == items[i].id) { dup = true; break; }
            if (!dup) uniq[nu++] = items[i];
        }
        int k = nu;
        if (sp.top_k > 0) k = std::min(k, sp.top_k);
        if (k <= 0) return;
        double p[16];
        const double mx = uniq[0].s;
        const double inv_t = sp.temperature > 0.0 ? (1.0 / sp.temperature) : 1.0;
        double sum = 0.0;
        for (int i = 0; i < k; ++i) { p[i] = std::exp((uniq[i].s - mx) * inv_t); sum += p[i]; }
        int keep = k;
        if (sp.min_p > 0.0) { const double thr = sp.min_p * p[0]; keep = 1; while (keep < k && p[keep] >= thr) ++keep; }
        if (sp.top_p < 1.0) {
            double acc = 0.0; int kk = 0;
            while (kk < keep) { acc += p[kk] / sum; ++kk; if (acc >= sp.top_p) break; }
            keep = std::max(1, kk);
        }
        double tot = 0.0;
        for (int i = 0; i < keep; ++i) tot += p[i];
        tr.q[u].reserve(keep);
        tr.q_slot[u].reserve(keep);
        for (int i = 0; i < keep; ++i) {
            tr.q[u].emplace_back(uniq[i].id, p[i] / tot);
            tr.q_slot[u].push_back(uniq[i].slot);
        }
        tr.rem_mass[u] = 1.0;
    };

    tr.n = 1;
    tr.toks[0] = anchor;
    tr.parent[0] = -1;
    tr.depth[0] = 0;
    tr.mask[0] = 1u;
    tr.pred_slot[0] = 0;
    tr.reach[0] = 1.0;
    tr.children[0].clear();
    init_node_q(0);

    while (tr.n < max_nodes) {
        int best_u = -1;
        double best_sc = -1.0;
        for (int u = 0; u < tr.n; ++u) {
            if (tr.depth[u] >= max_depth || tr.q[u].empty() || tr.rem_mass[u] <= 1e-6) continue;
            const int r = (int) tr.children[u].size();
            if (r >= (int) tr.q[u].size()) continue;
            const double p0 = tr.q[u][0].second;
            const double est0 = std::max(0.25, std::min(0.95, alpha * (0.55 + 0.65 * p0)));
            double sc = -1.0;
            if (r == 0) {
                sc = tr.reach[u] * est0;
            } else if (tr.depth[u] < 3 && r < 3 && tr.rem_mass[u] >= 0.12) {
                sc = tr.reach[u] * (1.0 - est0) * tr.rem_mass[u] * (r == 1 ? 1.0 : 0.5);
            }
            if (sc > best_sc) { best_sc = sc; best_u = u; }
        }
        if (best_u < 0 || (tr.n > 1 && best_sc < 0.03)) break;
        double tot = 0.0;
        for (size_t i = 0; i < tr.q[best_u].size(); ++i)
            if (!((tr.used_mask[best_u] >> i) & 1u)) tot += tr.q[best_u][i].second;
        if (tot <= 1e-12) { tr.rem_mass[best_u] = 0.0; continue; }
        std::uniform_real_distribution<double> U(0.0, tot);
        double rv = U(rng);
        int pick = -1;
        for (size_t i = 0; i < tr.q[best_u].size(); ++i) {
            if ((tr.used_mask[best_u] >> i) & 1u) continue;
            pick = (int) i;
            rv -= tr.q[best_u][i].second;
            if (rv <= 0.0) break;
        }
        if (pick < 0) { tr.rem_mass[best_u] = 0.0; continue; }
        tr.used_mask[best_u] |= (1u << pick);
        tr.rem_mass[best_u] = std::max(0.0, tot - tr.q[best_u][pick].second);
        const int v = tr.n++;
        tr.toks[v] = tr.q[best_u][pick].first;
        tr.parent[v] = best_u;
        tr.depth[v] = tr.depth[best_u] + 1;
        tr.mask[v] = (uint16_t) (tr.mask[best_u] | (1u << v));
        tr.pred_slot[v] = tr.q_slot[best_u][pick];
        tr.reach[v] = best_sc;
        tr.children[v].clear();
        tr.children[best_u].push_back(v);
        init_node_q(v);
    }
}

// Lossless multi-child sequential rejection sampling at tree node `u` given target distribution `p`.
// Returns the accepted child node index (>= 0), or -1 if all children rejected (setting `out_next` from residual).
inline int accept_tree_node(const DraftTree& tr, int u, const std::vector<std::pair<int32_t, double>>& p,
                            std::mt19937_64& rng, int32_t& out_next, int& first_trials, int& first_accepts) {
    const auto& ch = tr.children[u];
    if (ch.empty()) {
        out_next = sample_from(p, rng);
        return -1;
    }
    std::vector<std::pair<int32_t, double>> p_rem = p, next_rem;
    std::uniform_real_distribution<double> U(0.0, 1.0);
    uint32_t excl = 0;
    const auto& qu = tr.q[u];
    for (size_t r = 0; r < ch.size(); ++r) {
        const int c = ch[r];
        const int32_t tok = tr.toks[c];
        double q_tot = 0.0, q_raw = 0.0;
        int idx_r = -1;
        for (size_t i = 0; i < qu.size(); ++i) {
            if ((excl >> i) & 1u) continue;
            q_tot += qu[i].second;
            if (qu[i].first == tok) { q_raw = qu[i].second; idx_r = (int) i; }
        }
        const double qx = (q_tot > 0.0) ? (q_raw / q_tot) : 0.0;
        const double px = prob_of(p_rem, tok);
        if (r == 0) ++first_trials;
        if (qx > 0.0 && U(rng) * qx < px) {
            if (r == 0) ++first_accepts;
            return c;
        }
        next_rem.clear();
        double rtot = 0.0;
        for (const auto& x : p_rem) {
            double qv = 0.0;
            if (q_tot > 0.0) {
                for (size_t i = 0; i < qu.size(); ++i) {
                    if (!((excl >> i) & 1u) && qu[i].first == x.first) { qv = qu[i].second / q_tot; break; }
                }
            }
            const double v = x.second - qv;
            if (v > 0.0) { next_rem.emplace_back(x.first, v); rtot += v; }
        }
        if (rtot > 0.0) {
            for (auto& x : next_rem) x.second /= rtot;
            p_rem.swap(next_rem);
        }
        if (idx_r >= 0) excl |= (1u << idx_r);
    }
    out_next = sample_from(p_rem, rng);
    return -1;
}

// Coupled Gumbel-Max Draft Tree Builder: orders each node's candidates by (log q_u(c) + gumbel_noise(key, base_step + depth, c))
// and expands best-first by estimated coupled win probability (grows deep on clear Gumbel winners, branches on close races).
// 100% lossless because verification checks child == argmax(log p + g(key, step, c))!
inline void build_dflash_tree_gumbel(int32_t anchor, const int32_t cand[15][16], const float scores[15][16][16],
                                     const SampleParams& sp, int max_nodes, int max_depth, double alpha,
                                     uint64_t gkey, uint64_t base_step, DraftTree& tr) {
    max_nodes = std::max(1, std::min(max_nodes, DraftTree::MAX_NODES));
    max_depth = std::max(0, std::min(max_depth, 15));
    alpha = std::max(0.25, std::min(0.95, alpha));

    auto init_node_gumbel = [&](int u) {
        tr.q[u].clear();
        tr.q_slot[u].clear();
        tr.g_win[u].clear();
        tr.used_mask[u] = 0;
        const int d = tr.depth[u];
        if (d >= max_depth) return;
        struct Item { float s; int32_t id; int slot; double gs; };
        Item items[16];
        for (int c = 0; c < 16; ++c) items[c] = {scores[d][tr.pred_slot[u]][c], cand[d][c], c, 0.0};
        std::sort(items, items + 16, [](const Item& a, const Item& b) { return a.s > b.s; });
        Item uniq[16];
        int nu = 0;
        for (int i = 0; i < 16; ++i) {
            bool dup = false;
            for (int j = 0; j < nu; ++j) if (uniq[j].id == items[i].id) { dup = true; break; }
            if (!dup) uniq[nu++] = items[i];
        }
        int k = nu;
        if (sp.top_k > 0) k = std::min(k, sp.top_k);
        if (k <= 0) return;
        double p[16];
        const double mx = uniq[0].s;
        const double inv_t = sp.temperature > 0.0 ? (1.0 / sp.temperature) : 1.0;
        double sum = 0.0;
        for (int i = 0; i < k; ++i) { p[i] = std::exp((uniq[i].s - mx) * inv_t); sum += p[i]; }
        int keep = k;
        if (sp.min_p > 0.0) { const double thr = sp.min_p * p[0]; keep = 1; while (keep < k && p[keep] >= thr) ++keep; }
        if (sp.top_p < 1.0) {
            double acc = 0.0; int kk = 0;
            while (kk < keep) { acc += p[kk] / sum; ++kk; if (acc >= sp.top_p) break; }
            keep = std::max(1, kk);
        }
        double tot = 0.0;
        for (int i = 0; i < keep; ++i) tot += p[i];
        const uint64_t step_u = base_step + (uint64_t) d;
        for (int i = 0; i < keep; ++i) {
            const double prob = p[i] / tot;
            uniq[i].gs = std::log(std::max(prob, 1e-30)) + gumbel_noise(gkey, step_u, uniq[i].id);
            p[i] = prob;
        }
        // Order by descending coupled Gumbel score
        int ord[16];
        for (int i = 0; i < keep; ++i) ord[i] = i;
        std::sort(ord, ord + keep, [&](int a, int b) { return uniq[a].gs > uniq[b].gs; });
        // Estimate per-candidate win probability under log-prob mismatch sigma ~ 1.25
        constexpr double tau = 1.25;
        const double gs0 = uniq[ord[0]].gs;
        double wsum = 0.0;
        double wtmp[16];
        for (int i = 0; i < keep; ++i) {
            wtmp[i] = std::exp((uniq[ord[i]].gs - gs0) / tau);
            wsum += wtmp[i];
        }
        tr.q[u].reserve(keep);
        tr.q_slot[u].reserve(keep);
        tr.g_win[u].reserve(keep);
        for (int i = 0; i < keep; ++i) {
            const int oi = ord[i];
            tr.q[u].emplace_back(uniq[oi].id, p[oi]);
            tr.q_slot[u].push_back(uniq[oi].slot);
            // Calibrate win mass with empirical step_acc so deep chains vs branches balance accurately
            const double wi = wtmp[i] / wsum;
            tr.g_win[u].push_back(i == 0 ? std::min(0.96, wi * (0.45 + 0.65 * alpha)) : wi * alpha);
        }
    };

    tr.n = 1;
    tr.toks[0] = anchor;
    tr.parent[0] = -1;
    tr.depth[0] = 0;
    tr.mask[0] = 1u;
    tr.pred_slot[0] = 0;
    tr.reach[0] = 1.0;
    tr.children[0].clear();
    init_node_gumbel(0);

    while (tr.n < max_nodes) {
        int best_u = -1;
        double best_sc = -1.0;
        for (int u = 0; u < tr.n; ++u) {
            const int r = (int) tr.children[u].size();
            if (tr.depth[u] >= max_depth || r >= (int) tr.q[u].size()) continue;
            if (r >= 4) continue;   // cap branching per node at 4
            const double sc = tr.reach[u] * tr.g_win[u][r];
            if (sc > best_sc) { best_sc = sc; best_u = u; }
        }
        if (best_u < 0 || (tr.n > 1 && best_sc < 0.02)) break;
        const int r = (int) tr.children[best_u].size();
        const int v = tr.n++;
        tr.toks[v] = tr.q[best_u][r].first;
        tr.parent[v] = best_u;
        tr.depth[v] = tr.depth[best_u] + 1;
        tr.mask[v] = (uint16_t) (tr.mask[best_u] | (1u << v));
        tr.pred_slot[v] = tr.q_slot[best_u][r];
        tr.reach[v] = best_sc;
        tr.children[v].clear();
        tr.children[best_u].push_back(v);
        init_node_gumbel(v);
    }
}

// Lossless Coupled Gumbel-Max verification at tree node `u`: draws the exact target token t* = argmax(log p + g),
// accepts whichever child equals t* (if any), else emits t*.
inline int accept_tree_node_gumbel(const DraftTree& tr, int u, const std::vector<std::pair<int32_t, double>>& p,
                                   uint64_t gkey, uint64_t base_step, int32_t& out_next,
                                   int& first_trials, int& first_accepts) {
    const int32_t t_star = sample_gumbel(p, gkey, base_step + (uint64_t) tr.depth[u]);
    const auto& ch = tr.children[u];
    if (!ch.empty()) ++first_trials;
    for (size_t r = 0; r < ch.size(); ++r) {
        const int c = ch[r];
        if (tr.toks[c] == t_star) {
            if (r == 0) ++first_accepts;
            return c;
        }
    }
    out_next = t_star;
    return -1;
}

// Adaptive budget selector for DFlash-2 tree speculation over 4 graph-warmed budgets: {3, 7, 11, 15} (M = 4, 8, 12, 16).
// Uses counterfactual prefix acceptance from each round (nodes are added best-first!) to track all smaller budgets!
struct TreeSpecPolicy {
    static constexpr int NB = 4;
    static constexpr int BUDGETS[NB] = {3, 7, 11, 15};
    static constexpr double PRIOR_TOK[NB] = {2.4, 3.8, 4.7, 5.4};
    double ema_tok[NB] = {2.4, 3.8, 4.7, 5.4};
    double ema_dt[NB] = {};
    double step_acc = 0.65;
    double t_plain = 0.0;
    int plain_run = 0;
    int probe_every = 32;
    bool probing = false;

    double plain_rate() const { return 1.0 / (t_plain > 0.0 ? t_plain : 0.022); }
    double round_time(int b) const {
        if (ema_dt[b] > 0.0) return ema_dt[b];
        const double tp = t_plain > 0.0 ? t_plain : 0.022;
        return tp * (2.0 + 0.16 * BUDGETS[b]);
    }
    double rate(int b) const { return ema_tok[b] / round_time(b); }
    int choose(int limit, double* out_rate = nullptr) {
        if (limit < BUDGETS[0]) {
            if (out_rate) *out_rate = plain_rate();
            return 0;
        }
        int best_b = -1;
        double best_r = plain_rate() * 1.03;
        for (int b = 0; b < NB; ++b) {
            if (BUDGETS[b] > limit) break;
            const double r = rate(b);
            if (r > best_r) { best_r = r; best_b = b; }
        }
        if (best_b >= 0) {
            plain_run = 0;
            if (out_rate) *out_rate = best_r;
            return BUDGETS[best_b];
        }
        if (++plain_run >= probe_every) {
            plain_run = 0;
            probing = true;
            const int pnd = (limit >= BUDGETS[1]) ? BUDGETS[1] : BUDGETS[0];
            if (out_rate) *out_rate = plain_rate();
            return pnd;
        }
        if (out_rate) *out_rate = plain_rate();
        return 0;
    }
    void on_round(int budget_nd, const int* accept_slots, int n_nodes, int first_trials, int first_accepts, double dt) {
        if (first_trials > 0) {
            const double obs = (double) first_accepts / (double) first_trials;
            step_acc = 0.90 * step_acc + 0.10 * obs;
        }
        int bi = NB - 1;
        for (int b = 0; b < NB; ++b) if (BUDGETS[b] == budget_nd) { bi = b; break; }
        ema_dt[bi] = ema_dt[bi] > 0.0 ? 0.8 * ema_dt[bi] + 0.2 * dt : dt;
        // Counterfactual prefix update for all budgets <= budget_nd (nodes are added best-first!)
        for (int b = 0; b < NB; ++b) {
            if (BUDGETS[b] > budget_nd) break;
            int cnt = 1;
            for (int j = 1; j < n_nodes; ++j) if (accept_slots[j] <= BUDGETS[b]) ++cnt;
            ema_tok[b] = 0.85 * ema_tok[b] + 0.15 * (double) cnt;
        }
        if (probing) {
            probing = false;
            const bool paid = (double) n_nodes / dt > plain_rate();
            probe_every = paid ? 32 : std::min(2 * probe_every, 512);
        }
    }
    void on_plain(double dt) {
        if (t_plain <= 0.0) { t_plain = dt; return; }
        t_plain = 0.95 * t_plain + 0.05 * std::min(dt, 1.5 * t_plain);
    }
    void soften(double f) {
        for (int b = 0; b < NB; ++b) ema_tok[b] = f * ema_tok[b] + (1.0 - f) * PRIOR_TOK[b];
        plain_run = 0;
        probe_every = std::max(32, probe_every / 2);
    }
};

}  // namespace duet
