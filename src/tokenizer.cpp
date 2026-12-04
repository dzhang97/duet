// tokenizer.cpp - see tokenizer.h
#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

#include "unicode_tables.h"

namespace duet {

namespace {

// ---------------------------------------------------------------- GGUF metadata (tokenizer keys only)
struct Reader {
    FILE* f;
    bool ok = true;
    template <class T> T rd() { T v{}; if (std::fread(&v, sizeof(T), 1, f) != 1) ok = false; return v; }
    std::string str() {
        const uint64_t n = rd<uint64_t>();
        if (!ok || n > (1ull << 31)) { ok = false; return {}; }
        std::string s(n, '\0');
        if (n && std::fread(&s[0], 1, n, f) != n) ok = false;
        return s;
    }
};
size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}
void skip_value(Reader& r, uint32_t t) {
    if (t == 8) { r.str(); return; }
    if (t == 9) {
        const uint32_t et = r.rd<uint32_t>();
        const uint64_t n = r.rd<uint64_t>();
        if (et == 8) { for (uint64_t i = 0; i < n && r.ok; ++i) r.str(); return; }
        if (et == 9) { r.ok = false; return; }
        std::fseek(r.f, (long) (scalar_size(et) * n), SEEK_CUR);
        return;
    }
    std::fseek(r.f, (long) scalar_size(t), SEEK_CUR);
}
int64_t read_int(Reader& r, uint32_t t) {
    switch (t) {
        case 0: return r.rd<uint8_t>();
        case 1: return r.rd<int8_t>();
        case 2: return r.rd<uint16_t>();
        case 3: return r.rd<int16_t>();
        case 4: return r.rd<uint32_t>();
        case 5: return r.rd<int32_t>();
        case 10: return (int64_t) r.rd<uint64_t>();
        case 11: return r.rd<int64_t>();
        default: skip_value(r, t); return -1;
    }
}

// ---------------------------------------------------------------- unicode
uint8_t cp_flags(uint32_t cp) {
    int lo = 0, hi = uni::kNumRanges - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (uni::kRanges[mid].start <= cp) lo = mid; else hi = mid - 1;
    }
    return uni::kRanges[lo].flags;
}
struct CP { uint32_t cp; uint32_t off; uint8_t len; uint8_t fl; };
std::vector<CP> decode_utf8(const std::string& s) {
    std::vector<CP> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c = (uint8_t) s[i];
        uint32_t cp = 0; int n = 1;
        if (c < 0x80) cp = c;
        else if ((c >> 5) == 6 && i + 1 < s.size()) { cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F); n = 2; }
        else if ((c >> 4) == 14 && i + 2 < s.size()) { cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); n = 3; }
        else if ((c >> 3) == 30 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F); n = 4;
        } else cp = 0xFFFD;  // invalid byte: one code point with no category
        bool valid = true;
        for (int k = 1; k < n; ++k) if (((uint8_t) s[i + k] >> 6) != 2) valid = false;
        if (!valid) { cp = 0xFFFD; n = 1; }
        out.push_back(CP{cp, (uint32_t) i, (uint8_t) n, cp == 0xFFFD && c >= 0x80 ? (uint8_t) 0 : cp_flags(cp)});
        i += n;
    }
    return out;
}
void append_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) s += (char) cp;
    else if (cp < 0x800) { s += (char) (0xC0 | (cp >> 6)); s += (char) (0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { s += (char) (0xE0 | (cp >> 12)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
    else { s += (char) (0xF0 | (cp >> 18)); s += (char) (0x80 | ((cp >> 12) & 0x3F)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
}

}  // namespace

// ---------------------------------------------------------------- load
bool Tokenizer::load_gguf(const std::string& path, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    Reader r{f};
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(f); err = "not a GGUF file: " + path; return false; }
    r.rd<uint32_t>();                 // version
    r.rd<uint64_t>();                 // n_tensors
    const uint64_t nkv = r.rd<uint64_t>();
    std::vector<std::string> merges;
    std::string model, pre;
    for (uint64_t i = 0; i < nkv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.rd<uint32_t>();
        if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
            const uint32_t et = r.rd<uint32_t>();
            const uint64_t n = r.rd<uint64_t>();
            if (t != 9 || et != 8) { err = key + ": unexpected type"; std::fclose(f); return false; }
            auto& dst = key == "tokenizer.ggml.tokens" ? tokens_ : merges;
            dst.resize(n);
            for (uint64_t k = 0; k < n && r.ok; ++k) dst[k] = r.str();
        } else if (key == "tokenizer.ggml.token_type") {
            const uint32_t et = r.rd<uint32_t>();
            const uint64_t n = r.rd<uint64_t>();
            types_.resize(n);
            for (uint64_t k = 0; k < n && r.ok; ++k) types_[k] = (int32_t) read_int(r, et);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            eos_ = (int32_t) read_int(r, t);
        } else if (key == "tokenizer.ggml.bos_token_id") {
            bos_ = (int32_t) read_int(r, t);
        } else if (key == "tokenizer.ggml.add_bos_token" && t == 7) {
            add_bos_ = r.rd<uint8_t>() != 0;
        } else if (key == "tokenizer.ggml.model" && t == 8) {
            model = r.str();
        } else if (key == "tokenizer.ggml.pre" && t == 8) {
            pre = r.str();
        } else if (key == "tokenizer.chat_template" && t == 8) {
            chat_template_ = r.str();
        } else {
            skip_value(r, t);
        }
    }
    std::fclose(f);
    if (!r.ok) { err = "truncated GGUF metadata in " + path; return false; }
    if (model != "gpt2") { err = "unsupported tokenizer model '" + model + "' (need byte-level BPE)"; return false; }
    if (tokens_.empty() || types_.size() != tokens_.size()) { err = "tokenizer vocabulary missing"; return false; }
    // qwen4: the Qwen3.5 pre-tokenizer, whole-word vocabulary hits before merges (llama.cpp ignore_merges)
    ignore_merges_ = pre == "inkling2" || pre == "llama3" || pre == "llama-bpe" || pre == "qwen4";
    if (pre == "qwen35" || pre == "qwen4") pre_ = Pre::QWEN35;
    else if (pre != "inkling2" && pre != "o200k" && pre != "gpt-4o" && !pre.empty()) {
        err = "unsupported pre-tokenizer '" + pre + "'"; return false;
    }
    // GPT-2 byte <-> unicode mapping
    byte_to_str_.assign(256, std::string());
    {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<bool> have(256, false);
        for (int b : bs) have[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = have[b] ? (uint32_t) b : 256u + (uint32_t) extra++;
            std::string s; append_utf8(s, cp);
            byte_to_str_[b] = s;
            str_to_byte_[s] = (uint8_t) b;
        }
    }
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (types_[i] == 3 || types_[i] == 4) specials_[tokens_[i]] = (int32_t) i;
        else vocab_.emplace(tokens_[i], (int32_t) i);
    }
    merge_rank_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        const auto sp = merges[i].find(' ');
        if (sp == std::string::npos) continue;
        merge_rank_.emplace(merges[i].substr(0, sp) + '\x01' + merges[i].substr(sp + 1), (int32_t) i);
    }
    return true;
}

int32_t Tokenizer::special(const std::string& name) const {
    auto it = specials_.find(name);
    return it == specials_.end() ? -1 : it->second;
}

// ---------------------------------------------------------------- pre-tokenizer (GPT-4o pattern, alternatives in order):
//  A [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  B [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  C \p{N}{1,3}     D  ?[^\s\p{L}\p{N}]+[\r\n/]*     E \s*[\r\n]+     F \s+(?!\S)     G \s+
std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    if (pre_ == Pre::QWEN35) return pretokenize_qwen35(text);
    const std::vector<CP> c = decode_utf8(text);
    const int n = (int) c.size();
    auto fl = [&](int i) -> uint8_t { return i < n ? c[i].fl : 0; };
    auto is_nl = [&](int i) { return i < n && (c[i].cp == '\r' || c[i].cp == '\n'); };
    auto prefix_ok = [&](int i) { return i < n && !is_nl(i) && !(fl(i) & (uni::L | uni::N)); };
    auto contraction = [&](int i) -> int {   // length of (?i:'s|'t|'re|'ve|'m|'ll|'d) at i, 0 if none
        if (i >= n || c[i].cp != '\'') return 0;
        auto lc = [&](int k) -> uint32_t { return k < n && c[k].cp < 128 ? (uint32_t) std::tolower((int) c[k].cp) : 0u; };
        const uint32_t a = lc(i + 1), b = lc(i + 2);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        return 0;
    };
    // A from position i (no prefix handling): returns end or -1
    auto matchA = [&](int i) -> int {
        int j = i;
        while (j < n && (fl(j) & uni::UP)) ++j;           // X* greedy
        for (int k = j; k >= i; --k) {                     // backtrack X*
            int m = k;
            while (m < n && (fl(m) & uni::LO)) ++m;        // Y+ greedy
            if (m > k) return m + contraction(m);
        }
        return -1;
    };
    auto matchB = [&](int i) -> int {
        int j = i;
        while (j < n && (fl(j) & uni::UP)) ++j;            // X+
        if (j == i) return -1;
        while (j < n && (fl(j) & uni::LO)) ++j;            // Y*
        return j + contraction(j);
    };
    std::vector<std::string> out;
    int p = 0;
    while (p < n) {
        int end = -1;
        // A, B (each: with the optional prefix first, then without)
        for (int alt = 0; alt < 2 && end < 0; ++alt) {
            auto m = [&](int i) { return alt == 0 ? matchA(i) : matchB(i); };
            if (prefix_ok(p)) end = m(p + 1);
            if (end < 0) end = m(p);
        }
        // C
        if (end < 0 && (fl(p) & uni::N)) { end = p; while (end < n && end - p < 3 && (fl(end) & uni::N)) ++end; }
        // D
        if (end < 0) {
            int i = p;
            if (c[i].cp == ' ') ++i;
            int j = i;
            while (j < n && !(fl(j) & (uni::WS | uni::L | uni::N))) ++j;
            if (j > i) { while (j < n && (is_nl(j) || c[j].cp == '/')) ++j; end = j; }
        }
        // E, F, G (whitespace runs)
        if (end < 0 && (fl(p) & uni::WS)) {
            int q = p;
            while (q < n && (fl(q) & uni::WS)) ++q;
            int last_nl = -1;
            for (int i = p; i < q; ++i) if (is_nl(i)) last_nl = i;
            if (last_nl >= 0) end = last_nl + 1;                       // E
            else if (q == n) end = q;                                  // F (end of text)
            else if (q - p >= 2) end = q - 1;                          // F (leave one space before \S)
            else end = q;                                              // G
        }
        if (end < 0) end = p + 1;   // unreachable for valid categories; keep progress
        const uint32_t b0 = c[p].off, b1 = end < n ? c[end].off : (uint32_t) text.size();
        out.emplace_back(text.substr(b0, b1 - b0));
        p = end;
    }
    return out;
}

// Qwen3.5+ pattern, alternatives in order:
//  A (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])   B [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+   C \p{N}
//  D  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*   E \s*[\r\n]+   F \s+(?!\S)   G \s+
std::vector<std::string> Tokenizer::pretokenize_qwen35(const std::string& text) const {
    const std::vector<CP> c = decode_utf8(text);
    const int n = (int) c.size();
    auto fl = [&](int i) -> uint8_t { return i < n ? c[i].fl : 0; };
    auto is_nl = [&](int i) { return i < n && (c[i].cp == '\r' || c[i].cp == '\n'); };
    auto lm = [&](int i) { return (fl(i) & (uni::L | uni::M)) != 0; };
    std::vector<std::string> out;
    int p = 0;
    while (p < n) {
        int end = -1;
        // A
        if (c[p].cp == '\'') {
            auto lc = [&](int k) -> uint32_t { return k < n && c[k].cp < 128 ? (uint32_t) std::tolower((int) c[k].cp) : 0u; };
            const uint32_t a = lc(p + 1), b = lc(p + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') end = p + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) end = p + 3;
        }
        // B: with the optional prefix first, then without
        if (end < 0 && !is_nl(p) && !(fl(p) & (uni::L | uni::N)) && lm(p + 1)) {
            int j = p + 1; while (j < n && lm(j)) ++j; end = j;
        }
        if (end < 0 && lm(p)) { int j = p; while (j < n && lm(j)) ++j; end = j; }
        // C
        if (end < 0 && (fl(p) & uni::N)) end = p + 1;
        // D
        if (end < 0) {
            int i = p;
            if (c[i].cp == ' ') ++i;
            int j = i;
            while (j < n && !(fl(j) & (uni::WS | uni::L | uni::M | uni::N))) ++j;
            if (j > i) { while (j < n && is_nl(j)) ++j; end = j; }
        }
        // E, F, G
        if (end < 0 && (fl(p) & uni::WS)) {
            int q = p;
            while (q < n && (fl(q) & uni::WS)) ++q;
            int last_nl = -1;
            for (int i = p; i < q; ++i) if (is_nl(i)) last_nl = i;
            if (last_nl >= 0) end = last_nl + 1;
            else if (q == n) end = q;
            else if (q - p >= 2) end = q - 1;
            else end = q;
        }
        if (end < 0) end = p + 1;
        const uint32_t b0 = c[p].off, b1 = end < n ? c[end].off : (uint32_t) text.size();
        out.emplace_back(text.substr(b0, b1 - b0));
        p = end;
    }
    return out;
}

// ---------------------------------------------------------------- BPE
void Tokenizer::bpe(const std::string& mapped, std::vector<int32_t>& out) const {
    if (ignore_merges_) {
        auto it = vocab_.find(mapped);
        if (it != vocab_.end()) { out.push_back(it->second); return; }
    }
    auto cit = cache_.find(mapped);
    if (cit != cache_.end()) { out.insert(out.end(), cit->second.begin(), cit->second.end()); return; }
    // split into code points
    std::vector<std::string> sym;
    for (size_t i = 0; i < mapped.size();) {
        const uint8_t b = (uint8_t) mapped[i];
        const size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : 4;
        sym.emplace_back(mapped.substr(i, len));
        i += len;
    }
    while (sym.size() > 1) {
        int best = std::numeric_limits<int>::max(), bi = -1;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = merge_rank_.find(sym[i] + '\x01' + sym[i + 1]);
            if (it != merge_rank_.end() && it->second < best) { best = it->second; bi = (int) i; }
        }
        if (bi < 0) break;
        sym[bi] += sym[bi + 1];
        sym.erase(sym.begin() + bi + 1);
    }
    std::vector<int32_t> ids;
    for (const auto& s : sym) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) { ids.push_back(it->second); continue; }
        // unknown symbol: fall back to its bytes (each mapped byte is in the vocabulary)
        for (size_t i = 0; i < s.size();) {
            const uint8_t b = (uint8_t) s[i];
            const size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : 4;
            auto bt = vocab_.find(s.substr(i, len));
            if (bt != vocab_.end()) ids.push_back(bt->second);
            i += len;
        }
    }
    if (cache_.size() < 200000) cache_.emplace(mapped, ids);
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    for (const std::string& piece : pretokenize(text)) {
        std::string mapped;
        for (unsigned char ch : piece) mapped += byte_to_str_[ch];
        bpe(mapped, out);
    }
    return out;
}

std::string Tokenizer::decode(int32_t id) const {
    if (id < 0 || id >= (int32_t) tokens_.size()) return {};
    const std::string& t = tokens_[id];
    if (types_[id] == 3 || types_[id] == 4) return t;
    std::string out;
    for (size_t i = 0; i < t.size();) {
        const uint8_t b = (uint8_t) t[i];
        const size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : 4;
        auto it = str_to_byte_.find(t.substr(i, len));
        if (it != str_to_byte_.end()) out += (char) it->second;
        i += len;
    }
    return out;
}
std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (int32_t id : ids) s += decode(id);
    return s;
}

}  // namespace duet
