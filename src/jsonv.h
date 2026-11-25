// jsonv.h - ordered JSON value for the serving layer: keeps object key order and number lexemes, and serializes like
// Python's json.dumps(ensure_ascii=False) (compact or default separators, optional sort_keys).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace duet {

struct JV {
    enum Kind { Null, Bool, Int, Float, Str, Arr, Obj } kind = Null;
    bool b = false;
    long long i = 0;
    double f = 0;
    std::string s;                                   // string value
    std::vector<JV> a;
    std::vector<std::pair<std::string, JV>> o;

    JV() = default;
    static JV str(std::string v) { JV j; j.kind = Str; j.s = std::move(v); return j; }
    static JV num(long long v) { JV j; j.kind = Int; j.i = v; return j; }
    static JV real(double v) { JV j; j.kind = Float; j.f = v; return j; }
    static JV boolean(bool v) { JV j; j.kind = Bool; j.b = v; return j; }
    static JV arr() { JV j; j.kind = Arr; return j; }
    static JV obj() { JV j; j.kind = Obj; return j; }

    bool is_null() const { return kind == Null; }
    bool is_str() const { return kind == Str; }
    bool is_obj() const { return kind == Obj; }
    bool is_arr() const { return kind == Arr; }
    bool is_num() const { return kind == Int || kind == Float; }
    double as_num(double def = 0) const { return kind == Int ? (double) i : kind == Float ? f : def; }
    long long as_int(long long def = 0) const { return kind == Int ? i : kind == Float ? (long long) f : def; }
    bool truthy() const {
        switch (kind) {
            case Null: return false;
            case Bool: return b;
            case Int: return i != 0;
            case Float: return f != 0;
            case Str: return !s.empty();
            case Arr: return !a.empty();
            case Obj: return !o.empty();
        }
        return false;
    }
    const JV* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    // member or null
    const JV& operator[](const std::string& k) const { static const JV nul; const JV* p = get(k); return p ? *p : nul; }
    JV& set(const std::string& k, JV v) {
        kind = Obj;
        for (auto& kv : o) if (kv.first == k) { kv.second = std::move(v); return kv.second; }
        o.emplace_back(k, std::move(v));
        return o.back().second;
    }
    JV& push(JV v) { kind = Arr; a.push_back(std::move(v)); return a.back(); }
    std::string str_or(const std::string& def) const { return kind == Str ? s : def; }

    // ---------------------------------------------------------------- parse
    static JV parse(const std::string& t) {
        size_t p = 0;
        JV v = value(t, p);
        ws(t, p);
        if (p != t.size()) throw std::runtime_error("json: trailing characters");
        return v;
    }
    // ---------------------------------------------------------------- dump (Python json.dumps semantics)
    std::string dump(bool compact = true, bool sort_keys = false) const { std::string out; write(out, compact, sort_keys); return out; }

    static void escape(std::string& out, const std::string& s) {
        out += '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (c < 0x20) { char b[8]; std::snprintf(b, 8, "\\u%04x", c); out += b; }
                    else out += (char) c;
            }
        }
        out += '"';
    }
    // Python float repr: shortest round-trip digits, exponent form outside [1e-4, 1e16), ".0" for integral values
    static std::string py_float(double v) {
        if (std::isnan(v)) return "NaN";
        if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
        char buf[40];
        for (int prec = 1; prec <= 17; ++prec) {
            std::snprintf(buf, sizeof buf, "%.*e", prec - 1, v);
            if (std::strtod(buf, nullptr) == v) break;
        }
        // buf = d.ddde[+-]XX ; rebuild in Python's style
        std::string m(buf);
        const size_t ep = m.find('e');
        std::string digits = m.substr(0, ep);
        const int exp10 = std::atoi(m.c_str() + ep + 1);
        bool neg = false;
        if (digits[0] == '-') { neg = true; digits.erase(0, 1); }
        digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
        while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
        std::string r;
        if (exp10 >= 16 || exp10 < -4) {
            r = digits.substr(0, 1);
            if (digits.size() > 1) r += "." + digits.substr(1);
            char e[16]; std::snprintf(e, sizeof e, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
            r += e;
        } else if (exp10 >= 0) {
            const int ip = exp10 + 1;
            if ((int) digits.size() <= ip) r = digits + std::string(ip - digits.size(), '0') + ".0";
            else r = digits.substr(0, ip) + "." + digits.substr(ip);
        } else {
            r = "0." + std::string(-exp10 - 1, '0') + digits;
        }
        return neg ? "-" + r : r;
    }

private:
    void write(std::string& out, bool compact, bool sort_keys) const {
        switch (kind) {
            case Null: out += "null"; break;
            case Bool: out += b ? "true" : "false"; break;
            case Int: out += std::to_string(i); break;
            case Float: out += py_float(f); break;
            case Str: escape(out, s); break;
            case Arr:
                out += '[';
                for (size_t k = 0; k < a.size(); ++k) { if (k) out += compact ? "," : ", "; a[k].write(out, compact, sort_keys); }
                out += ']';
                break;
            case Obj: {
                out += '{';
                std::vector<const std::pair<std::string, JV>*> items;
                for (const auto& kv : o) items.push_back(&kv);
                if (sort_keys) std::stable_sort(items.begin(), items.end(), [](auto* x, auto* y) { return x->first < y->first; });
                for (size_t k = 0; k < items.size(); ++k) {
                    if (k) out += compact ? "," : ", ";
                    escape(out, items[k]->first);
                    out += compact ? ":" : ": ";
                    items[k]->second.write(out, compact, sort_keys);
                }
                out += '}';
                break;
            }
        }
    }
    static void ws(const std::string& t, size_t& p) { while (p < t.size() && std::strchr(" \t\r\n", t[p]) && t[p]) ++p; }
    static void put_utf8(std::string& s, unsigned cp) {
        if (cp < 0x80) s += (char) cp;
        else if (cp < 0x800) { s += (char) (0xC0 | (cp >> 6)); s += (char) (0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { s += (char) (0xE0 | (cp >> 12)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
        else { s += (char) (0xF0 | (cp >> 18)); s += (char) (0x80 | ((cp >> 12) & 0x3F)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
    }
    static std::string string_lit(const std::string& t, size_t& p) {
        if (p >= t.size() || t[p] != '"') throw std::runtime_error("json: expected string");
        ++p;
        std::string s;
        while (p < t.size() && t[p] != '"') {
            char c = t[p++];
            if (c != '\\') { s += c; continue; }
            if (p >= t.size()) break;
            c = t[p++];
            switch (c) {
                case 'n': s += '\n'; break;
                case 't': s += '\t'; break;
                case 'r': s += '\r'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'u': {
                    if (p + 4 > t.size()) throw std::runtime_error("json: bad \\u escape");
                    unsigned cp = (unsigned) std::strtoul(t.substr(p, 4).c_str(), nullptr, 16);
                    p += 4;
                    if (cp >= 0xD800 && cp < 0xDC00 && p + 6 <= t.size() && t[p] == '\\' && t[p + 1] == 'u') {
                        const unsigned lo = (unsigned) std::strtoul(t.substr(p + 2, 4).c_str(), nullptr, 16);
                        if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
                    }
                    put_utf8(s, cp);
                    break;
                }
                default: s += c;
            }
        }
        if (p >= t.size()) throw std::runtime_error("json: unterminated string");
        ++p;
        return s;
    }
    static JV value(const std::string& t, size_t& p) {
        ws(t, p);
        if (p >= t.size()) throw std::runtime_error("json: unexpected end");
        const char c = t[p];
        JV j;
        if (c == '{') {
            j.kind = Obj; ++p; ws(t, p);
            if (p < t.size() && t[p] == '}') { ++p; return j; }
            for (;;) {
                ws(t, p);
                std::string k = string_lit(t, p);
                ws(t, p);
                if (p >= t.size() || t[p] != ':') throw std::runtime_error("json: expected ':'");
                ++p;
                j.set(k, value(t, p));
                ws(t, p);
                if (p < t.size() && t[p] == ',') { ++p; continue; }
                if (p < t.size() && t[p] == '}') { ++p; break; }
                throw std::runtime_error("json: expected ',' or '}'");
            }
        } else if (c == '[') {
            j.kind = Arr; ++p; ws(t, p);
            if (p < t.size() && t[p] == ']') { ++p; return j; }
            for (;;) {
                j.a.push_back(value(t, p));
                ws(t, p);
                if (p < t.size() && t[p] == ',') { ++p; continue; }
                if (p < t.size() && t[p] == ']') { ++p; break; }
                throw std::runtime_error("json: expected ',' or ']'");
            }
        } else if (c == '"') {
            j.kind = Str; j.s = string_lit(t, p);
        } else if (t.compare(p, 4, "true") == 0) { j.kind = Bool; j.b = true; p += 4; }
        else if (t.compare(p, 5, "false") == 0) { j.kind = Bool; j.b = false; p += 5; }
        else if (t.compare(p, 4, "null") == 0) { p += 4; }
        else {
            const size_t s0 = p;
            if (t[p] == '-') ++p;
            bool is_float = false;
            while (p < t.size() && (std::isdigit((unsigned char) t[p]) || std::strchr(".eE+-", t[p]))) {
                if (std::strchr(".eE", t[p])) is_float = true;
                ++p;
            }
            if (p == s0) throw std::runtime_error("json: bad value");
            const std::string lex = t.substr(s0, p - s0);
            if (is_float) { j.kind = Float; j.f = std::strtod(lex.c_str(), nullptr); }
            else { j.kind = Int; j.i = std::strtoll(lex.c_str(), nullptr, 10); }
        }
        return j;
    }
};

}  // namespace duet
