// json.h - minimal JSON reader (objects, arrays, strings, numbers, bools, null). Enough for model manifests.
#pragma once
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace duet {

struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::map<std::string, Json> o;

    bool has(const std::string& k) const { return kind == Obj && o.count(k); }
    const Json& operator[](const std::string& k) const {
        auto it = o.find(k);
        if (kind != Obj || it == o.end()) throw std::runtime_error("json: missing key '" + k + "'");
        return it->second;
    }
    const Json& operator[](size_t i) const { return a.at(i); }
    size_t size() const { return kind == Arr ? a.size() : o.size(); }
    double num() const { return n; }
    long long i64() const { return (long long) n; }
    const std::string& str() const { return s; }

    static Json parse(const std::string& text) {
        size_t p = 0;
        Json j = parse_value(text, p);
        return j;
    }

private:
    static void ws(const std::string& t, size_t& p) {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\n' || t[p] == '\r' || t[p] == '\t')) ++p;
    }
    static Json parse_value(const std::string& t, size_t& p) {
        ws(t, p);
        if (p >= t.size()) throw std::runtime_error("json: unexpected end");
        const char c = t[p];
        Json j;
        if (c == '{') {
            j.kind = Obj;
            ++p;
            ws(t, p);
            if (t[p] == '}') { ++p; return j; }
            for (;;) {
                ws(t, p);
                std::string k = parse_string(t, p);
                ws(t, p);
                if (t[p] != ':') throw std::runtime_error("json: expected ':'");
                ++p;
                j.o[k] = parse_value(t, p);
                ws(t, p);
                if (t[p] == ',') { ++p; continue; }
                if (t[p] == '}') { ++p; break; }
                throw std::runtime_error("json: expected ',' or '}'");
            }
        } else if (c == '[') {
            j.kind = Arr;
            ++p;
            ws(t, p);
            if (t[p] == ']') { ++p; return j; }
            for (;;) {
                j.a.push_back(parse_value(t, p));
                ws(t, p);
                if (t[p] == ',') { ++p; continue; }
                if (t[p] == ']') { ++p; break; }
                throw std::runtime_error("json: expected ',' or ']'");
            }
        } else if (c == '"') {
            j.kind = Str;
            j.s = parse_string(t, p);
        } else if (t.compare(p, 4, "true") == 0) {
            j.kind = Bool; j.b = true; p += 4;
        } else if (t.compare(p, 5, "false") == 0) {
            j.kind = Bool; j.b = false; p += 5;
        } else if (t.compare(p, 4, "null") == 0) {
            p += 4;
        } else {
            j.kind = Num;
            const char* st = t.c_str() + p;
            char* en = nullptr;
            j.n = std::strtod(st, &en);
            if (en == st) throw std::runtime_error("json: bad number");
            p += (size_t) (en - st);
        }
        return j;
    }
    static std::string parse_string(const std::string& t, size_t& p) {
        if (t[p] != '"') throw std::runtime_error("json: expected string");
        ++p;
        std::string out;
        while (p < t.size() && t[p] != '"') {
            char c = t[p++];
            if (c == '\\') {
                char e = t[p++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        unsigned cp = (unsigned) std::strtoul(t.substr(p, 4).c_str(), nullptr, 16);
                        p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && t.compare(p, 2, "\\u") == 0) {
                            unsigned lo = (unsigned) std::strtoul(t.substr(p + 2, 4).c_str(), nullptr, 16);
                            p += 6;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        if (cp < 0x80) out += (char) cp;
                        else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
                        else if (cp < 0x10000) { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
                        else { out += (char) (0xF0 | (cp >> 18)); out += (char) (0x80 | ((cp >> 12) & 0x3F)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
                        break;
                    }
                    default: out += e;
                }
            } else {
                out += c;
            }
        }
        ++p;
        return out;
    }
};

}  // namespace duet
