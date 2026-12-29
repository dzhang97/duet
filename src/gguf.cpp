// gguf.cpp - see gguf.h
#include "gguf.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace duet {

const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GT_F32: return "F32"; case GT_F16: return "F16"; case GT_Q4_0: return "Q4_0"; case GT_Q4_1: return "Q4_1";
        case GT_Q5_0: return "Q5_0"; case GT_Q5_1: return "Q5_1"; case GT_Q8_0: return "Q8_0"; case GT_Q2_K: return "Q2_K";
        case GT_Q3_K: return "Q3_K"; case GT_Q4_K: return "Q4_K"; case GT_Q5_K: return "Q5_K"; case GT_Q6_K: return "Q6_K";
        case GT_IQ4_NL: return "IQ4_NL"; case GT_IQ4_XS: return "IQ4_XS"; case GT_BF16: return "BF16";
        case GT_MXFP4: return "MXFP4"; case GT_NVFP4: return "NVFP4"; default: return "?";
    }
}
size_t ggml_block_bytes(uint32_t t) {
    switch (t) {
        case GT_F32: return 4; case GT_F16: return 2; case GT_BF16: return 2;
        case GT_MXFP4: return 17; case GT_NVFP4: return 36;
        case GT_Q4_0: case GT_IQ4_NL: return 18; case GT_Q4_1: return 20; case GT_Q5_0: return 22; case GT_Q5_1: return 24; case GT_Q8_0: return 34;
        case GT_Q2_K: return 84; case GT_Q3_K: return 110; case GT_IQ4_XS: return 136; case GT_Q4_K: return 144; case GT_Q5_K: return 176; case GT_Q6_K: return 210;
        default: return 0;
    }
}
int ggml_block_elems(uint32_t t) {
    switch (t) {
        case GT_F32: case GT_F16: case GT_BF16: return 1;
        case GT_Q4_0: case GT_Q4_1: case GT_Q5_0: case GT_Q5_1: case GT_Q8_0: case GT_IQ4_NL: case GT_MXFP4: return 32;
        case GT_NVFP4: return 64;
        case GT_Q2_K: case GT_Q3_K: case GT_Q4_K: case GT_Q5_K: case GT_Q6_K: case GT_IQ4_XS: return 256;
        default: return 0;
    }
}

namespace {
struct Buf {
    int fd; uint64_t pos = 0; bool ok = true;
    std::vector<uint8_t> cache; uint64_t cpos = 0; size_t clen = 0;
    bool fill(size_t n) {
        if (pos >= cpos && pos + n <= cpos + clen) return true;
        const size_t want = std::max<size_t>(n, 1 << 20);
        cache.resize(want);
        const ssize_t r = pread(fd, cache.data(), want, (off_t) pos);
        if (r < (ssize_t) n) return ok = false;
        cpos = pos; clen = (size_t) r;
        return true;
    }
    void raw(void* dst, size_t n) {
        if (!ok) return;
        if (n > (1u << 20)) {   // large: direct
            if (pread(fd, dst, n, (off_t) pos) != (ssize_t) n) { ok = false; return; }
            pos += n; return;
        }
        if (!fill(n)) return;
        std::memcpy(dst, cache.data() + (pos - cpos), n);
        pos += n;
    }
    template <class T> T rd() { T v{}; raw(&v, sizeof v); return v; }
    std::string str() {
        const uint64_t n = rd<uint64_t>();
        if (!ok || n > (1ull << 30)) { ok = false; return {}; }
        std::string s(n, '\0');
        if (n) raw(&s[0], n);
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
bool is_int(uint32_t t) { return t <= 5 || t == 7 || t == 10 || t == 11; }
bool is_float(uint32_t t) { return t == 6 || t == 12; }
int64_t rd_int(Buf& b, uint32_t t) {
    switch (t) {
        case 0: return b.rd<uint8_t>(); case 1: return b.rd<int8_t>(); case 2: return b.rd<uint16_t>(); case 3: return b.rd<int16_t>();
        case 4: return b.rd<uint32_t>(); case 5: return b.rd<int32_t>(); case 7: return b.rd<uint8_t>();
        case 10: return (int64_t) b.rd<uint64_t>(); case 11: return b.rd<int64_t>();
        default: return 0;
    }
}
double rd_float(Buf& b, uint32_t t) { return t == 6 ? (double) b.rd<float>() : b.rd<double>(); }
}  // namespace

Gguf::~Gguf() { for (int fd : fds_) if (fd >= 0) ::close(fd); }

bool Gguf::open(const std::string& path, std::string& err) {
    path_ = path;
    if (!parse(0, true, path, err)) return false;
    // a split model: the other parts are NAME-0000k-of-0000N.gguf next to the first
    const int64_t nsplit = get_int("split.count", 1);
    if (nsplit > 1) {
        char tag[32];
        std::snprintf(tag, sizeof tag, "-00001-of-%05lld.gguf", (long long) nsplit);
        const size_t at = path.size() >= std::strlen(tag) ? path.size() - std::strlen(tag) : std::string::npos;
        if (at == std::string::npos || path.compare(at, std::string::npos, tag) != 0) {
            err = "a split model opens from its first part (" + std::string(tag + 1) + "): " + path; return false;
        }
        for (int64_t k = 2; k <= nsplit; ++k) {
            std::snprintf(tag, sizeof tag, "-%05lld-of-%05lld.gguf", (long long) k, (long long) nsplit);
            if (!parse((int) k - 1, false, path.substr(0, at) + tag, err)) return false;
        }
    }
    return true;
}

bool Gguf::parse(int file, bool first, const std::string& path, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return false; }
    fds_.push_back(fd); paths_.push_back(path);
    Buf b{fd};
    char magic[4];
    b.raw(magic, 4);
    if (!b.ok || std::memcmp(magic, "GGUF", 4) != 0) { err = "not a GGUF file: " + path; return false; }
    const uint32_t version = b.rd<uint32_t>();
    if (version < 2) { err = "unsupported GGUF version"; return false; }
    const uint64_t nt = b.rd<uint64_t>(), nkv = b.rd<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv && b.ok; ++i) {
        std::string key = b.str();
        const uint32_t t = b.rd<uint32_t>();
        GgufValue v;
        if (t == 9) {
            v.is_array = true;
            v.type = b.rd<uint32_t>();
            const uint64_t n = b.rd<uint64_t>();
            if (v.type == 8) { v.as.resize(n); for (uint64_t k = 0; k < n && b.ok; ++k) v.as[k] = b.str(); }
            else if (is_int(v.type)) { v.ai.resize(n); for (uint64_t k = 0; k < n && b.ok; ++k) v.ai[k] = rd_int(b, v.type); }
            else if (is_float(v.type)) { v.af.resize(n); for (uint64_t k = 0; k < n && b.ok; ++k) v.af[k] = rd_float(b, v.type); }
            else { err = "unsupported array type in " + key; return false; }
        } else {
            v.type = t;
            if (t == 8) v.s = b.str();
            else if (is_int(t)) v.i = rd_int(b, t);
            else if (is_float(t)) v.f = rd_float(b, t);
            else { err = "unsupported value type in " + key; return false; }
        }
        if (key == "general.alignment" && !v.is_array && is_int(v.type)) align = (uint64_t) v.i;
        if (first) kv_.emplace(std::move(key), std::move(v));   // the metadata of a split model are those of part 1
    }
    const size_t t0 = tensors_.size();
    tensors_.resize(t0 + nt);
    for (uint64_t i = 0; i < nt && b.ok; ++i) {
        GgufTensor& T = tensors_[t0 + i];
        T.name = b.str();
        const uint32_t nd = b.rd<uint32_t>();
        T.ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) T.ne[d] = (int64_t) b.rd<uint64_t>();
        T.type = b.rd<uint32_t>();
        T.offset = b.rd<uint64_t>();
        T.file = file;
    }
    if (!b.ok) { err = "truncated GGUF header: " + path; return false; }
    const uint64_t data_off = (b.pos + align - 1) / align * align;
    for (size_t i = t0; i < tensors_.size(); ++i) {
        GgufTensor& T = tensors_[i];
        T.offset += data_off;
        const int be = ggml_block_elems(T.type);
        if (be == 0) { T.nbytes = 0; }
        else { int64_t n = 1; for (int64_t d : T.ne) n *= d; T.nbytes = (size_t) (n / be) * ggml_block_bytes(T.type); }
        if (!index_.emplace(T.name, i).second) { err = "tensor " + T.name + " twice in " + path_; return false; }
    }
    return true;
}

const GgufValue* Gguf::get(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}
int64_t Gguf::get_int(const std::string& key, int64_t def) const {
    const GgufValue* v = get(key);
    if (!v || v->is_array) return def;
    return is_int(v->type) ? v->i : is_float(v->type) ? (int64_t) v->f : def;
}
double Gguf::get_float(const std::string& key, double def) const {
    const GgufValue* v = get(key);
    if (!v || v->is_array) return def;
    return is_float(v->type) ? v->f : is_int(v->type) ? (double) v->i : def;
}
std::string Gguf::get_str(const std::string& key, const std::string& def) const {
    const GgufValue* v = get(key);
    return v && !v->is_array && v->type == 8 ? v->s : def;
}
const GgufTensor* Gguf::tensor(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}
bool Gguf::read(const GgufTensor& t, size_t offset, size_t nbytes, void* dst, std::string& err) const {
    if (offset + nbytes > t.nbytes) { err = "read past tensor " + t.name; return false; }
    uint8_t* p = (uint8_t*) dst;
    uint64_t pos = t.offset + offset;
    while (nbytes) {
        const ssize_t r = pread(fds_[t.file], p, std::min<size_t>(nbytes, 1u << 30), (off_t) pos);
        if (r <= 0) { err = "read failed: " + t.name; return false; }
        p += r; pos += (uint64_t) r; nbytes -= (size_t) r;
    }
    return true;
}

}  // namespace duet
