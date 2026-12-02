// pack.cpp - .strata v1.1 reader (format: 4 KiB header frame, 6 sections; section 0 = zstd JSON manifest,
// 1 = trunk tensors, 3 = expert directory (+ load order), 4 = expert bodies).
#include "pack.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

extern "C" {
// libzstd (no header installed on this host; the two entry points we use)
unsigned long long ZSTD_getFrameContentSize(const void* src, size_t srcSize);
size_t ZSTD_decompress(void* dst, size_t dstCapacity, const void* src, size_t compressedSize);
unsigned ZSTD_isError(size_t code);
}

namespace duet {

namespace {
#pragma pack(push, 1)
struct SectionEntry {
    uint64_t file_offset, byte_length;
    uint8_t sha256[32];
    uint32_t section_id, flags;
    uint64_t reserved;
};
struct DirEntry {
    uint16_t expert_id;
    uint8_t gu_code, dn_code;
    uint16_t cluster_id, flags;
    uint64_t body_offset;
    uint32_t body_bytes, dn_offset;
    uint32_t aux[2];
};
#pragma pack(pop)
static_assert(sizeof(SectionEntry) == 64 && sizeof(DirEntry) == 32, "pack layout");

WFmt fmt_of(const std::string& s) {
    if (s == "F32") return WFmt::F32;
    if (s == "BF16") return WFmt::BF16;
    if (s == "F16") return WFmt::F16;
    if (s == "Q8_ROW") return WFmt::Q8ROW;
    if (s == "SF4") return WFmt::SF4;
    if (s == "MX8") return WFmt::MX8;
    if (s == "float32") return WFmt::F32;     // vision shards name torch dtypes
    if (s == "bfloat16") return WFmt::BF16;
    if (s == "float16") return WFmt::F16;
    return WFmt::OTHER;
}
}  // namespace

Pack::~Pack() { if (fd_ >= 0) ::close(fd_); }

bool Pack::read(uint64_t off, void* dst, size_t n, std::string& err) const {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const ssize_t r = ::pread(fd_, p, n, (off_t) off);
        if (r <= 0) { err = "short read at " + std::to_string(off) + " in " + path_; return false; }
        p += r; off += (uint64_t) r; n -= (size_t) r;
    }
    return true;
}

bool Pack::read_tensor(const TensorInfo& t, std::vector<uint8_t>& out, std::string& err) const {
    out.resize(t.bytes);
    return read(sec_off_[1] + t.off, out.data(), t.bytes, err);
}

const TensorInfo* Pack::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo& Pack::get(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (!t) throw std::runtime_error("pack: missing tensor " + name);
    return *t;
}

bool Pack::open(const std::string& path, std::string& err) {
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) { err = "cannot open " + path; return false; }
    uint8_t frame[4096];
    if (!read(0, frame, sizeof(frame), err)) return false;
    if (std::memcmp(frame, "STRATA\x00\x01", 8) != 0) { err = "not a .strata v1 pack: " + path; return false; }
    uint16_t nsec = 0;
    std::memcpy(&nsec, frame + 14, 2);
    if (nsec != 6) { err = "unexpected section count"; return false; }
    for (int i = 0; i < 6; ++i) {
        SectionEntry e;
        std::memcpy(&e, frame + 0x10 + i * sizeof(SectionEntry), sizeof(e));
        sec_off_[i] = e.file_offset; sec_len_[i] = e.byte_length; sec_flags_[i] = e.flags;
    }
    // manifest
    std::vector<uint8_t> z(sec_len_[0]);
    if (!read(sec_off_[0], z.data(), z.size(), err)) return false;
    const unsigned long long n = ZSTD_getFrameContentSize(z.data(), z.size());
    if (n == 0 || n > (1ull << 30)) { err = "bad manifest frame"; return false; }
    std::string js((size_t) n, '\0');
    const size_t got = ZSTD_decompress(js.data(), js.size(), z.data(), z.size());
    if (ZSTD_isError(got)) { err = "manifest zstd error"; return false; }
    js.resize(got);
    try {
        manifest_ = Json::parse(js);
        for (const char* key : {"trunk_tensors", "dspark_tensors", "tensors"}) {   // "tensors": a vision shard
            if (!manifest_.has(key)) continue;
            for (const Json& t : manifest_[key].a) {
                TensorInfo ti;
                ti.name = t["name"].str();
                ti.fmt = fmt_of(t.has("format") ? t["format"].str() : t["dtype"].str());
                for (const Json& d : t["shape"].a) ti.shape.push_back(d.i64());
                ti.off = (uint64_t) t["offset"].i64();
                ti.bytes = (uint64_t) t["bytes"].i64();
                tensors_[ti.name] = ti;
            }
        }
    } catch (const std::exception& ex) {
        err = std::string("manifest: ") + ex.what();
        return false;
    }
    if (!manifest_.has("num_experts_per_layer")) return true;   // no experts (a vision shard)
    // expert directory: entries in layer order, 128 per layer, expert_id = index within the layer
    std::vector<uint8_t> s3(sec_len_[3]);
    if (!read(sec_off_[3], s3.data(), s3.size(), err)) return false;
    const size_t per = (sec_flags_[3] & 1u) ? 34 : 32;
    const size_t nent = s3.size() / per;
    n_exp_ = (int) manifest_["num_experts_per_layer"].i64();
    const int n_layers = (int) manifest_["num_physical_layers"].i64();
    if ((size_t) n_layers * n_exp_ != nent) { err = "expert directory size mismatch"; return false; }
    experts_.assign(nent, {});
    std::vector<uint8_t> seen(nent, 0);
    for (size_t i = 0; i < nent; ++i) {
        DirEntry d;
        std::memcpy(&d, s3.data() + i * sizeof(DirEntry), sizeof(d));
        const size_t layer = i / (size_t) n_exp_;
        if (d.expert_id >= n_exp_) { err = "expert id out of range"; return false; }
        const size_t idx = layer * n_exp_ + d.expert_id;
        if (seen[idx]++) { err = "duplicate expert in directory"; return false; }
        ExpertEntry& e = experts_[idx];
        e.gu_code = d.gu_code; e.dn_code = d.dn_code;
        e.body_off = sec_off_[4] + d.body_offset;
        e.body_bytes = d.body_bytes; e.dn_off = d.dn_offset;
    }
    return true;
}

}  // namespace duet
