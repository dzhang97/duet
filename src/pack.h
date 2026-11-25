// pack.h - reader for .strata v1.1 model packs (Inkling-2-Mini SQ-20): header, manifest, trunk tensors, experts.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "json.h"

namespace duet {

enum class WFmt : int { F32, BF16, F16, Q8ROW, SF4, MX8, OTHER };

struct TensorInfo {
    std::string name;
    WFmt fmt = WFmt::OTHER;
    std::vector<int64_t> shape;  // row-major, shape[0] = rows (outputs)
    uint64_t off = 0;            // relative to section 1
    uint64_t bytes = 0;
    int64_t numel() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
};

struct ExpertEntry {      // one routed expert of one layer
    uint8_t  gu_code = 0;  // 15 = SF4 (NVFP4), 16 = MX8 (MXFP8)
    uint8_t  dn_code = 0;
    uint64_t body_off = 0; // absolute file offset
    uint32_t body_bytes = 0;
    uint32_t dn_off = 0;   // within the body
};

class Pack {
public:
    bool open(const std::string& path, std::string& err);
    ~Pack();

    const Json& manifest() const { return manifest_; }
    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& get(const std::string& name) const;
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }
    // experts[layer * n_experts + e]
    const std::vector<ExpertEntry>& experts() const { return experts_; }
    int n_experts_per_layer() const { return n_exp_; }

    // raw reads (thread-safe: pread)
    bool read(uint64_t abs_off, void* dst, size_t n, std::string& err) const;
    bool read_tensor(const TensorInfo& t, std::vector<uint8_t>& out, std::string& err) const;
    uint64_t section1_off() const { return sec_off_[1]; }
    const std::string& path() const { return path_; }

private:
    int fd_ = -1;
    std::string path_;
    uint64_t sec_off_[6] = {}, sec_len_[6] = {};
    uint32_t sec_flags_[6] = {};
    Json manifest_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    std::vector<ExpertEntry> experts_;
    int n_exp_ = 0;
};

}  // namespace duet
