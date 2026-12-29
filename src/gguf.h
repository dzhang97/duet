// gguf.h - minimal GGUF reader: metadata, tensor directory, and tensor reads (pread, no mmap: the files are larger than
// host RAM here, so tensors are streamed one at a time). A split model (NAME-00001-of-0000N.gguf, `split.count` > 1) is
// opened from its first part: the metadata come from that part, the tensors from all of them.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace duet {

enum GgmlType : uint32_t {
    GT_F32 = 0, GT_F16 = 1, GT_Q4_0 = 2, GT_Q4_1 = 3, GT_Q5_0 = 6, GT_Q5_1 = 7, GT_Q8_0 = 8, GT_Q2_K = 10, GT_Q3_K = 11,
    GT_Q4_K = 12, GT_Q5_K = 13, GT_Q6_K = 14, GT_IQ4_NL = 20, GT_IQ4_XS = 23, GT_BF16 = 30, GT_MXFP4 = 39, GT_NVFP4 = 40,
};
const char* ggml_type_name(uint32_t t);
// bytes per block and elements per block (0 if unsupported)
size_t ggml_block_bytes(uint32_t t);
int ggml_block_elems(uint32_t t);

struct GgufValue {
    uint32_t type = 0;              // GGUF value type of a scalar, or of the elements when is_array
    bool is_array = false;
    int64_t i = 0; double f = 0; std::string s;
    std::vector<int64_t> ai; std::vector<double> af; std::vector<std::string> as;
};

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    std::vector<int64_t> ne;        // ne[0] = row length (contiguous), ne[1] = rows, ...
    uint64_t offset = 0;            // absolute offset in its file
    int file = 0;                   // which part of a split model holds it
    size_t nbytes = 0;
    int64_t rows() const { int64_t r = 1; for (size_t k = 1; k < ne.size(); ++k) r *= ne[k]; return r; }
    size_t row_bytes() const { return (size_t) (ne[0] / ggml_block_elems(type)) * ggml_block_bytes(type); }
};

class Gguf {
public:
    ~Gguf();
    bool open(const std::string& path, std::string& err);
    const GgufValue* get(const std::string& key) const;
    int64_t get_int(const std::string& key, int64_t def) const;
    double get_float(const std::string& key, double def) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    const GgufTensor* tensor(const std::string& name) const;
    // read `nbytes` at `offset` bytes into tensor t
    bool read(const GgufTensor& t, size_t offset, size_t nbytes, void* dst, std::string& err) const;
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const std::string& path() const { return path_; }
    // the file (part) holding t, and its descriptor
    const std::string& path(const GgufTensor& t) const { return paths_[t.file]; }
    int fd(const GgufTensor& t) const { return fds_[t.file]; }

private:
    bool parse(int file, bool first, const std::string& path, std::string& err);
    std::vector<int> fds_;
    std::vector<std::string> paths_;
    std::string path_;
    std::map<std::string, GgufValue> kv_;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, size_t> index_;
};

}  // namespace duet
