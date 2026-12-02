// vision.h - picture input: the vision towers of Inkling-2-Mini (Inkling-2-Mini-Vision.strata) and Qwen3.5 / 3.8
// (an mmproj GGUF, projector qwen3vl_merger). A picture is decoded and prepared on the CPU (resize / pad / normalise,
// cut into patches in the 2x2 merge order) and encoded on one GPU into rows of the text model's embedding width, one
// per image token.
//
// The encoder keeps its weights in pinned host memory (fp16) and streams them to the GPU a layer at a time while the
// previous layer computes, so it holds no VRAM between pictures: its scratch (~0.4 GB for a 1024-token picture) is
// allocated per picture and freed after. Linear layers are cuBLAS GEMMs with fp16 inputs and fp32 accumulation;
// layer norms, rotary, softmax and residuals are fp32; attention products are fp32 SGEMMs.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duet {

// a prepared picture
struct VisionInput {
    int nx = 0, ny = 0;          // image tokens per row / per column (after the 2x2 merge)
    int src_w = 0, src_h = 0;    // decoded size
    std::vector<float> px;       // patches in merge order, [4 * nx * ny][patch_in] (layout as the tower's patch weight)
    int ntok() const { return nx * ny; }
};

class VisionTower {
public:
    VisionTower();
    ~VisionTower();
    // path: Inkling-2-Mini-Vision.strata, or an mmproj .gguf. max_tokens: largest picture in image tokens (larger ones
    // are scaled down; 0 = the tower's default)
    bool load(const std::string& path, int max_tokens, std::string& err);
    bool loaded() const;
    int out_dim() const;          // text model embedding width
    const char* kind() const;     // "inkling" or "qwen3vl"
    int max_tokens() const;
    // decode a PNG / JPEG / BMP / GIF / WebP-less picture held in memory and prepare it
    bool prepare(const uint8_t* data, size_t n, VisionInput& in, std::string& err) const;
    // encode on GPU `dev`: out = [ntok][out_dim] (host memory)
    bool encode(const VisionInput& in, int dev, float* out, std::string& err);
    // CPU reference of the same tower in fp32 (tests): out = [ntok][out_dim]
    bool encode_ref(const VisionInput& in, std::vector<float>& out, int threads, std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// base64 (RFC 4648, standard and URL alphabets; whitespace ignored)
bool base64_decode(const std::string& s, std::vector<uint8_t>& out);

}  // namespace duet
