// vision_test - encode a picture with the GPU tower and the CPU fp32 reference, compare rows (cosine, max |diff|)
//   vision_test TOWER IMAGE [max_tokens] [--no-ref] [--dump OUT.bin]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "vision.h"

using namespace duet;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: vision_test TOWER IMAGE [max_tokens] [--no-ref] [--dump F]\n"); return 2; }
    int maxt = 0; bool ref = true; std::string dump;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--no-ref")) ref = false;
        else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else maxt = std::atoi(argv[i]);
    }
    VisionTower vt;
    std::string err;
    double t0 = now();
    if (!vt.load(argv[1], maxt, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    std::printf("tower %s, out %d, max tokens %d, loaded in %.2f s\n", vt.kind(), vt.out_dim(), vt.max_tokens(), now() - t0);
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    VisionInput in;
    t0 = now();
    if (!vt.prepare(bytes.data(), bytes.size(), in, err)) { std::fprintf(stderr, "prepare: %s\n", err.c_str()); return 1; }
    std::printf("picture %dx%d -> %dx%d tokens (%d), prepared in %.3f s\n", in.src_w, in.src_h, in.nx, in.ny, in.ntok(), now() - t0);
    std::vector<float> g((size_t) in.ntok() * vt.out_dim());
    for (int rep = 0; rep < 3; ++rep) {
        t0 = now();
        if (!vt.encode(in, 0, g.data(), err)) { std::fprintf(stderr, "encode: %s\n", err.c_str()); return 1; }
        std::printf("GPU encode %.3f s\n", now() - t0);
    }
    if (!dump.empty()) { FILE* o = std::fopen(dump.c_str(), "wb"); std::fwrite(g.data(), 4, g.size(), o); std::fclose(o); }
    if (!ref) return 0;
    std::vector<float> r;
    t0 = now();
    if (!vt.encode_ref(in, r, 12, err)) { std::fprintf(stderr, "ref: %s\n", err.c_str()); return 1; }
    std::printf("CPU reference %.1f s\n", now() - t0);
    const int O = vt.out_dim();
    double worst = 1, sum = 0, maxd = 0, maxr = 0;
    for (int t = 0; t < in.ntok(); ++t) {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < O; ++i) {
            const double a = g[(size_t) t * O + i], b = r[(size_t) t * O + i];
            ab += a * b; aa += a * a; bb += b * b;
            maxd = std::max(maxd, std::fabs(a - b)); maxr = std::max(maxr, std::fabs(b));
        }
        const double c = ab / std::sqrt(aa * bb);
        worst = std::min(worst, c); sum += c;
    }
    std::printf("rows %d: cosine mean %.6f min %.6f, max |diff| %.4g (max |ref| %.4g)\n", in.ntok(), sum / in.ntok(), worst, maxd, maxr);
    return 0;
}
