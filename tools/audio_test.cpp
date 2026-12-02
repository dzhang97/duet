// audio_test IN OUT : convert between WAV / Ogg Opus (in) and WAV / Ogg Opus / MP3 (out, by extension); IN "-" = 2 s test tone
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "audio.h"
using namespace duet::audio;
int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: audio_test IN|- OUT.{wav,ogg,mp3} [rate]\n"); return 2; }
    std::string err; Pcm p;
    if (std::string(argv[1]) == "-") {
        p.rate = argc > 3 ? std::atoi(argv[3]) : 24000; p.channels = 1;
        for (int i = 0; i < 2 * p.rate; ++i) p.s.push_back(0.3f * std::sin(2 * M_PI * 440 * i / p.rate) * (i < p.rate ? 1.f : 0.5f));
    } else {
        std::ifstream f(argv[1], std::ios::binary);
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const bool ok = is_ogg(b.data(), b.size()) ? decode_ogg_opus(b.data(), b.size(), p, err) : decode_wav(b.data(), b.size(), p, err);
        if (!ok) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
    }
    std::printf("in: %d Hz, %d ch, %.3f s\n", p.rate, p.channels, (double) p.frames() / p.rate);
    std::string o, out = argv[2];
    bool ok = true;
    if (out.size() > 4 && out.substr(out.size() - 4) == ".ogg") ok = encode_ogg_opus(p, o, err);
    else if (out.size() > 4 && out.substr(out.size() - 4) == ".mp3") ok = encode_mp3(p, o, err);
    else o = encode_wav(argc > 3 && std::string(argv[1]) != "-" ? resample(to_mono(p), std::atoi(argv[3])) : p);
    if (!ok) { std::fprintf(stderr, "encode: %s\n", err.c_str()); return 1; }
    std::ofstream(out, std::ios::binary).write(o.data(), (std::streamsize) o.size());
    std::printf("out: %s %zu bytes\n", out.c_str(), o.size());
    return 0;
}
