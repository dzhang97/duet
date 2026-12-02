// audio.h - the media daemon's audio formats: WAV (read / write), Ogg Opus (read / write, libopus), MP3 (write, shine).
// Speech workers take WAV / MP3 / FLAC and produce PCM / WAV; clients send voice notes as Ogg Opus and want Opus or MP3.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace duet {
namespace audio {

struct Pcm {
    int rate = 0, channels = 0;
    std::vector<float> s;   // interleaved, [-1, 1]
    size_t frames() const { return channels ? s.size() / channels : 0; }
};

bool is_wav(const uint8_t* d, size_t n);
bool is_ogg(const uint8_t* d, size_t n);
bool decode_wav(const uint8_t* d, size_t n, Pcm& out, std::string& err);
bool decode_ogg_opus(const uint8_t* d, size_t n, Pcm& out, std::string& err);   // 48 kHz
std::string encode_wav(const Pcm& p);                                         // 16-bit PCM
bool encode_ogg_opus(const Pcm& p, std::string& out, std::string& err, int bitrate = 48000);
bool encode_mp3(const Pcm& p, std::string& out, std::string& err, int kbps = 96);
Pcm to_mono(const Pcm& p);
Pcm resample(const Pcm& p, int rate);   // linear (speech: decimation from 48 kHz is low-passed first)

}  // namespace audio
}  // namespace duet
