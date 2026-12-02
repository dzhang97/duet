// audio.cpp - see audio.h. Ogg framing (RFC 3533) and the Opus mapping (RFC 7845) are done here; libopus codes the
// packets, shine the MP3 frames.
#include "audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <opus.h>
extern "C" {
#include "shine.h"
}

namespace duet {
namespace audio {

namespace {

uint16_t rd16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) { return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24); }
void put16(std::string& o, uint16_t v) { o.push_back((char) (v & 255)); o.push_back((char) (v >> 8)); }
void put32(std::string& o, uint32_t v) { for (int i = 0; i < 4; ++i) o.push_back((char) ((v >> (8 * i)) & 255)); }
void put64(std::string& o, uint64_t v) { for (int i = 0; i < 8; ++i) o.push_back((char) ((v >> (8 * i)) & 255)); }

uint32_t ogg_crc(const uint8_t* d, size_t n) {
    static uint32_t T[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t r = i << 24;
            for (int k = 0; k < 8; ++k) r = (r & 0x80000000u) ? (r << 1) ^ 0x04c11db7u : r << 1;
            T[i] = r;
        }
        init = true;
    }
    uint32_t c = 0;
    for (size_t i = 0; i < n; ++i) c = (c << 8) ^ T[((c >> 24) ^ d[i]) & 255];
    return c;
}

// one Ogg page holding whole packets (each < 255 * 255 bytes)
void ogg_page(std::string& out, uint32_t serial, uint32_t seq, uint64_t granule, int flags, const std::vector<std::string>& pkts) {
    std::string seg;
    for (const std::string& p : pkts) {
        size_t n = p.size();
        while (n >= 255) { seg.push_back((char) 255); n -= 255; }
        seg.push_back((char) n);
    }
    std::string h = "OggS";
    h.push_back(0); h.push_back((char) flags);
    put64(h, granule); put32(h, serial); put32(h, seq); put32(h, 0);
    h.push_back((char) seg.size());
    h += seg;
    for (const std::string& p : pkts) h += p;
    const uint32_t crc = ogg_crc((const uint8_t*) h.data(), h.size());
    for (int i = 0; i < 4; ++i) h[22 + i] = (char) ((crc >> (8 * i)) & 255);
    out += h;
}

}  // namespace

bool is_wav(const uint8_t* d, size_t n) { return n >= 12 && !std::memcmp(d, "RIFF", 4) && !std::memcmp(d + 8, "WAVE", 4); }
bool is_ogg(const uint8_t* d, size_t n) { return n >= 4 && !std::memcmp(d, "OggS", 4); }

bool decode_wav(const uint8_t* d, size_t n, Pcm& out, std::string& err) {
    if (!is_wav(d, n)) { err = "not a WAV file"; return false; }
    int fmt = 0, ch = 0, rate = 0, bits = 0;
    const uint8_t* data = nullptr;
    size_t dlen = 0;
    for (size_t p = 12; p + 8 <= n;) {
        const uint32_t len = rd32(d + p + 4);
        const uint8_t* c = d + p + 8;
        const size_t avail = std::min<size_t>(len, n - p - 8);
        if (!std::memcmp(d + p, "fmt ", 4) && avail >= 16) {
            fmt = rd16(c); ch = rd16(c + 2); rate = (int) rd32(c + 4); bits = rd16(c + 14);
            if (fmt == 0xFFFE && avail >= 26) fmt = rd16(c + 24);   // WAVE_FORMAT_EXTENSIBLE: the sub-format's first word
        } else if (!std::memcmp(d + p, "data", 4)) {
            data = c; dlen = avail;
            break;
        }
        p += 8 + len + (len & 1);
    }
    if (!data || ch < 1 || ch > 8 || rate <= 0) { err = "WAV without a usable fmt / data chunk"; return false; }
    out.rate = rate; out.channels = ch;
    if (fmt == 1 && bits == 16) { const size_t k = dlen / 2; out.s.resize(k); for (size_t i = 0; i < k; ++i) out.s[i] = (int16_t) rd16(data + 2 * i) / 32768.f; }
    else if (fmt == 1 && bits == 8) { out.s.resize(dlen); for (size_t i = 0; i < dlen; ++i) out.s[i] = (data[i] - 128) / 128.f; }
    else if (fmt == 1 && bits == 24) { const size_t k = dlen / 3; out.s.resize(k); for (size_t i = 0; i < k; ++i) { int32_t v = data[3 * i] | (data[3 * i + 1] << 8) | (data[3 * i + 2] << 16); if (v & 0x800000) v -= 0x1000000; out.s[i] = v / 8388608.f; } }
    else if (fmt == 1 && bits == 32) { const size_t k = dlen / 4; out.s.resize(k); for (size_t i = 0; i < k; ++i) out.s[i] = (int32_t) rd32(data + 4 * i) / 2147483648.f; }
    else if (fmt == 3 && bits == 32) { const size_t k = dlen / 4; out.s.resize(k); std::memcpy(out.s.data(), data, k * 4); }
    else { err = "WAV encoding not supported (PCM 8 / 16 / 24 / 32-bit or float)"; return false; }
    out.s.resize(out.s.size() / ch * ch);
    return true;
}

bool decode_ogg_opus(const uint8_t* d, size_t n, Pcm& out, std::string& err) {
    if (!is_ogg(d, n)) { err = "not an Ogg file"; return false; }
    std::vector<std::string> packets;
    std::string partial;
    uint32_t serial = 0;
    bool have_serial = false;
    int64_t last_granule = -1;
    for (size_t p = 0; p + 27 <= n;) {
        if (std::memcmp(d + p, "OggS", 4)) { err = "corrupt Ogg page"; return false; }
        const int nseg = d[p + 26];
        if (p + 27 + nseg > n) break;
        const uint32_t ser = rd32(d + p + 14);
        int64_t gran = 0;
        std::memcpy(&gran, d + p + 6, 8);
        size_t body = 0;
        for (int i = 0; i < nseg; ++i) body += d[p + 27 + i];
        if (p + 27 + nseg + body > n) break;
        const bool first = !have_serial;
        if (first) { serial = ser; have_serial = true; }
        if (ser == serial) {
            const uint8_t* b = d + p + 27 + nseg;
            if (!(d[p + 5] & 1)) partial.clear();   // not a continuation
            size_t off = 0;
            for (int i = 0; i < nseg; ++i) {
                const int l = d[p + 27 + i];
                partial.append((const char*) b + off, l);
                off += l;
                if (l < 255) { packets.push_back(partial); partial.clear(); }
            }
            if (gran >= 0) last_granule = gran;
        }
        p += 27 + nseg + body;
    }
    if (packets.size() < 2 || packets[0].size() < 19 || packets[0].compare(0, 8, "OpusHead")) { err = "not an Ogg Opus stream (Opus voice notes only; Vorbis is not supported)"; return false; }
    const uint8_t* h = (const uint8_t*) packets[0].data();
    const int ch = h[9];
    const int pre_skip = rd16(h + 10);
    const int16_t gain_q8 = (int16_t) rd16(h + 16);
    if (h[18] != 0 || ch < 1 || ch > 2) { err = "Ogg Opus with more than two channels is not supported"; return false; }
    int e = 0;
    OpusDecoder* dec = opus_decoder_create(48000, ch, &e);
    if (!dec || e != OPUS_OK) { err = "opus decoder"; return false; }
    std::vector<float> buf((size_t) 5760 * ch);
    out.rate = 48000; out.channels = ch; out.s.clear();
    for (size_t i = 2; i < packets.size(); ++i) {
        const int k = opus_decode_float(dec, (const unsigned char*) packets[i].data(), (opus_int32) packets[i].size(), buf.data(), 5760, 0);
        if (k < 0) continue;   // a damaged packet: skip it
        out.s.insert(out.s.end(), buf.begin(), buf.begin() + (size_t) k * ch);
    }
    opus_decoder_destroy(dec);
    size_t frames = out.frames();
    size_t keep = frames > (size_t) pre_skip ? frames - pre_skip : 0;
    if (last_granule > pre_skip) keep = std::min(keep, (size_t) (last_granule - pre_skip));
    out.s.erase(out.s.begin(), out.s.begin() + std::min(out.s.size(), (size_t) pre_skip * ch));
    out.s.resize(keep * ch);
    if (gain_q8) { const float g = std::pow(10.f, gain_q8 / (20.f * 256.f)); for (float& x : out.s) x *= g; }
    return true;
}

std::string encode_wav(const Pcm& p) {
    std::string o = "RIFF";
    const uint32_t bytes = (uint32_t) (p.s.size() * 2);
    put32(o, 36 + bytes); o += "WAVEfmt "; put32(o, 16); put16(o, 1); put16(o, (uint16_t) p.channels);
    put32(o, (uint32_t) p.rate); put32(o, (uint32_t) (p.rate * p.channels * 2)); put16(o, (uint16_t) (p.channels * 2)); put16(o, 16);
    o += "data"; put32(o, bytes);
    o.reserve(o.size() + bytes);
    for (float x : p.s) put16(o, (uint16_t) (int16_t) std::lrint(std::max(-1.f, std::min(1.f, x)) * 32767.f));
    return o;
}

Pcm to_mono(const Pcm& p) {
    if (p.channels == 1) return p;
    Pcm o; o.rate = p.rate; o.channels = 1;
    const size_t f = p.frames();
    o.s.resize(f);
    for (size_t i = 0; i < f; ++i) { float s = 0; for (int c = 0; c < p.channels; ++c) s += p.s[i * p.channels + c]; o.s[i] = s / p.channels; }
    return o;
}

Pcm resample(const Pcm& in, int rate) {
    if (in.rate == rate || in.rate <= 0 || in.channels <= 0) { Pcm o = in; o.rate = in.rate > 0 ? in.rate : rate; return o; }
    Pcm src = in;
    // downsampling: a windowed-sinc low-pass at the new Nyquist first (31 taps), so speech does not alias
    if (rate < in.rate) {
        const double fc = 0.5 * rate / in.rate * 0.95;
        const int K = 15;
        std::vector<float> w(2 * K + 1);
        double sum = 0;
        for (int k = -K; k <= K; ++k) {
            const double x = k == 0 ? 2 * fc : std::sin(2 * M_PI * fc * k) / (M_PI * k);
            const double win = 0.5 + 0.5 * std::cos(M_PI * k / (K + 1));
            w[k + K] = (float) (x * win); sum += x * win;
        }
        for (float& v : w) v = (float) (v / sum);
        const size_t f = in.frames();
        for (int c = 0; c < in.channels; ++c)
            for (size_t i = 0; i < f; ++i) {
                float acc = 0;
                for (int k = -K; k <= K; ++k) {
                    const long j = (long) i + k;
                    if (j >= 0 && j < (long) f) acc += w[k + K] * in.s[(size_t) j * in.channels + c];
                }
                src.s[i * in.channels + c] = acc;
            }
    }
    Pcm o; o.rate = rate; o.channels = in.channels;
    const size_t f = src.frames();
    const size_t nf = (size_t) ((double) f * rate / in.rate);
    o.s.resize(nf * in.channels);
    const double step = (double) in.rate / rate;
    for (size_t i = 0; i < nf; ++i) {
        const double x = i * step;
        const size_t j = (size_t) x;
        const float t = (float) (x - j);
        for (int c = 0; c < in.channels; ++c) {
            const float a = src.s[std::min(j, f - 1) * in.channels + c], b = src.s[std::min(j + 1, f - 1) * in.channels + c];
            o.s[i * in.channels + c] = a + (b - a) * t;
        }
    }
    return o;
}

bool encode_ogg_opus(const Pcm& p0, std::string& out, std::string& err, int bitrate) {
    if (p0.channels < 1 || p0.rate <= 0) { err = "empty audio"; return false; }
    Pcm p = p0.channels > 2 ? to_mono(p0) : p0;
    const int ok_rates[] = {8000, 12000, 16000, 24000, 48000};
    if (std::find(std::begin(ok_rates), std::end(ok_rates), p.rate) == std::end(ok_rates)) p = resample(p, 48000);
    const int ch = p.channels, rate = p.rate, fs = rate / 50;   // 20 ms frames
    int e = 0;
    OpusEncoder* enc = opus_encoder_create(rate, ch, OPUS_APPLICATION_AUDIO, &e);
    if (!enc || e != OPUS_OK) { err = "opus encoder"; return false; }
    opus_encoder_ctl(enc, OPUS_SET_BITRATE(bitrate));
    opus_int32 la = 0;
    opus_encoder_ctl(enc, OPUS_GET_LOOKAHEAD(&la));
    const int scale = 48000 / rate;
    const uint32_t pre_skip = (uint32_t) la * scale;
    const uint32_t serial = 0x64756574u;   // "duet"
    out.clear();
    std::string head = "OpusHead";
    head.push_back(1); head.push_back((char) ch); put16(head, (uint16_t) pre_skip); put32(head, (uint32_t) p0.rate); put16(head, 0); head.push_back(0);
    ogg_page(out, serial, 0, 0, 0x02, {head});
    std::string tags = "OpusTags";
    const std::string vendor = "duet";
    put32(tags, (uint32_t) vendor.size()); tags += vendor; put32(tags, 0);
    ogg_page(out, serial, 1, 0, 0, {tags});
    uint32_t seq = 2;
    const size_t frames = p.frames();
    const size_t nfr = (frames + (size_t) la + fs - 1) / fs;   // the encoder's lookahead must be pushed out too
    std::vector<float> fr((size_t) fs * ch);
    std::vector<unsigned char> pk(4000);
    std::vector<std::string> page;
    uint64_t gran = pre_skip;
    const uint64_t end_gran = pre_skip + (uint64_t) frames * scale;
    for (size_t k = 0; k < std::max<size_t>(nfr, 1); ++k) {
        std::fill(fr.begin(), fr.end(), 0.f);
        const size_t a = k * fs, b = std::min(frames, a + fs);
        if (b > a) std::copy(p.s.begin() + a * ch, p.s.begin() + b * ch, fr.begin());
        const int len = opus_encode_float(enc, fr.data(), fs, pk.data(), (opus_int32) pk.size());
        if (len < 0) { opus_encoder_destroy(enc); err = "opus encode failed"; return false; }
        page.emplace_back((const char*) pk.data(), (size_t) len);
        gran += (uint64_t) fs * scale;
        const bool last = k + 1 >= std::max<size_t>(nfr, 1);
        if (page.size() == 50 || last) {
            ogg_page(out, serial, seq++, last ? std::min(gran, end_gran) : gran, last ? 0x04 : 0, page);
            page.clear();
        }
    }
    opus_encoder_destroy(enc);
    return true;
}

bool encode_mp3(const Pcm& p0, std::string& out, std::string& err, int kbps) {
    if (p0.channels < 1 || p0.rate <= 0) { err = "empty audio"; return false; }
    Pcm p = p0.channels > 2 ? to_mono(p0) : p0;
    if (shine_find_samplerate_index(p.rate) < 0) p = resample(p, p.rate > 24000 ? 48000 : 24000);
    int br = kbps;
    if (shine_check_config(p.rate, br) < 0) br = 64;
    if (shine_check_config(p.rate, br) < 0) { err = "MP3: unsupported rate / bitrate"; return false; }
    shine_config_t cfg;
    shine_set_config_mpeg_defaults(&cfg.mpeg);
    cfg.wave.channels = p.channels;
    cfg.wave.samplerate = p.rate;
    cfg.mpeg.mode = p.channels == 1 ? SHINE_MONO : SHINE_JOINT_STEREO;
    cfg.mpeg.bitrate = br;
    shine_t s = shine_initialise(&cfg);
    if (!s) { err = "MP3 encoder"; return false; }
    const int spp = shine_samples_per_pass(s);
    const int ch = p.channels;
    std::vector<int16_t> buf((size_t) spp * ch);
    out.clear();
    const size_t frames = p.frames();
    for (size_t a = 0; a < frames; a += spp) {
        std::fill(buf.begin(), buf.end(), 0);
        const size_t b = std::min(frames, a + spp);
        for (size_t i = a; i < b; ++i)
            for (int c = 0; c < ch; ++c) buf[(i - a) * ch + c] = (int16_t) std::lrint(std::max(-1.f, std::min(1.f, p.s[i * ch + c])) * 32767.f);
        int written = 0;
        unsigned char* d = shine_encode_buffer_interleaved(s, buf.data(), &written);
        if (written < 0) { shine_close(s); err = "MP3 encode failed"; return false; }
        out.append((const char*) d, (size_t) written);
    }
    int written = 0;
    unsigned char* d = shine_flush(s, &written);
    if (written > 0) out.append((const char*) d, (size_t) written);
    shine_close(s);
    return true;
}

}  // namespace audio
}  // namespace duet
