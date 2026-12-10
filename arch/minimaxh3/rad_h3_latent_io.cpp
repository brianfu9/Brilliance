#include "rad_h3_latent_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

namespace rad_h3 {

namespace {

inline void put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

inline uint32_t get_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

inline uint16_t get_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

inline void put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

inline std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline std::string lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

inline bool parse_nonneg_int(const std::string& s, int32_t* out) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isdigit((unsigned char)c)) return false;
    }
    char* end = nullptr;
    unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (!end || *end != '\0' || v > (unsigned long)std::numeric_limits<int32_t>::max()) return false;
    *out = (int32_t)v;
    return true;
}

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

} /* namespace */

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u); /* preserve NaN quietly */
    }
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

float bf16_to_f32(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

size_t h3_latent_payload_elems(const H3LatentHeader& hdr) {
    return (size_t)hdr.video_latents * hdr.ppf * (size_t)kH3PatchVals +
           (size_t)kH3AudioCh * hdr.audio_steps * (size_t)kH3AudioC;
}

void put_h3_latent_header(const H3LatentHeader& hdr, uint8_t* dst) {
    std::memcpy(dst, kH3LatMagic, 4);
    put_u32_le(dst + 4, hdr.version);
    put_u32_le(dst + 8, hdr.width);
    put_u32_le(dst + 12, hdr.height);
    put_u32_le(dst + 16, hdr.chunks);
    put_u32_le(dst + 20, hdr.ppf);
    put_u32_le(dst + 24, hdr.video_latents);
    put_u32_le(dst + 28, hdr.audio_steps);
    put_u32_le(dst + 32, hdr.fps);
    put_u32_le(dst + 36, hdr.dtype);
}

bool encode_h3_latent_bf16(const H3LatentHeader& hdr, const uint16_t* payload,
                           std::vector<uint8_t>* out_bytes, std::string* err) {
    if (!out_bytes || !payload) {
        if (err) *err = "null payload or output";
        return false;
    }
    if (hdr.version != kH3LatVersion || hdr.dtype != kH3LatDtypeBf16 || hdr.width == 0 ||
        hdr.height == 0 || hdr.ppf == 0 || hdr.video_latents == 0) {
        if (err) *err = "invalid h3lat header";
        return false;
    }
    const size_t n = h3_latent_payload_elems(hdr);
    out_bytes->resize(kH3LatHeaderSize + n * 2);
    uint8_t* dst = out_bytes->data();
    put_h3_latent_header(hdr, dst);
    uint8_t* p = dst + kH3LatHeaderSize;
    for (size_t i = 0; i < n; ++i, p += 2) put_u16_le(p, payload[i]);
    return true;
}

bool encode_h3_latent(const H3LatentHeader& hdr, const float* vstate_f32,
                      const float* astate_f32, std::vector<uint8_t>* out_bytes,
                      std::string* err) {
    if (!out_bytes) {
        if (err) *err = "null output buffer";
        return false;
    }
    if (hdr.version != kH3LatVersion || hdr.dtype != kH3LatDtypeBf16) {
        if (err) *err = "unsupported h3lat version or dtype";
        return false;
    }
    if (hdr.width == 0 || hdr.height == 0 || hdr.ppf == 0 || hdr.video_latents == 0 || !vstate_f32) {
        if (err) *err = "invalid h3lat geometry or null vstate";
        return false;
    }
    if (hdr.audio_steps > 0 && !astate_f32) {
        if (err) *err = "null astate with non-zero audio_steps";
        return false;
    }

    const uint64_t v_elems = (uint64_t)hdr.video_latents * (uint64_t)hdr.ppf * (uint64_t)kH3PatchVals;
    const uint64_t a_elems = (uint64_t)kH3AudioCh * (uint64_t)hdr.audio_steps * (uint64_t)kH3AudioC;
    if (v_elems > (uint64_t)std::numeric_limits<size_t>::max() / 2 ||
        a_elems > (uint64_t)std::numeric_limits<size_t>::max() / 2 ||
        kH3LatHeaderSize + (v_elems + a_elems) * 2 > (uint64_t)std::numeric_limits<size_t>::max()) {
        if (err) *err = "h3lat payload size overflow";
        return false;
    }

    const size_t total_bytes = kH3LatHeaderSize + (size_t)(v_elems + a_elems) * 2;
    out_bytes->resize(total_bytes);
    uint8_t* dst = out_bytes->data();

    put_h3_latent_header(hdr, dst);

    uint8_t* p = dst + kH3LatHeaderSize;
    for (uint64_t i = 0; i < v_elems; ++i, p += 2) {
        put_u16_le(p, f32_to_bf16(vstate_f32[i]));
    }
    for (uint64_t i = 0; i < a_elems; ++i, p += 2) {
        put_u16_le(p, f32_to_bf16(astate_f32[i]));
    }
    return true;
}

bool decode_h3_latent(const uint8_t* bytes, size_t nbytes, H3Latent* out, std::string* err) {
    if (!bytes || !out || nbytes < kH3LatHeaderSize) {
        if (err) *err = "truncated h3lat header";
        return false;
    }
    if (std::memcmp(bytes, kH3LatMagic, 4) != 0) {
        if (err) *err = "bad h3lat magic";
        return false;
    }
    H3Latent res;
    res.hdr.magic_le      = get_u32_le(bytes + 0);
    res.hdr.version       = get_u32_le(bytes + 4);
    res.hdr.width         = get_u32_le(bytes + 8);
    res.hdr.height        = get_u32_le(bytes + 12);
    res.hdr.chunks        = get_u32_le(bytes + 16);
    res.hdr.ppf           = get_u32_le(bytes + 20);
    res.hdr.video_latents = get_u32_le(bytes + 24);
    res.hdr.audio_steps   = get_u32_le(bytes + 28);
    res.hdr.fps           = get_u32_le(bytes + 32);
    res.hdr.dtype         = get_u32_le(bytes + 36);

    if (res.hdr.version != kH3LatVersion) {
        if (err) *err = "unsupported h3lat version";
        return false;
    }
    if (res.hdr.dtype != kH3LatDtypeBf16) {
        if (err) *err = "unsupported h3lat dtype";
        return false;
    }
    if (res.hdr.width == 0 || res.hdr.height == 0 || res.hdr.ppf == 0 || res.hdr.video_latents == 0) {
        if (err) *err = "invalid h3lat dimensions";
        return false;
    }
    const uint64_t v_elems = (uint64_t)res.hdr.video_latents * (uint64_t)res.hdr.ppf *
                             (uint64_t)kH3PatchVals;
    const uint64_t a_elems = (uint64_t)kH3AudioCh * (uint64_t)res.hdr.audio_steps *
                             (uint64_t)kH3AudioC;
    if (v_elems > (uint64_t)std::numeric_limits<size_t>::max() / 2 ||
        a_elems > (uint64_t)std::numeric_limits<size_t>::max() / 2) {
        if (err) *err = "h3lat element count overflow";
        return false;
    }
    const uint64_t payload_bytes = (v_elems + a_elems) * 2;
    if (payload_bytes != (uint64_t)(nbytes - kH3LatHeaderSize)) {
        if (err) *err = "h3lat payload length mismatch";
        return false;
    }

    res.video.resize((size_t)v_elems);
    res.audio.resize((size_t)a_elems);
    const uint8_t* p = bytes + kH3LatHeaderSize;
    for (size_t i = 0; i < (size_t)v_elems; ++i, p += 2) {
        res.video[i] = get_u16_le(p);
    }
    for (size_t i = 0; i < (size_t)a_elems; ++i, p += 2) {
        res.audio[i] = get_u16_le(p);
    }
    *out = std::move(res);
    return true;
}

bool write_h3_latent_file(const std::string& path, const uint8_t* bytes, size_t nbytes,
                          std::string* err) {
    if (!bytes && nbytes > 0) {
        if (err) *err = "null bytes";
        return false;
    }
    std::error_code ec;
    const std::filesystem::path p(path);
    if (!p.parent_path().empty()) {
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            if (err) *err = "create_directories failed: " + ec.message();
            return false;
        }
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            if (err) *err = "failed to open temp latent file for write: " + tmp;
            return false;
        }
        if (nbytes > 0) {
            f.write(reinterpret_cast<const char*>(bytes), (std::streamsize)nbytes);
        }
        f.flush();
        if (!f) {
            if (err) *err = "failed writing latent file: " + tmp;
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        if (err) *err = "failed renaming latent file: " + ec.message();
        return false;
    }
    return true;
}

bool read_h3_latent_file(const std::string& path, H3Latent* out, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "cannot open latent file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < (std::streamoff)kH3LatHeaderSize) {
        if (err) *err = "latent file smaller than header: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t)sz);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        if (err) *err = "failed reading latent file: " + path;
        return false;
    }
    return decode_h3_latent(raw.data(), raw.size(), out, err);
}

bool parse_noise_fade(const char* s, int32_t* out_fade) {
    if (!out_fade) return false;
    if (!s || !*s) {
        *out_fade = H3_NOISE_FADE_LINEAR;
        return true;
    }
    const std::string v = lower_ascii(trim_ascii(s));
    if (v == "linear" || v == "0") { *out_fade = H3_NOISE_FADE_LINEAR; return true; }
    if (v == "ease" || v == "1") { *out_fade = H3_NOISE_FADE_EASE; return true; }
    if (v == "none" || v == "flat" || v == "2") { *out_fade = H3_NOISE_FADE_NONE; return true; }
    return false;
}

bool parse_keystone_placement(const char* s, int32_t* out_place) {
    if (!out_place) return false;
    if (!s || !*s) {
        *out_place = H3_KEYSTONE_PLACE_FRAME0;
        return true;
    }
    const std::string v = lower_ascii(trim_ascii(s));
    if (v == "frame0" || v == "front" || v == "first") {
        *out_place = H3_KEYSTONE_PLACE_FRAME0;
        return true;
    }
    if (v == "none" || v == "off") {
        *out_place = H3_KEYSTONE_PLACE_NONE;
        return true;
    }
    if (v == "first_held") {
        *out_place = H3_KEYSTONE_PLACE_FIRST_HELD;
        return true;
    }
    if (v == "last_held") {
        *out_place = H3_KEYSTONE_PLACE_LAST_HELD;
        return true;
    }
    int32_t idx = -1;
    if (parse_nonneg_int(v, &idx)) {
        *out_place = idx;
        return true;
    }
    return false;
}

bool parse_keystone_blocks(const char* s, uint64_t* out_mask) {
    if (!out_mask) return false;
    if (!s || !*s) {
        *out_mask = kGeiruLightingBlockMask;
        return true;
    }
    const std::string v = lower_ascii(trim_ascii(s));
    if (v.empty() || v == "lighting blocks" || v == "lighting_blocks" || v == "lighting") {
        *out_mask = kGeiruLightingBlockMask;
        return true;
    }
    if (v == "all") {
        *out_mask = kGeiruAllBlockMask;
        return true;
    }
    if (v == "none" || v == "off") {
        *out_mask = 0;
        return true;
    }
    /* Collapse whitespace around hyphens so "31 - 33 , 36-44, 47" parses as Geiru's parse_blocks. */
    std::string norm;
    norm.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] == '-') {
            while (!norm.empty() && (norm.back() == ' ' || norm.back() == '\t')) norm.pop_back();
            norm.push_back('-');
            while (i + 1 < v.size() && (v[i + 1] == ' ' || v[i + 1] == '\t')) ++i;
        } else {
            norm.push_back(v[i]);
        }
    }
    uint64_t mask = 0;
    size_t i = 0;
    while (i < norm.size()) {
        while (i < norm.size() && (norm[i] == ',' || norm[i] == ';' ||
                                   norm[i] == ' ' || norm[i] == '\t' ||
                                   norm[i] == '\r' || norm[i] == '\n'))
            ++i;
        if (i >= norm.size()) break;
        size_t j = i;
        while (j < norm.size() && norm[j] != ',' && norm[j] != ';' &&
               norm[j] != ' ' && norm[j] != '\t' && norm[j] != '\r' && norm[j] != '\n')
            ++j;
        const std::string part = norm.substr(i, j - i);
        i = j;
        const size_t dash = part.find('-');
        if (dash != std::string::npos) {
            if (part.find('-', dash + 1) != std::string::npos) return false;
            int32_t a = -1, b = -1;
            if (!parse_nonneg_int(part.substr(0, dash), &a) ||
                !parse_nonneg_int(part.substr(dash + 1), &b))
                return false;
            if (a > 49 || b > 49) return false;
            const int32_t lo = std::min(a, b), hi = std::max(a, b);
            for (int32_t blk = lo; blk <= hi; ++blk) mask |= (1ULL << blk);
        } else {
            int32_t a = -1;
            if (!parse_nonneg_int(part, &a) || a > 49) return false;
            mask |= (1ULL << a);
        }
    }
    if (mask == 0) return false;
    *out_mask = mask;
    return true;
}

bool parse_keystone_take_from(const char* s, int32_t* out_mode) {
    if (!out_mode) return false;
    if (!s || !*s) {
        *out_mode = H3_KEYSTONE_TAKE_CONTEXT_SLICE;
        return true;
    }
    const std::string v = lower_ascii(trim_ascii(s));
    if (v.empty() || v == "context_slice" || v == "context slice" || v == "context") {
        *out_mode = H3_KEYSTONE_TAKE_CONTEXT_SLICE;
        return true;
    }
    if (v.rfind("whole", 0) == 0) {
        *out_mode = H3_KEYSTONE_TAKE_WHOLE_PIE;
        return true;
    }
    return false;
}

float quantize_mask(float m, int32_t levels) {
    if (!(m > 0.0f)) return 0.0f;            /* NaN and <= 0: locked */
    if (m >= 1.0f || levels <= 0) return m >= 1.0f ? 1.0f : m;
    return std::round(m * (float)levels) / (float)levels;
}

int32_t h3_frames_of(int32_t n_latents) {
    /* A 17-frame block is 5 latents of 1, 4, 4, 4, 4 frames (nodes.py FRAME_PER_TOKEN). */
    if (n_latents <= 0) return 0;
    const int32_t r = n_latents % 5;
    return 17 * (n_latents / 5) + (r == 0 ? 0 : 1 + 4 * (r - 1));
}

int32_t h3_latents_in(int32_t frames) {
    if (frames <= 0) return 0;
    const int32_t full = frames / 17, r = frames % 17;
    return 5 * full + (r == 0 ? 0 : 1 + (r - 1) / 4);
}

int32_t h3_audio_steps(int32_t frames, int32_t fps) {
    const double f = (double)(fps > 0 ? fps : 24);
    return (int32_t)std::llround((double)frames * 40.0 / f);
}

void geiru_window(int32_t v_hold, int32_t v_dst0, bool keystone, int32_t key_dst,
                  int32_t* lo, int32_t* n) {
    int32_t a = INT32_MAX, b = -1;
    if (v_hold > 0) { a = v_dst0; b = v_dst0 + v_hold; }
    if (keystone && key_dst >= 0) { a = std::min(a, key_dst); b = std::max(b, key_dst + 1); }
    if (b < 0) { *lo = 0; *n = 0; return; }
    *lo = a;
    *n = b - a;
}

namespace {
int32_t distinct_held_levels(const std::vector<float>& m) {
    std::vector<float> seen;
    for (float v : m) {
        if (!(v < 1.0f)) continue;
        if (std::find(seen.begin(), seen.end(), v) == seen.end()) seen.push_back(v);
    }
    return (int32_t)seen.size();
}
}  /* namespace */

bool compute_geiru_plan(const H3GeiruInput& in, H3GeiruPlan* out, std::string* err) {
    if (!out) return false;
    auto fail = [&](const char* why) {
        if (err) *err = why;
        return false;
    };
    H3GeiruPlan p;
    if (in.cur_video_latents <= 0 || in.cur_ppf <= 0 || in.cur_audio_steps < 0)
        return fail("invalid current video geometry");
    if (in.overlap_frames < 0 || in.drop_last < 0 || in.drop_first < 0 ||
        in.audio_drop_last < 0 || in.audio_feather_ticks < 0)
        return fail("negative overlap or drop parameter");

    p.vmask.assign((size_t)in.cur_video_latents, 1.0f);
    p.amask.assign((size_t)in.cur_audio_steps, 1.0f);

    /* ---- Geiru Context (nodes.py _anchor): the previous clip's last overlap frames held at the
     * start of this one, whole 17-frame blocks dropped from either end of the window. */
    if (in.has_prev && in.overlap_frames > 0) {
        if (in.prev_ppf != in.cur_ppf || in.prev_video_latents <= 0)
            return fail("prev_latent spatial size (ppf) does not match this request");
        const int32_t Ls = h3_frames_of(in.prev_video_latents);
        const int32_t Lt = h3_frames_of(in.cur_video_latents);
        const int32_t ov = in.overlap_frames;
        int32_t f = ov - (((ov - Ls) % 17) + 17) % 17;   /* the window starts on a block */
        f = std::max(0, std::min(f, Ls));
        const int32_t F_all = std::min({ f, Lt, Ls });
        const int32_t kf = in.drop_first / 17, kb = in.drop_last / 17;
        const int32_t F = F_all - 17 * (kf + kb);
        const int32_t n = h3_latents_in(F_all) - 5 * (kf + kb);
        if (F <= 0 || n <= 0)
            return fail("nothing to hold: overlap_frames is below one 17-frame block + 5 after "
                        "drop_first / drop_last");
        p.aligned_ov_frames = F_all;
        p.v_ov_latents = h3_latents_in(F_all);
        p.v_dst0 = 5 * kf;
        p.v_src0 = 5 * ((Ls - F_all) / 17) + 5 * kf;
        p.v_hold = n;
        if (p.v_src0 + n > in.prev_video_latents || p.v_dst0 + n > in.cur_video_latents)
            return fail("held video latents exceed a latent's length");
        for (int32_t k = 0; k < n; ++k) p.vmask[(size_t)(p.v_dst0 + k)] = 0.0f;

        /* The soundtrack over the whole overlap from this clip's frame 0, less audio_drop_last
         * frames, whatever drop_first / drop_last do to the video. */
        const int32_t want = F_all - in.audio_drop_last;
        if (in.hold_audio && in.prev_audio_steps > 0 && in.cur_audio_steps > 0 && want > 0) {
            const int32_t src0 = h3_audio_steps(Ls - F_all, in.fps);
            int32_t at = std::min(h3_audio_steps(want, in.fps), in.cur_audio_steps);
            at = std::min(at, in.prev_audio_steps - src0);
            if (at > 0 && src0 >= 0) {
                p.a_src0 = src0;
                p.a_dst0 = 0;
                p.a_hold = at;
                for (int32_t k = 0; k < at; ++k) p.amask[(size_t)k] = 0.0f;
                /* _feather: a half-cosine release over the run's last ticks, highest next to the
                 * free side. */
                const int32_t ticks = std::min(in.audio_feather_ticks, at);
                for (int32_t k = 0; k < ticks; ++k) {
                    const double t = (double)(ticks - k) / (double)(ticks + 1);
                    const float v = (float)(0.5 - 0.5 * std::cos(3.14159265358979323846 * t));
                    p.amask[(size_t)(at - 1 - k)] = quantize_mask(v, kGeiruAudioLevels);
                }
            }
        }
    }

    /* ---- Geiru Context Noise (clown_context_noise.py _ramp): the held latents get part of the
     * current noise, most at the start of the held context, none at the join. Write exact floats
     * first; fall back to 1/K quantization after the keystone 0.0f lock only if combined video +
     * audio held levels exceed the 8-cell extra modulation budget. */
    std::vector<std::pair<int32_t, float>> noise_raw;
    if (in.degradation_protection != 0 && in.context_noise_strength > 0.0f && p.v_hold > 0) {
        const float strength = clamp01(in.context_noise_strength);
        std::vector<int32_t> held;
        for (int32_t k = 0; k < p.v_hold; ++k) held.push_back(p.v_dst0 + k);
        if (in.context_noise_skip_first != 0 && held.front() == 0) held.erase(held.begin());
        const int32_t n = (int32_t)held.size();
        for (int32_t i = 0; i < n; ++i) {
            const float pos = (float)i / (float)std::max(1, n - 1);
            float w = 1.0f - pos;
            if (in.context_noise_fade == H3_NOISE_FADE_EASE) w = w * w;
            else if (in.context_noise_fade == H3_NOISE_FADE_NONE) w = 1.0f;
            const float m = strength * w;
            if (m <= 0.0f) continue;
            p.vmask[(size_t)held[(size_t)i]] = m;
            noise_raw.emplace_back(held[(size_t)i], m);
        }
    }

    /* ---- Geiru Keystone (clown_keyframe.py): the source clip's latent 0 locked into this shot's
     * latent 0 (or another slot); a held latent it covers is put back after sampling. */
    if (in.has_keystone && in.degradation_protection != 0 &&
        in.keystone_placement != H3_KEYSTONE_PLACE_NONE) {
        if (in.keystone_ppf != in.cur_ppf || in.keystone_video_latents <= 0)
            return fail("keystone_latent spatial size (ppf) does not match this request");
        int32_t dst = 0;
        if (in.keystone_placement == H3_KEYSTONE_PLACE_FIRST_HELD)
            dst = p.v_hold > 0 ? p.v_dst0 : 0;
        else if (in.keystone_placement == H3_KEYSTONE_PLACE_LAST_HELD)
            dst = p.v_hold > 0 ? p.v_dst0 + p.v_hold - 1 : 0;
        else if (in.keystone_placement >= 0)
            dst = in.keystone_placement;
        else
            return fail("unknown keystone_placement");
        if (dst >= in.cur_video_latents) return fail("keystone_placement is past the last latent");
        p.keystone_active = true;
        p.keystone_src_idx = 0;
        p.keystone_dst_idx = dst;
        p.save_key_orig = p.v_hold > 0 && dst >= p.v_dst0 && dst < p.v_dst0 + p.v_hold;
        p.vmask[(size_t)dst] = 0.0f;
    }

    /* Keep exact Context Noise masks when combined held levels fit inside the 8 extra modulation
     * cells (kGeiruMaxCells - kMaxSegs); quantize Context Noise entries on overflow. */
    const int32_t kMaxExtraCells = kGeiruMaxCells - 8;
    if (!noise_raw.empty() &&
        distinct_held_levels(p.vmask) + distinct_held_levels(p.amask) > kMaxExtraCells) {
        for (const auto& kv : noise_raw) {
            if (p.keystone_active && kv.first == p.keystone_dst_idx) continue;
            p.vmask[(size_t)kv.first] = quantize_mask(kv.second, kGeiruVideoLevels);
        }
    }

    geiru_window(p.v_hold, p.v_dst0, p.keystone_active, p.keystone_dst_idx, &p.win_lo, &p.win_n);
    if (p.win_n > kGeiruMaxHeldLatents)
        return fail("the held context and keystone span more than 17 latents (56 frames); "
                    "lower overlap_frames or raise drop_first");
    p.v_levels = distinct_held_levels(p.vmask);
    p.a_levels = distinct_held_levels(p.amask);

    /* ---- Geiru Keystone Attention (keystone_attention.py): balance keystone latent 0 against
     * held context latents (vmask < 0.5) on selected DiT blocks. */
    if (!std::isfinite(in.keystone_balance) || in.keystone_balance < 0.0f ||
        in.keystone_balance > 1000.0f)
        return fail("keystone_balance must be a finite number in 0..1000");
    if (in.keystone_take_from != H3_KEYSTONE_TAKE_CONTEXT_SLICE &&
        in.keystone_take_from != H3_KEYSTONE_TAKE_WHOLE_PIE)
        return fail("unknown keystone_take_from mode");
    const bool want_ks = in.degradation_protection != 0 && p.keystone_active &&
                         std::fabs(in.keystone_balance - 1.0f) >= 1e-6f &&
                         in.keystone_block_mask != 0;
    if (want_ks) {
        if (p.keystone_dst_idx != 0)
            return fail("keystone attention requires keystone_placement at frame 0 "
                        "(keystone_dst_idx == 0)");
        int32_t ci_min = INT32_MAX, ci_max = -1;
        for (int32_t k = 0; k < p.v_hold; ++k) {
            const int32_t t = p.v_dst0 + k;
            if (t != 0 && p.vmask[(size_t)t] < 0.5f) {
                ci_min = std::min(ci_min, t);
                ci_max = std::max(ci_max, t);
            }
        }
        if (p.vmask[0] < 0.5f && ci_min <= ci_max) {
            p.keystone_attn_active = true;
            p.keystone_ki_lo = 0;
            p.keystone_ki_hi = 1;
            p.keystone_ci_lo = ci_min;
            p.keystone_ci_hi = ci_max + 1;
            p.keystone_balance = in.keystone_balance;
            p.keystone_block_mask = in.keystone_block_mask;
            p.keystone_take_from = in.keystone_take_from;
        }
    }
    *out = std::move(p);
    return true;
}

bool build_geiru_mod_layout(const int32_t* base_bound, int32_t ng_base,
                            const int32_t* base_col, int32_t n_base_cells,
                            int32_t audio_start, int32_t audio_steps,
                            int32_t video_start, int32_t video_latents, int32_t ppf,
                            const float* vmask, const float* amask,
                            float sig_v, float sig_a, float pin_v, float pin_a,
                            int32_t max_cells, int32_t max_groups,
                            H3GeiruModLayout* out) {
    if (!base_bound || !base_col || ng_base <= 0 || !out || ppf <= 0) return false;
    H3GeiruModLayout res;
    std::vector<int32_t> amd, vmd;     /* extra cells, a modality each */
    std::vector<float>   at, vt;
    bool ok = true;
    auto cell_of = [&](bool audio, float m) -> int32_t {
        std::vector<float>& ts = audio ? at : vt;
        const float sig = audio ? sig_a : sig_v, pin = audio ? pin_a : pin_v;
        const float t = std::max(0.0f, std::min(pin, 1.0f - m * sig));
        for (size_t i = 0; i < ts.size(); ++i)
            if (ts[i] == t) return (int32_t)i | (audio ? 0x40000000 : 0);
        ts.push_back(t);
        (audio ? amd : vmd).push_back(audio ? kGeiruMdAudio : kGeiruMdVideo);
        return (int32_t)(ts.size() - 1) | (audio ? 0x40000000 : 0);
    };
    /* Cells are tagged first (bit 30 audio, bit 29 video) and numbered once both counts are known,
     * so the audio cells come first. */
    std::vector<int32_t> bound, col;
    auto emit = [&](int32_t s, int32_t e, int32_t c) {
        if (e <= s) return;
        if (!col.empty() && col.back() == c && bound.back() == s) {
            bound.back() = e;
            return;
        }
        if (bound.empty()) bound.push_back(s);
        else if (bound.back() != s) { ok = false; return; }
        bound.push_back(e);
        col.push_back(c);
    };
    const int32_t a0 = audio_start, a1 = audio_start + 2 * audio_steps;
    const int32_t v0 = video_start, v1 = video_start + video_latents * ppf;
    for (int32_t g = 0; g < ng_base && ok; ++g) {
        const int32_t s = base_bound[g], e = base_bound[g + 1], base = base_col[g];
        int32_t r = s;
        while (r < e && ok) {
            if (amask && audio_steps > 0 && r >= a0 && r < a1) {
                const float m = amask[(r - a0) % audio_steps];
                const int32_t end = r + 1;
                emit(r, end, m < 1.0f ? cell_of(true, m) : base);
                r = end;
            } else if (vmask && video_latents > 0 && r >= v0 && r < v1) {
                const int32_t f = (r - v0) / ppf;
                const int32_t end = std::min(e, v0 + (f + 1) * ppf);
                const float m = vmask[f];
                emit(r, end, m < 1.0f ? (cell_of(false, m) | 0x20000000) : base);
                r = end;
            } else {
                int32_t end = e;
                if (r < a0) end = std::min(end, a0);
                if (r < v0) end = std::min(end, v0);
                emit(r, end, base);
                r = end;
            }
        }
    }
    if (!ok || col.empty()) return false;
    const int32_t na = (int32_t)at.size(), nv = (int32_t)vt.size();
    if (n_base_cells + na + nv > max_cells || (int32_t)col.size() > max_groups) return false;
    for (int32_t& c : col) {
        if (c & 0x40000000) c = n_base_cells + (c & 0x0FFFFFFF);
        else if (c & 0x20000000) c = n_base_cells + na + (c & 0x0FFFFFFF);
    }
    res.has_extra = na + nv > 0;
    res.n_extra_a = na;
    res.bound = std::move(bound);
    res.col = std::move(col);
    res.extra_md = amd;
    res.extra_md.insert(res.extra_md.end(), vmd.begin(), vmd.end());
    res.extra_teff = at;
    res.extra_teff.insert(res.extra_teff.end(), vt.begin(), vt.end());
    *out = std::move(res);
    return true;
}

} /* namespace rad_h3 */
