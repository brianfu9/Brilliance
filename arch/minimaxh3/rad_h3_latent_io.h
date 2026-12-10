#pragma once
/* rad_h3_latent_io.h -- the .h3lat latent file and the Geiru carry plan (held context latents,
 * context noise, keystone lock), shared by the HTTP server, the video driver and the minimaxh3
 * plugin. Pure host code.
 *
 * .h3lat (version 1): a 40-byte little-endian header ("H3LT", version, width, height, chunks, ppf,
 * video_latents, audio_steps, fps, dtype) and then bf16 payload: the video latent patch-folded
 * [video_latents, ppf, 96] (the DiT's own rows), then the soundtrack channel-first
 * [2, audio_steps, 32] (the lane's b_astate rows).
 *
 * Mask quantization (the modulation table budget). A held row with mask m is told the timestep
 * t_eff = min(pin, 1 - m * sigma) (sigma 1 -> 0, t = 1 - sigma; pins kVideoPin / kAudioPin) and is
 * re-imposed after every step to x = (1 - m sigma_next) clean + m sigma_next eps. Every distinct
 * (modality, t_eff) needs one modulation cell for the active step, and the plugin's per-step table
 * holds kGeiruMaxCells cells in all (about 3.08 MiB a cell on H3). So every mask is quantized once,
 * in compute_geiru_plan, to m_q = round(m * K) / K with K = kGeiruVideoLevels for video and
 * kGeiruAudioLevels for audio: m_q 0 locks the row clean, m_q 1 frees it (it is not held), and the
 * K - 1 levels between are partial. That is at most K distinct held levels a modality (5 video,
 * 3 audio), 8 extra cells, so the base cells (3 plain, at most kMaxSegs = 8 with references) plus
 * the extra cells never pass 16. The SAME quantized mask drives the timestep and the re-impose. */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rad_h3 {

constexpr char     kH3LatMagic[4]   = { 'H', '3', 'L', 'T' };
constexpr uint32_t kH3LatMagicLe    = 0x544C3348u; /* "H3LT" little-endian */
constexpr uint32_t kH3LatVersion    = 1u;
constexpr uint32_t kH3LatDtypeBf16  = 1u;
constexpr size_t   kH3LatHeaderSize = 40;
constexpr int64_t  kH3PatchVals     = 96;
constexpr int64_t  kH3AudioCh       = 2;
constexpr int64_t  kH3AudioC        = 32;

/* The Geiru budget (see the file comment). */
constexpr int32_t kGeiruVideoLevels    = 5;   /* video masks in steps of 1/5 */
constexpr int32_t kGeiruAudioLevels    = 3;   /* audio masks in steps of 1/3 */
constexpr int32_t kGeiruMaxCells       = 16;  /* base + extra modulation cells, one step */
/* The latent frames a lane's clean/noise carry holds: the held context plus a keystone latent,
 * from the first to the last of them. 17 latents = three 17-frame blocks + 5 (56 frames). */
constexpr int32_t kGeiruMaxHeldLatents = 17;
/* The clean pins: the timestep a fully held row is told (as the references' keyframes are). */
constexpr float   kGeiruVideoPin       = 0.999f;
constexpr float   kGeiruAudioPin       = 1.0f;
/* The modulation modalities (minimaxh3 kSegMod): video 0, audio 2. */
constexpr int32_t kGeiruMdVideo        = 0;
constexpr int32_t kGeiruMdAudio        = 2;

enum H3NoiseFade : int32_t {
    H3_NOISE_FADE_LINEAR = 0,   /* Geiru Context Noise "linear": w = 1 - pos */
    H3_NOISE_FADE_EASE   = 1,   /* "ease": w = (1 - pos)^2 */
    H3_NOISE_FADE_NONE   = 2,   /* flat: w = 1 on every held latent */
};

enum H3KeystonePlacement : int32_t {
    H3_KEYSTONE_PLACE_FRAME0     = 0,
    H3_KEYSTONE_PLACE_NONE       = -1,
    H3_KEYSTONE_PLACE_FIRST_HELD = -2,
    H3_KEYSTONE_PLACE_LAST_HELD  = -3,
};

enum H3KeystoneTakeFrom : int32_t {
    H3_KEYSTONE_TAKE_CONTEXT_SLICE = 0,
    H3_KEYSTONE_TAKE_WHOLE_PIE     = 1,
};

/* Geiru 1.1.38 lighting blocks (31-33, 36-44, 47): the 13 H3 DiT blocks that carry brightness. */
constexpr uint64_t kGeiruLightingBlockMask =
    (1ULL << 31) | (1ULL << 32) | (1ULL << 33) |
    (1ULL << 36) | (1ULL << 37) | (1ULL << 38) | (1ULL << 39) | (1ULL << 40) |
    (1ULL << 41) | (1ULL << 42) | (1ULL << 43) | (1ULL << 44) |
    (1ULL << 47);
constexpr uint64_t kGeiruAllBlockMask = (1ULL << 50) - 1ULL;

struct H3LatentHeader {
    uint32_t magic_le      = kH3LatMagicLe;
    uint32_t version       = kH3LatVersion;
    uint32_t width         = 0;
    uint32_t height        = 0;
    uint32_t chunks        = 0;
    uint32_t ppf           = 0;
    uint32_t video_latents = 0;
    uint32_t audio_steps   = 0;
    uint32_t fps           = 24;
    uint32_t dtype         = kH3LatDtypeBf16;
};

struct H3Latent {
    H3LatentHeader        hdr{};
    std::vector<uint16_t> video; /* [video_latents, ppf, 96] bf16, patch-folded */
    std::vector<uint16_t> audio; /* [2, audio_steps, 32] bf16, channel-first */
};

uint16_t f32_to_bf16(float x);
float    bf16_to_f32(uint16_t x);

/* The payload's bf16 element count for a header: video then audio. */
size_t h3_latent_payload_elems(const H3LatentHeader& hdr);
/* Writes the 40 header bytes. */
void   put_h3_latent_header(const H3LatentHeader& hdr, uint8_t* dst);

/* A file from f32 latents (the lane's rows) or from bf16 payload already in file order. */
bool encode_h3_latent(const H3LatentHeader& hdr, const float* vstate_f32,
                      const float* astate_f32, std::vector<uint8_t>* out_bytes,
                      std::string* err = nullptr);
bool encode_h3_latent_bf16(const H3LatentHeader& hdr, const uint16_t* payload,
                           std::vector<uint8_t>* out_bytes, std::string* err = nullptr);

bool decode_h3_latent(const uint8_t* bytes, size_t nbytes, H3Latent* out,
                      std::string* err = nullptr);

bool write_h3_latent_file(const std::string& path, const uint8_t* bytes, size_t nbytes,
                          std::string* err = nullptr);

bool read_h3_latent_file(const std::string& path, H3Latent* out,
                         std::string* err = nullptr);

bool parse_noise_fade(const char* s, int32_t* out_fade);
bool parse_keystone_placement(const char* s, int32_t* out_place);
bool parse_keystone_blocks(const char* s, uint64_t* out_mask);
bool parse_keystone_take_from(const char* s, int32_t* out_mode);

/* m quantized to a multiple of 1 / levels in [0, 1] (the file comment). */
float quantize_mask(float m, int32_t levels);

/* Video frames of n latents (H3: 17-frame blocks of 5 latents, 1 + 4 + 4 + 4 + 4) and the latents of `frames` frames
 * starting on a 17-frame block boundary (Geiru nodes.py _frames_of / _latents_in). */
int32_t h3_frames_of(int32_t n_latents);
int32_t h3_latents_in(int32_t frames);
/* Video frames -> 40 Hz audio steps, rounded as H3 allocates the grid. */
int32_t h3_audio_steps(int32_t frames, int32_t fps);

struct H3GeiruInput {
    bool    has_prev               = false;
    int32_t prev_video_latents     = 0;
    int32_t prev_audio_steps       = 0;
    int32_t prev_ppf               = 0;
    bool    has_keystone           = false;
    int32_t keystone_video_latents = 0;
    int32_t keystone_ppf           = 0;

    int32_t cur_video_latents      = 0;
    int32_t cur_audio_steps        = 0;
    int32_t cur_ppf                = 0;
    int32_t fps                    = 24;

    /* Geiru Context: the overlap in video frames (aligned down to a block start), whole 17-frame
     * blocks dropped from its end and start, the soundtrack held over the whole overlap less
     * audio_drop_last FRAMES, its last audio_feather_ticks steps eased back in. */
    int32_t overlap_frames         = 0;
    int32_t drop_last              = 0;
    int32_t drop_first             = 0;
    int32_t hold_audio             = 0;
    int32_t audio_drop_last        = 0;
    int32_t audio_feather_ticks    = 0;

    /* Geiru Context's switch for Context Noise and Keystone (Geiru's default: on). */
    int32_t degradation_protection = 1;
    float   context_noise_strength = 0.0f;
    int32_t context_noise_fade     = H3_NOISE_FADE_LINEAR;
    int32_t context_noise_skip_first = 1;

    int32_t  keystone_placement     = H3_KEYSTONE_PLACE_FRAME0;
    float    keystone_balance       = 1.0f;
    uint64_t keystone_block_mask    = kGeiruLightingBlockMask;
    int32_t  keystone_take_from     = H3_KEYSTONE_TAKE_CONTEXT_SLICE;
};

struct H3GeiruPlan {
    int32_t aligned_ov_frames = 0;
    int32_t v_ov_latents      = 0;
    int32_t v_src0            = 0;
    int32_t v_dst0            = 0;
    int32_t v_hold            = 0;

    int32_t a_src0            = 0;
    int32_t a_dst0            = 0;
    int32_t a_hold            = 0;

    bool    keystone_active   = false;
    int32_t keystone_src_idx  = 0;   /* the source clip's latent 0 */
    int32_t keystone_dst_idx  = 0;
    bool    save_key_orig     = false;   /* the keystone covers a held latent: put it back after */

    bool     keystone_attn_active = false;
    int32_t  keystone_ki_lo       = 0;
    int32_t  keystone_ki_hi       = 0;
    int32_t  keystone_ci_lo       = 0;
    int32_t  keystone_ci_hi       = 0;
    float    keystone_balance     = 1.0f;
    uint64_t keystone_block_mask  = 0;
    int32_t  keystone_take_from   = H3_KEYSTONE_TAKE_CONTEXT_SLICE;

    /* The latents the lane's carry holds: [win_lo, win_lo + win_n), every latent with vmask < 1. */
    int32_t win_lo            = 0;
    int32_t win_n             = 0;
    /* Distinct held mask levels (< 1) a modality: the extra modulation cells the plan needs. */
    int32_t v_levels          = 0;
    int32_t a_levels          = 0;

    std::vector<float> vmask; /* cur_video_latents, quantized; 0 = clean lock, 1 = free */
    std::vector<float> amask; /* cur_audio_steps,   quantized; 0 = clean lock, 1 = free */
};

bool compute_geiru_plan(const H3GeiruInput& in, H3GeiruPlan* out,
                        std::string* err = nullptr);

/* The held window of a batch's host fields, as the plugin sees them (the same rule as the plan's
 * win_lo / win_n): the held video run and the keystone latent. */
void geiru_window(int32_t v_hold, int32_t v_dst0, bool keystone, int32_t key_dst,
                  int32_t* lo, int32_t* n);

struct H3GeiruModLayout {
    bool                 has_extra = false;
    int32_t              n_extra_a = 0;
    std::vector<int32_t> bound;      /* ng + 1 */
    std::vector<int32_t> col;        /* ng */
    std::vector<int32_t> extra_md;   /* n_extra: the first n_extra_a audio (2), then video (0) */
    std::vector<float>   extra_teff; /* n_extra */
};

/* The step's modulation groups: the base groups [base_bound, base_col] split wherever a row of the
 * soundtrack ([audio_start, audio_start + 2 audio_steps), channel-first) or the video
 * ([video_start, video_start + video_latents ppf)) has a quantized mask below 1, those rows reading
 * extra cells n_base_cells.. at t_eff = min(pin, 1 - m sigma). False when the cells pass max_cells or
 * the groups max_groups. */
bool build_geiru_mod_layout(const int32_t* base_bound, int32_t ng_base,
                            const int32_t* base_col, int32_t n_base_cells,
                            int32_t audio_start, int32_t audio_steps,
                            int32_t video_start, int32_t video_latents, int32_t ppf,
                            const float* vmask, const float* amask,
                            float sig_v, float sig_a, float pin_v, float pin_a,
                            int32_t max_cells, int32_t max_groups,
                            H3GeiruModLayout* out);

} /* namespace rad_h3 */
