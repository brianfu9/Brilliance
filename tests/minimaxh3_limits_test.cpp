/* Deployment bounds without allocating weights or touching a GPU. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/minimaxh3/minimaxh3.cpp"
#include "../arch/minimaxh3/rad_h3_latent_io.cpp"
#include "../arch/minimaxh3/rad_ref2va_pack.cpp"
#include "../arch/minimaxh3/rad_vae_geom.cpp"

#include <cstdlib>

/* Portable environment overrides (tests/arch_test.cpp's Tp2PipelineEnv does the same on
 * Windows). */
#ifdef _WIN32
static void env_set(const char* name, const char* value) { _putenv_s(name, value); }
static void env_unset(const char* name) { _putenv_s(name, ""); }
#else
static void env_set(const char* name, const char* value) { setenv(name, value, 1); }
static void env_unset(const char* name) { unsetenv(name); }
#endif

TEST(h3_output_limits_cover_every_accepted_canvas) {
    using namespace minimaxh3;
    for (const int64_t requested : {int64_t(256 * 256), int64_t(864 * 480), int64_t(kMaxArea), INT64_MAX}) {
        const int64_t area = video_area(requested);
        REQUIRE(area <= kMaxArea);
        const int64_t cap = max_tiles(area);
        REQUIRE(cap > 0);
        for (int64_t width = kMinSide; width <= area / kMinSide; width += kMult) {
            for (int64_t height = kMinSide; height <= area / width; height += kMult) {
                if (!size_ok(width, height, area)) continue;
                CHECK(tiles_of(height / kScale, width / kScale) <= cap);
                CHECK((height / kMult) * (width / kMult) * max_lat_frames() <= max_video_rows(area));
            }
        }
    }
    CHECK_EQ(video_area(0), kMaxArea);
    CHECK_EQ(video_area(-1), kMaxArea);
    CHECK(max_tiles(864 * 480) < max_tiles(kMaxArea));
}

TEST(h3_shorter_clips_reduce_the_required_step_budget) {
    using namespace minimaxh3;
    for (int64_t chunks = kMinChunks; chunks < kMaxChunks; ++chunks)
        CHECK(max_step_rows(864 * 480, chunks) < max_step_rows(864 * 480, chunks + 1));
}

TEST(h3_probe_reports_deployment_bounds_and_rejects_impossible_canvases) {
    RadModelMeta meta{};
    RadArchProbe baseline{};
    REQUIRE_EQ(minimaxh3::probe(&meta, &baseline), RAD_OK);
    CHECK_EQ(baseline.gen_video, 1);
    CHECK(baseline.gen_rows > 0);
    RadArchProbe capped{};
    capped.gen_max_pixels = 864 * 480;
    REQUIRE_EQ(minimaxh3::probe(&meta, &capped), RAD_OK);
    CHECK(capped.gen_rows < baseline.gen_rows);
    // The planner must cover complete video passes, independently of tensor-parallel rank count.
    CHECK(capped.gen_rows >= minimaxh3::max_tiles(864 * 480) * minimaxh3::kPeriod);
    CHECK(capped.gen_rows >= minimaxh3::max_step_rows(864 * 480));
    for (const int64_t area : {int64_t(1), int64_t(256 * 256 - 1)}) {
        RadArchProbe impossible{};
        impossible.gen_max_pixels = area;
        CHECK_EQ(minimaxh3::probe(&meta, &impossible), RAD_E_INVAL);
    }
    RadArchProbe excessive{};
    excessive.gen_max_pixels = INT64_MAX;
    REQUIRE_EQ(minimaxh3::probe(&meta, &excessive), RAD_OK);
    CHECK_EQ(excessive.gen_rows, baseline.gen_rows);
    CHECK_EQ(minimaxh3::probe(nullptr, &baseline), RAD_E_INVAL);
    CHECK_EQ(minimaxh3::probe(&meta, nullptr), RAD_E_INVAL);
}
namespace {
RadVideoGenDecl recorded_video{};
int recorded_video_calls = 0;

std::string repeated_values(int count, int value) {
    std::string out = "[";
    for (int i = 0; i < count; ++i) out += (i ? "," : "") + std::to_string(value);
    return out + "]";
}
MetaKV h3_fixture() {
    RadModelMeta base{};
    base.arch_id = "minimaxh3"; base.name = "synthetic-h3-limits";
    base.n_layers = 51; base.n_embd = 256; base.n_head = 2; base.n_head_kv = 2;
    base.head_dim = 128; base.n_ff = 256; base.n_vocab = 256;
    base.n_ctx_train = 32768; base.rms_eps = 1e-6; base.rope_theta = 10000;
    MetaKV meta(base);
    meta.set("pipeline._class_name", "MiniMaxH3Pipeline")
        .set("transformer.in_channels", "24").set("transformer.audio_in_channels", "32")
        .set("transformer.rope_freq_dim", "16").set("transformer.num_layers", "1")
        .set("transformer.hidden_size", "256").set("transformer.text_dim", "256").set("transformer.num_attention_heads", "2")
        .set("transformer.attention_head_dim", "128").set("transformer.ffn_dim", "256")
        .set("vae.latent_channels", "24").set("vae.clip_length", "17").set("vae.token_drop", "3")
        .set("vae.decoder_num_register_tokens", "4").set("vae.decoder_num_layers", "1")
        .set("vae.block_out_channels", "[128,256,256,512,512,1024]")
        .set("vae.spatial_downsample_factors", "[2,2,2,2,1,1]")
        .set("vae.temporal_downsample_factors", "[1,2,2,1,1,1]")
        .set("audio_vae.latent_channels", "32").set("audio_vae.sampling_rate", "32000")
        .set("audio_vae.decoder_rates", "[2,2,2,2,2,5,5]")
        .set("audio_vae.decoder_kernel_sizes", "[4,4,4,4,4,10,10]")
        .set("audio_vae.resblock_kernel_sizes", "[3,7,11]");
    meta.set("vae.latents_mean", repeated_values(24, 0).c_str());
    meta.set("vae.latents_std", repeated_values(24, 1).c_str());
    meta.set("audio_vae.latents_mean", repeated_values(32, 0).c_str());
    meta.set("audio_vae.latents_std", repeated_values(32, 1).c_str());
    return meta;
}
void h3_encodings(RadBuilder& builder) {
    builder.encs.push_back({"dit.blk.", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128)});
    builder.encs.push_back({"venc.cin.weight", rad_enc_plain(RAD_F32)});
}
const RecBuf* named_buffer(const RadBuilder& builder, const char* name) {
    for (const auto& buffer : builder.bufs) if (buffer.name == name) return &buffer;
    return nullptr;
}
}
extern "C" int rad_declare_video_generator(RadBuilder*, const RadVideoGenDecl* d) {
    if (!d) return RAD_E_INVAL;
    recorded_video = *d;
    // Only scalar geometry is inspected after declare; its borrowed strings are not retained.
    recorded_video.name = recorded_video.tmpl = nullptr;
    recorded_video.rungs = nullptr;
    ++recorded_video_calls;
    return RAD_OK;
}

TEST(h3_declaration_preserves_defaults_and_caps_output_without_capping_reference_encoder) {
    auto meta = h3_fixture();
    RadBuilder baseline;
    h3_encodings(baseline);
    RadBuildCtx full = build_ctx();
    full.max_tok = 1000000;
    const int before = recorded_video_calls;
    REQUIRE_EQ(minimaxh3::declare(&baseline, meta.meta(), &full), RAD_OK);
    REQUIRE_EQ(recorded_video_calls, before + 1);
    CHECK_EQ(recorded_video.default_width, 1344);
    CHECK_EQ(recorded_video.default_height, 768);
    CHECK_EQ(recorded_video.default_chunks, 7);
    CHECK_EQ(recorded_video.max_chunks, 20);
    const RecBuf* full_ref = named_buffer(baseline, "venc.tplan");
    const RecBuf* full_decode = named_buffer(baseline, "vae.x");
    REQUIRE(full_ref); REQUIRE(full_decode);
    const int64_t ref_tiles = full_ref->d.shape[0], full_decode_rows = full_decode->d.shape[0];
    RadBuilder capped;
    h3_encodings(capped);
    RadBuildCtx small = full;
    small.gen_max_pixels = 864 * 480;
    REQUIRE_EQ(minimaxh3::declare(&capped, meta.meta(), &small), RAD_OK);
    CHECK(recorded_video.default_width * recorded_video.default_height <= small.gen_max_pixels);
    CHECK_EQ(recorded_video.max_area, small.gen_max_pixels);
    CHECK_EQ(recorded_video.default_chunks, 7);
    CHECK_EQ(recorded_video.max_chunks, 20);
    const RecBuf* small_ref = named_buffer(capped, "venc.tplan");
    const RecBuf* small_decode = named_buffer(capped, "vae.x");
    REQUIRE(small_ref); REQUIRE(small_decode);
    CHECK_EQ(small_ref->d.shape[0], ref_tiles);
    CHECK(small_decode->d.shape[0] < full_decode_rows);
}

TEST(h3_declaration_obeys_chunk_thresholds_on_both_tensor_parallel_ranks) {
    auto meta = h3_fixture();
    const int64_t area = 864 * 480;
    const int64_t threshold = minimaxh3::max_step_rows(area, 10);
    for (const int rank : {0, 1}) {
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx(rank, 2);
        ctx.gen_max_pixels = area;
        ctx.max_tok = threshold;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        CHECK_EQ(recorded_video.max_chunks, 10);
        const auto* decoder = named_buffer(builder, "vae.x");
        const auto* rank_pos = named_buffer(builder, "vae.pos");
        REQUIRE(decoder); REQUIRE(rank_pos);
        CHECK_EQ(decoder->d.shape[0], minimaxh3::max_tiles(area) * minimaxh3::kPeriod);
        CHECK_EQ(rank_pos->d.shape[1], ((minimaxh3::max_tiles(area) + 1) / 2) * minimaxh3::kPeriod);
        RadBuilder below;
        h3_encodings(below);
        --ctx.max_tok;
        REQUIRE_EQ(minimaxh3::declare(&below, meta.meta(), &ctx), RAD_OK);
        CHECK_EQ(recorded_video.max_chunks, 9);
    }
    RadBuilder insufficient;
    h3_encodings(insufficient);
    auto ctx = build_ctx(0, 2);
    ctx.gen_max_pixels = area;
    ctx.max_tok = minimaxh3::max_tiles(area) * minimaxh3::kPeriod - 1;
    REQUIRE(ctx.max_tok >= minimaxh3::max_step_rows(area, minimaxh3::kMinChunks));
    CHECK_EQ(minimaxh3::declare(&insufficient, meta.meta(), &ctx), RAD_E_INVAL);
}
/* A song guide is a keyframe of the soundtrack alone, after the first and last frames: the plugin
 * lays it out, reads it from the guide's own soundtrack slot, and takes one. */
TEST(h3_a_song_guide_keyframe_reads_its_own_soundtrack_slot) {
    using namespace minimaxh3;
    const RadVideoGeom g{ 64, 124, 37, 48, 84, 207 };   /* n_text, frames, latents, sound */
    /* A standalone soundtrack reference, then a first frame and the guide at frame 100, no pads. */
    std::vector<int32_t> tab = { 1, 2, RAD_VREF_AUDIO, 1, 0, 0, 0, 40, 0, 1, 0, 100, 0, 40, 0 };
    Ref2VAPack p;
    REQUIRE(ref_pack_of(&g, tab.data(), &p, false));
    std::vector<RefPart> parts;
    ref_parts(tab.data(), &parts);
    REQUIRE_EQ(parts.size(), (size_t)3);
    CHECK_EQ(parts[0].audio, 0);
    CHECK_EQ(parts[0].row, venc_slot_row(RAD_ENC_KEYFRAME, 1));
    CHECK_EQ(parts[1].audio, 1);
    CHECK_EQ(parts[1].row, (int64_t)6 * kEncSlotRowsA);
    CHECK_EQ(parts[2].row, aenc_slot_row(RAD_ENC_AUDIO, 1));
    /* The guide's slot is past the six reference soundtracks' and inside the buffer. */
    CHECK(aenc_slot_row(RAD_ENC_GUIDE, 1) + kEncSlotRowsA <= (int64_t)kEncSlotsA * kEncSlotRowsA);
    CHECK_EQ(aenc_slot_row(RAD_ENC_GUIDE, 2), (int64_t)-1);
    /* A second soundtrack keyframe has no slot. */
    tab = { 0, 2, 0, 0, 40, 100, 0, 40, 0 };
    CHECK(!ref_pack_of(&g, tab.data(), &p, false));
}

TEST(h3_sparse_capacity_covers_packed_video_and_prefix_padding) {
    using namespace minimaxh3;
    CHECK_EQ(vsa_prefix_tiles(INT64_MAX), INT64_MAX / kVsaRows + 1);
    const int64_t area = 864 * 480, budget = 32768;
    int64_t tiles = 0, keep = 0;
    vsa_bounds(0.9, area, budget, &tiles, &keep);
    REQUIRE(tiles > 0 && tiles <= kVsaTileLimit);
    REQUIRE(keep > 0 && keep <= tiles);
    for (int64_t width = kMult; width * width <= kMaxAspect * area; width += kMult)
        for (int64_t height = kMult; height * height <= kMaxAspect * area && height * width <= area; height += kMult)
            for (int64_t chunks = kMinChunks; chunks <= kMaxChunks; ++chunks) {
                const int64_t frames = max_lat_frames(chunks);
                const int64_t rows = frames * (height / kMult) * (width / kMult);
                if (rows >= budget) continue;
                const int64_t video = vsa_video_tiles(frames, height / kMult, width / kMult);
                const int64_t prefix = vsa_prefix_tiles(budget - rows) + kVsaPrefixSegments;
                if (prefix + video <= kVsaTileLimit) CHECK(prefix + video <= tiles);
                CHECK(vsa_keep(0.9, video) <= keep);
            }
}

TEST(h3_sparse_profiles_select_dense_prefixes_and_reject_invalid_cutoffs) {
    for (bool gated : {false, true}) {
        auto meta = h3_fixture();
        meta.set("transformer.num_layers", "2")
            .set("fastvideo_inference.attention_backend", "VIDEO_SPARSE_ATTN_H3")
            .set("fastvideo_inference.vsa_sparsity", "0.9")
            .set("fastvideo_inference.vsa_tile_size", "64")
            .set("fastvideo_inference.vsa_gate_compress", gated ? "1" : "0")
            .set("fastvideo_inference.vsa_dense_prefix_layers", gated ? "0" : "1")
            .set("fastvideo_inference.vsa_min_tokens", gated ? "0" : "4096");
        for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
            RadBuilder builder;
            h3_encodings(builder);
            auto ctx = build_ctx(rank, world);
            ctx.max_tok = 1000000;
            REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
            const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
            CHECK_EQ(model.vsa_gated, gated);
            CHECK_EQ(model.dit[0].op_vsa != 0, gated);
            CHECK(model.dit[1].op_vsa != 0);
            CHECK_EQ(model.dit[0].op_attn != 0, !gated);
            CHECK_EQ(model.dit[1].op_attn != 0, !gated);
            const auto* qkv = named_buffer(builder, "dit.qkv");
            REQUIRE(qkv);
            CHECK_EQ(qkv->d.shape[1], (gated ? 4 : 3) * model.gd.q_dim());
        }
    }
    for (const char* value : {"-1", "2"}) {
        auto meta = h3_fixture();
        meta.set("transformer.num_layers", "2")
            .set("fastvideo_inference.attention_backend", "VIDEO_SPARSE_ATTN_H3")
            .set("fastvideo_inference.vsa_gate_compress", "0")
            .set("fastvideo_inference.vsa_dense_prefix_layers", value)
            .set("fastvideo_inference.vsa_sparsity", "0.9")
            .set("fastvideo_inference.vsa_tile_size", "64");
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx(); ctx.max_tok = 1000000;
        CHECK_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
}

namespace {
struct DitStep {
    std::vector<std::string> ops;          // the op of every issue, in order
    std::vector<std::vector<bool>> none;   // for each issue, whether each operand is RAD_NONE
    std::string failure;
    size_t lint = 0;
};
// One VSTEP pass on a declared model, recorded: no references, no GPU. Returns the issued ops.
DitStep issue_dit_step(RadBuilder& builder, int64_t n_text, int32_t n_audio) {
    const int32_t lat_frames = 4, lat_h = 8, lat_w = 8;
    const int64_t arows = minimaxh3::kAudioCh * n_audio;
    const int64_t vrows = (int64_t)lat_frames * (lat_h / minimaxh3::kPatch) * (lat_w / minimaxh3::kPatch);
    const int64_t rows = n_text + arows + vrows;
    std::vector<int32_t> seg_cu = {0, (int32_t)n_text, (int32_t)(n_text + arows), (int32_t)rows};
    std::vector<int32_t> lat_cu = {0, (int32_t)vrows, 0, (int32_t)(minimaxh3::kAudioCh * n_audio)};
    std::vector<int32_t> geom_d(RAD_VGEOM_N, 0), one = {0, 1}, cu = {0, (int32_t)rows};
    std::vector<float> sched(16, 0.5f), pos(3 * (size_t)rows, 0.f);
    std::vector<uint32_t> seed = {1, 0, 2, 0};
    RadVideoGenBatch v{};
    v.lane = 0;
    v.geom = {(int32_t)n_text, 17, lat_frames, lat_h, lat_w, n_audio};
    v.geom_d = geom_d.data(); v.lane_d = one.data(); v.first_d = one.data() + 1;
    v.seg_cu = seg_cu.data(); v.lat_cu = lat_cu.data();
    v.step = 1; v.sched = sched.data(); v.pos = pos.data(); v.seed = seed.data();
    v.mod_cu = seg_cu.data();
    RadBatch batch{};
    batch.gen = RAD_GEN_PASS_VSTEP;
    batch.n_tok = rows; batch.n_seq = 1;
    batch.cu_seqlens = cu.data();
    batch.vgen_b = &v;
    RadCtx run{};
    run.b = &builder;
    run.batch = &batch;
    minimaxh3::step(&run, &batch);
    DitStep out;
    out.failure = run.step_fail;
    for (const auto& issue : run.issues) {
        out.ops.push_back(builder.op_of(issue.op)->op);
        std::vector<bool> none;
        for (const auto& operand : issue.opd) none.push_back(operand.kind == RAD_OPK_NONE);
        out.none.push_back(none);
    }
    if (out.failure.empty()) out.lint = report_lint(lint_step(builder, {&run}));
    return out;
}
int count_op(const DitStep& s, const char* op) {
    int n = 0;
    for (const auto& o : s.ops) n += o == op;
    return n;
}
}

// The recorder test the declare-only tests above lack: it issues a VSTEP on the recorded graph and
// lints it, for the gated profile, the ungated one above vsa_min_tokens, the ungated one below it
// (dense fallback on every layer) and the ungated one with a dense prefix layer.
TEST(h3_sparse_profiles_issue_the_ops_each_profile_declares) {
    struct Case { bool gated; const char* prefix; const char* min_tokens; int sparse_layers; int dense_layers; };
    const Case cases[] = {
        {true,  "0", "0",       2, 0},   // gated: every layer sparse
        {false, "0", "1",       2, 0},   // ungated, step above vsa_min_tokens: every layer sparse
        {false, "0", "1000000", 0, 2},   // ungated, step below it: dense fallback on every layer
        {false, "1", "1",       1, 1},   // ungated, dense prefix layer 0, sparse layer 1
        {false, "1", "1000000", 0, 2},   // dense prefix and below the cutoff: all dense
    };
    for (const Case& cs : cases) {
        auto meta = h3_fixture();
        meta.set("transformer.num_layers", "2")
            .set("fastvideo_inference.attention_backend", "VIDEO_SPARSE_ATTN_H3")
            .set("fastvideo_inference.vsa_sparsity", "0.9")
            .set("fastvideo_inference.vsa_tile_size", "64")
            .set("fastvideo_inference.vsa_gate_compress", cs.gated ? "1" : "0")
            .set("fastvideo_inference.vsa_dense_prefix_layers", cs.prefix)
            .set("fastvideo_inference.vsa_min_tokens", cs.min_tokens);
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx();
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const DitStep s = issue_dit_step(builder, 100, 50);
        CHECK(s.failure.empty());
        CHECK_EQ(s.lint, (size_t)0);
        CHECK_EQ(count_op(s, "attn_vsa"), cs.sparse_layers);
        CHECK_EQ(count_op(s, "vsa_select"), cs.sparse_layers);
        CHECK_EQ(count_op(s, "attn_dense") + count_op(s, "attn_prefix_self"), cs.dense_layers);
        // The ungated sparse issues pass the pooled values, coarse buffer and gate as none; the gated
        // form passes all three.
        for (size_t i = 0; i < s.ops.size(); ++i) {
            if (s.ops[i] == "vsa_select") {
                CHECK_EQ(s.none[i][2], !cs.gated);   // pooled values
                CHECK_EQ(s.none[i][6], !cs.gated);   // coarse
            } else if (s.ops[i] == "attn_vsa") {
                CHECK_EQ(s.none[i][6], !cs.gated);   // coarse
                CHECK_EQ(s.none[i][7], !cs.gated);   // gate
            }
        }
    }
}

TEST(h3_audio_encoder_snake_operands_are_host_domain) {
    // The f32 snake has only a host kernel; a host op handed a VRAM pointer faults the CPU.
    auto meta = h3_fixture();
    meta.set("audio_vae.encoder_rates", "[2,4,4,5,5]").set("audio_vae.latent_dim", "2048")
        .set("audio_vae.encoder_dim", "64").set("audio_vae.num_attention_heads", "8");
    RadBuilder builder; h3_encodings(builder);
    builder.encs.push_back({"aenc.mp.weight", rad_enc_plain(RAD_F32)});
    auto ctx = build_ctx(); ctx.max_tok = 1000000;
    REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
    int snakes = 0;
    for (const auto& op : builder.ops) {
        if (op.op != "snake") continue;
        ++snakes;
        for (const auto* list : {&op.reads, &op.writes})
            for (const rad_buf id : *list) {
                REQUIRE(id >= 1 && (size_t)id <= builder.bufs.size());   // handles are 1-based
                const auto& buf = builder.bufs[(size_t)id - 1];
                CHECK_EQ(buf.d.domain, RAD_DOMAIN_HOST);
            }
    }
    CHECK_EQ(snakes, 5 * 7 + 1);   // a block: three units of two, one closing; plus the last
}

/* A rotated four-bit DiT needs rotated activation producers on every TP rank;
 * interpreting its codes in the unrotated W8A8 basis changes the denoiser. */
TEST(h3_rotated_w4a8_selects_matching_modulation_producers_or_refuses) {
    auto meta = h3_fixture();
    auto encoding = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_copy_str(encoding.transform, "fwht128");
    rad_enc_add_plane(&encoding, "zero", RAD_U8, 1, 128);
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank)
        for (bool supported : {true, false}) {
            RadBuilder builder;
            for (const char* projection : {"attn_qkv", "attn_output", "ffn_gate_up", "ffn_down"})
                builder.encs.push_back({std::string("dit.blk.0.") + projection + ".weight", encoding});
            h3_encodings(builder);
            if (!supported) builder.undeclared.insert("rms_mod_had_quant_i8g");
            auto ctx = build_ctx(rank, world);
            ctx.max_tok = 1000000;
            REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx),
                       supported ? RAD_OK : RAD_E_UNSUPPORTED);
            if (!supported) continue;
            const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
            CHECK(model.a_hm.q8_rot);
            CHECK(model.a_attn.q8_rot);
            const auto* attention_quant = builder.op_of(model.dit[0].q_attn.op);
            REQUIRE(attention_quant);
            CHECK_EQ(attention_quant->op, std::string("had_quant_act_i8g"));
            // ffn_down is not fed by a producer (silu only): it quantizes its own input, and for a
            // rotated weight that quantizer must be the rotating one, read by the rotated GEMM.
            const auto* down_quant = builder.op_of(model.dit[0].down.op_q);
            REQUIRE(down_quant);
            CHECK_EQ(down_quant->op, std::string("had_quant_act_i8g"));
            const auto* down_gemm = builder.op_of(model.dit[0].down.op);
            REQUIRE(down_gemm);
            CHECK_EQ(pstr(down_gemm, "dtype"), std::string("w4a8i8_asym"));
            int producers = 0;
            for (const auto& op : builder.ops)
                producers += op.op == "rms_mod_had_quant_i8g";
            CHECK(producers > 0);
        }
}

/* Matches minimax-h3-u5-curve.recipe: te & dit use u5 zero=u8 group=128 scale=f16 / fwht128
 * (w5a8i8), and ref uses i8 group=256 scale=u8 scale2=bf16 / fwht128 (i8a8h). */
TEST(h3_u5_curve_recipe_declares_w5a8i8_dit_with_i8a8h_refiner) {
    auto meta = h3_fixture();
    auto u5_enc = rad_enc_affine(RAD_U5, RAD_F16, 1, 128);
    rad_enc_copy_str(u5_enc.transform, "fwht128");
    rad_enc_add_plane(&u5_enc, "zero", RAD_U8, 1, 128);
    auto iq8r_enc = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_copy_str(iq8r_enc.transform, "fwht128");
    rad_enc_add_plane(&iq8r_enc, "scale.1", RAD_BF16, 1, 0);

    for (const bool supported : {true, false}) {
        RadBuilder builder;
        builder.encs.push_back({"te.blk.", u5_enc});
        builder.encs.push_back({"ref.blk.", iq8r_enc});
        builder.encs.push_back({"dit.blk.", u5_enc});
        builder.encs.push_back({"venc.cin.weight", rad_enc_plain(RAD_F32)});
        if (!supported) builder.undeclared.insert("had_quant_act_i8g");
        auto ctx = build_ctx(0, 1);
        ctx.max_tok = 1000000;
        const int rc = minimaxh3::declare(&builder, meta.meta(), &ctx);
        /* Without the rotating quantizer the first rotated linear refuses: the text encoder's
         * (RAD_E_INVAL) or the DiT's (RAD_E_UNSUPPORTED). Either way the model does not load. */
        if (!supported) { CHECK(rc != RAD_OK); continue; }
        REQUIRE_EQ(rc, RAD_OK);
        const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
        CHECK(model.te_i8);
        CHECK_EQ(model.te_g8, 128);
        CHECK(model.ref_i8);
        CHECK_EQ(model.ref_g8, 256);
        CHECK(model.dit_i8);
        CHECK(model.a_hm.q8_rot);
        CHECK(model.a_attn.q8_rot);
        const auto* te_gemm = builder.op_of(model.te[0].qkv.op);
        const auto* ref_gemm = builder.op_of(model.rb[0].qkv.op);
        const auto* dit_gemm = builder.op_of(model.dit[0].down.op);
        REQUIRE(te_gemm && ref_gemm && dit_gemm);
        CHECK_EQ(pstr(te_gemm, "dtype"), std::string("w5a8i8"));
        CHECK_EQ(pint(te_gemm, "group"), 128);
        CHECK_EQ(pstr(ref_gemm, "dtype"), std::string("i8a8h"));
        CHECK_EQ(pint(ref_gemm, "group"), 256);
        CHECK_EQ(pstr(dit_gemm, "dtype"), std::string("w5a8i8"));
        CHECK_EQ(pint(dit_gemm, "group"), 128);
        int mod_rot = 0;
        for (const auto& op : builder.ops) mod_rot += op.op == "rms_mod_had_quant_i8g";
        CHECK(mod_rot > 0);
    }
}

/* Reference clips and pictures use the same device encoder graph on every rank. */
TEST(h3_reference_encoder_issues_complete_device_geometry_on_each_rank) {
    for (bool same_final_width : {false, true}) {
        auto meta = h3_fixture();
        if (same_final_width) meta.set("vae.block_out_channels", "[128,256,256,512,512,512]");
        for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
            RadBuilder builder;
            h3_encodings(builder);
            auto ctx = build_ctx(rank, world); ctx.max_tok = 1000000;
            REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
            const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
            REQUIRE(model.venc);
            for (int frames : {1, 17}) {
                int32_t geometry[25]{};
                REQUIRE(minimaxh3::venc_geom(frames, 256, 256, geometry));
                std::vector<float> pixels((size_t)geometry[23] * 256 * 256 * 3);
                RadVideoGenBatch video{};
                video.enc_pixels = pixels.data(); video.enc_geom_d = geometry;
                video.enc_frames = geometry[23]; video.enc_height = video.enc_width = 256;
                video.enc_kind = frames == 1 ? RAD_ENC_IMAGE : RAD_ENC_VIDEO;
                video.enc_slot = 1;
                RadBatch batch{}; batch.gen = RAD_GEN_PASS_VENCODE; batch.vgen_b = &video;
                RadCtx call; call.b = &builder; call.batch = &batch; call.rank = rank; call.world = world;
                minimaxh3::step(&call, &batch);
                CHECK(call.step_fail.empty());
                for (int level = 0; level < 4; ++level) {
                    const auto* down = builder.op_of(model.v_lv[(size_t)level].op_dn);
                    REQUIRE(down);
                    CHECK_EQ(pint(down, "stride"), 2);
                    CHECK_EQ(pint(down, "stride_t"), level == 1 || level == 2 ? 2 : 1);
                    const int geometry_level = level + 1;
                    const int64_t expected_rows = (int64_t)geometry[3 * geometry_level] *
                        geometry[3 * geometry_level + 1] * geometry[3 * geometry_level + 2];
                    bool found = false;
                    for (const auto& issue : call.issues)
                        if (issue.op == model.v_lv[(size_t)level].op_dn) {
                            found = true;
                            CHECK_EQ(issue.n, expected_rows);
                        }
                    CHECK(found);
                }
                int convolutions = 0;
                for (const auto& issue : call.issues) {
                    const auto* op = builder.op_of(issue.op);
                    if (!op || op->op != "conv3d_ndhwc") continue;
                    ++convolutions;
                    if (pstr(op, "pad") == "down") {
                        CHECK_EQ(pint(op, "stride"), 2);
                        CHECK(pint(op, "stride_t") == 1 || pint(op, "stride_t") == 2);
                    } else {
                        CHECK_EQ(pint(op, "stride"), 1);
                        CHECK_EQ(pint(op, "stride_t"), 1);
                        CHECK_EQ(pstr(op, "pad"), std::string("same"));
                    }
                }
                CHECK(convolutions > 0);
                CHECK_LINT(builder, &call);
            }
        }
    }
}

TEST(h3_reference_encoder_refuses_stride_profiles_its_geometry_cannot_serve) {
    for (bool spatial : {false, true}) {
        auto meta = h3_fixture();
        meta.set(spatial ? "vae.spatial_downsample_factors" : "vae.temporal_downsample_factors",
                 spatial ? "[1,2,2,2,2,1]" : "[1,1,2,2,1,1]");
        RadBuilder builder; h3_encodings(builder);
        auto ctx = build_ctx(); ctx.max_tok = 1000000;
        CHECK_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
}

/* The audio decoder's declared weight names are the container schema: every baked container holds
 * the final activation under 2.4.1's act_post, not the checkpoint module's activation_post. */
TEST(h3_audio_decoder_declares_the_weight_names_baked_containers_hold) {
    auto meta = h3_fixture();
    RadBuilder builder;
    h3_encodings(builder);
    RadBuildCtx ctx = build_ctx();
    ctx.max_tok = 1000000;
    REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
    std::vector<std::string> aud;
    for (const auto& w : builder.weights)
        if (w.name.rfind("aud.", 0) == 0) aud.push_back(w.name);
    const auto has = [&aud](const char* name) {
        return std::find(aud.begin(), aud.end(), name) != aud.end();
    };
    /* The final SnakeBeta: the activation after conv_post. */
    CHECK(has("aud.act_post.alpha"));
    CHECK(has("aud.act_post.beta"));
    CHECK(has("aud.act_post.up"));
    CHECK(has("aud.act_post.down"));
    /* The rest of the decoder's schema, spot-checked. */
    CHECK(has("aud.in_proj.weight"));
    CHECK(has("aud.conv_pre.weight"));
    CHECK(has("aud.conv_post.weight"));
    CHECK(has("aud.s0.up.weight"));
    CHECK(has("aud.s0.amp0.d0.act1.alpha"));
    CHECK(has("aud.s0.amp2.d2.conv2.bias"));
    /* The checkpoint module's name must not leak into the declared schema. */
    for (const auto& n : aud) CHECK(n.rfind("aud.activation_post", 0) != 0);
}

TEST(h3_env_overrides_cap_the_area_and_the_lanes) {
    using namespace minimaxh3;
    const char* area_env = "RADIANCE_H3_MAX_AREA";
    const char* lanes_env = "RADIANCE_H3_LANES";
    env_unset(area_env);
    env_unset(lanes_env);
    /* The overrides are process-wide: clear them on every exit path, so a failed check does not
     * leak them into the later cases. */
    struct EnvGuard {
        const char* area = "RADIANCE_H3_MAX_AREA";
        const char* lanes = "RADIANCE_H3_LANES";
        ~EnvGuard() { env_unset(area); env_unset(lanes); }
    } guard;

    auto meta = h3_fixture();
    RadBuilder builder;
    h3_encodings(builder);
    RadBuildCtx ctx = build_ctx();
    ctx.max_tok = 1000000;
    REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
    CHECK_EQ(recorded_video.max_area, kMaxArea);
    CHECK_EQ(recorded_video.max_lanes, kMaxLanes);

    env_set(area_env, "414720");   /* 864 x 480 */
    env_set(lanes_env, "1");
    CHECK_EQ(video_area(0), 414720);
    CHECK_EQ(video_area(INT64_MAX), 414720);
    CHECK_EQ(video_area(int64_t(256 * 256)), int64_t(256 * 256));
    RadBuilder capped;
    h3_encodings(capped);
    REQUIRE_EQ(minimaxh3::declare(&capped, meta.meta(), &ctx), RAD_OK);
    CHECK_EQ(recorded_video.max_area, 414720);
    CHECK_EQ(recorded_video.max_lanes, 1);

    /* Out-of-range values fall back: the area never grows past kMaxArea, the lanes never past
     * kMaxLanes. */
    env_set(area_env, "999999999999");
    CHECK_EQ(video_area(0), kMaxArea);
    env_set(lanes_env, "99");
    CHECK_EQ(h3_max_lanes(), kMaxLanes);
    env_set(lanes_env, "0");
    CHECK_EQ(h3_max_lanes(), kMaxLanes);
}

/* The Geiru carry's passes lint cleanly on a 2-layer dense and a 50-layer gated sparse DiT: VLOAD,
 * a first and a last step (with the per-step modulation table and the held rows re-imposed), and
 * VSAVE. The table is 16 cells (about 49 MiB on H3), the carry the held window alone, and no
 * keystone attention op is declared or issued. */
TEST(h3_geiru_vload_vstep_and_vsave_lint_cleanly) {
    using namespace minimaxh3;
    for (bool vsa_gated_50 : { false, true }) {
        auto meta = h3_fixture();
        meta.set("transformer.num_layers", vsa_gated_50 ? "50" : "2")
            .set("fastvideo_inference.attention_backend", "VIDEO_SPARSE_ATTN_H3")
            .set("fastvideo_inference.vsa_sparsity", "0.9")
            .set("fastvideo_inference.vsa_tile_size", "64")
            .set("fastvideo_inference.vsa_gate_compress", vsa_gated_50 ? "1" : "0")
            .set("fastvideo_inference.vsa_dense_prefix_layers", "0")
            .set("fastvideo_inference.vsa_min_tokens", "0");
        if (vsa_gated_50) meta.set("transformer.adaln_curve_grid", "128");
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx();
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const Model& md = minimaxh3::g_model[rad_build_slot(&ctx)];
        CHECK_EQ(recorded_video.max_geiru_cells, 16);
        CHECK(recorded_video.latent_out != RAD_NULL_HANDLE);
        const auto* gmod = named_buffer(builder, "dit.gmod");
        REQUIRE(gmod);
        CHECK_EQ(gmod->d.shape[0], (int64_t)(vsa_gated_50 ? 50 : 2) * 16);
        const auto* vclean = named_buffer(builder, "lane.vclean");
        REQUIRE(vclean);
        CHECK_EQ(vclean->d.shape[0], md.lanes * 17 * md.max_ppf);
        CHECK(named_buffer(builder, "dit.lse") == nullptr);
        for (const auto& op : builder.ops) CHECK(op.op != "attn_keystone_blend");

        const int32_t lat_frames = 8, lat_h = 8, lat_w = 8, n_audio = 40, n_text = 16;
        const int32_t ppf = (lat_h / kPatch) * (lat_w / kPatch);
        const int64_t vrows = (int64_t)lat_frames * ppf, arows = kAudioCh * n_audio;
        const int64_t rows = n_text + arows + vrows;
        const int32_t vstart = n_text + (int32_t)arows;
        std::vector<int32_t> seg_cu = { 0, n_text, vstart, (int32_t)rows };
        std::vector<int32_t> lat_cu = { 0, (int32_t)vrows, 0, (int32_t)arows };
        std::vector<int32_t> geom_d(RAD_VGEOM_N, 0), one = { 0, 1 }, cu = { 0, (int32_t)rows };
        geom_d[RAD_VGEOM_LAT_FRAMES] = lat_frames;
        geom_d[RAD_VGEOM_LAT_H] = lat_h;
        geom_d[RAD_VGEOM_LAT_W] = lat_w;
        geom_d[RAD_VGEOM_N_TEXT] = n_text;
        geom_d[RAD_VGEOM_N_AUDIO] = n_audio;
        geom_d[RAD_VGEOM_FIRST_CU + 1] = ppf;
        std::vector<float> sched(16, 0.5f), pos(3 * (size_t)rows, 0.f);
        sched[2] = 0.25f; sched[5] = 0.25f;
        std::vector<uint32_t> seed = { 1, 0, 2, 0 };
        /* Held: latents 0..2 (latent 0 the keystone, 2 at context noise 0.4), audio steps 0..9. */
        std::vector<uint16_t> prev_v((size_t)(3 * ppf * kPatchVals), 0x3c00u);
        std::vector<uint16_t> prev_a((size_t)(2 * 10 * kAudioC), 0x3c00u);
        std::vector<uint16_t> key_v((size_t)(ppf * kPatchVals), 0x3c00u);
        std::vector<float> vmask(lat_frames, 1.0f), amask(n_audio, 1.0f);
        vmask[0] = 0.0f; vmask[1] = 0.0f; vmask[2] = 0.4f;
        for (int t = 0; t < 10; ++t) amask[t] = t < 8 ? 0.0f : 2.0f / 3.0f;
        std::vector<int32_t> base_bound = { 0, n_text, vstart, (int32_t)rows };
        std::vector<int32_t> base_col = { 0, 1, 2 };
        rad_h3::H3GeiruModLayout mlay;
        REQUIRE(rad_h3::build_geiru_mod_layout(
            base_bound.data(), 3, base_col.data(), 3, n_text, n_audio, vstart, lat_frames, ppf,
            vmask.data(), amask.data(), sched[1], sched[4], rad_h3::kGeiruVideoPin,
            rad_h3::kGeiruAudioPin, kMaxGeiruCells, 256, &mlay));
        std::vector<int32_t> mod_buf = mlay.bound;
        mod_buf.insert(mod_buf.end(), mlay.col.begin(), mlay.col.end());

        RadVideoGenBatch vb{};
        vb.lane = 0;
        vb.geom = { n_text, 17, lat_frames, lat_h, lat_w, n_audio };
        vb.geom_d = geom_d.data(); vb.lane_d = one.data(); vb.first_d = one.data() + 1;
        vb.seg_cu = seg_cu.data(); vb.lat_cu = lat_cu.data();
        vb.mod_cu = mod_buf.data();
        vb.sched = sched.data(); vb.pos = pos.data(); vb.seed = seed.data();
        vb.sampler = RAD_SAMPLER_RES_MULTISTEP;
        vb.n_steps = 2;
        vb.prev_vlat = prev_v.data();
        vb.prev_alat = prev_a.data();
        vb.key_vlat = key_v.data();
        vb.vmask_d = vmask.data();
        vb.amask_d = amask.data();
        vb.geiru_teff_d = mlay.extra_teff.data();
        vb.geiru_md_d = mlay.extra_md.data();
        vb.v_hold_latents = 3;
        vb.v_dst0 = 0;
        vb.a_hold_steps = 10;
        vb.a_dst0 = 0;
        vb.geiru_flags = 1 | 2 | 8 | 16 | 64;
        vb.keystone_dst_idx = 0;
        vb.geiru_n_extra = (int32_t)mlay.extra_teff.size();
        vb.geiru_n_extra_a = mlay.n_extra_a;
        vb.geiru_n_mod_segs = (int32_t)mlay.col.size();

        auto run_pass = [&](uint32_t kind, int32_t step_idx) -> DitStep {
            vb.step = step_idx;
            RadBatch batch{};
            batch.gen = kind;
            batch.n_tok = (kind == RAD_GEN_PASS_VSTEP) ? rows : 0;
            batch.n_seq = 1;
            batch.cu_seqlens = cu.data();
            batch.vgen_b = &vb;
            RadCtx run{};
            run.b = &builder;
            run.batch = &batch;
            minimaxh3::step(&run, &batch);
            DitStep out;
            out.failure = run.step_fail;
            for (const auto& issue : run.issues) out.ops.push_back(builder.op_of(issue.op)->op);
            if (out.failure.empty()) out.lint = report_lint(lint_step(builder, { &run }));
            return out;
        };

        const DitStep s_vload = run_pass(RAD_GEN_PASS_VLOAD, 0);
        CHECK(s_vload.failure.empty());
        CHECK_EQ(s_vload.lint, (size_t)0);
        /* The held video, both audio channels, the keystone: four loads, one copy aside. */
        CHECK_EQ(count_op(s_vload, "cast"), 4);
        CHECK_EQ(count_op(s_vload, "flow_mask_reimpose"), 1);

        const DitStep s_step0 = run_pass(RAD_GEN_PASS_VSTEP, 0);
        CHECK(s_step0.failure.empty());
        CHECK_EQ(s_step0.lint, (size_t)0);
        /* eps kept and the rows at sigma 0 (2 + 2), re-imposed after the step (2). */
        CHECK_EQ(count_op(s_step0, "flow_mask_reimpose"), 6);
        CHECK_EQ(count_op(s_step0, "attn_keystone_blend"), 0);

        const DitStep s_step1 = run_pass(RAD_GEN_PASS_VSTEP, 1);
        CHECK(s_step1.failure.empty());
        CHECK_EQ(s_step1.lint, (size_t)0);
        /* The last step: re-imposed (2), keystone restore (2), and held_video_restore (1). */
        CHECK_EQ(count_op(s_step1, "flow_mask_reimpose"), 5);

        /* Keystone Attention enabled on block 0: issues op_attn_ks with 15 operands and lints. */
        {
            const int32_t ks_spans[5] = { 0, 16, 0, 48, 0 };
            const float ks_bal[1] = { 10.0f };
            const int32_t prev_flags = vb.geiru_flags;
            vb.geiru_flags |= 4;
            vb.keystone_block_mask = 1ULL;
            vb.keystone_spans_d = ks_spans;
            vb.keystone_bal_d = ks_bal;
            const DitStep s_ks = run_pass(RAD_GEN_PASS_VSTEP, 0);
            if (vsa_gated_50) {
                CHECK(!s_ks.failure.empty());
            } else {
                CHECK(s_ks.failure.empty());
                CHECK_EQ(s_ks.lint, (size_t)0);
            }
            vb.geiru_flags = prev_flags;
            vb.keystone_block_mask = 0;
            vb.keystone_spans_d = nullptr;
            vb.keystone_bal_d = nullptr;
        }

        const DitStep s_vsave = run_pass(RAD_GEN_PASS_VSAVE, 2);
        CHECK(s_vsave.failure.empty());
        CHECK_EQ(s_vsave.lint, (size_t)0);

        /* A window past the carry fails the pass by name instead of writing past it. */
        vb.v_hold_latents = 3;
        vb.keystone_dst_idx = 7;   /* window 0..7, 8 latents: fits */
        CHECK(run_pass(RAD_GEN_PASS_VLOAD, 0).failure.empty());
        vb.geom.lat_frames = 30;
        geom_d[RAD_VGEOM_LAT_FRAMES] = 30;
        vb.keystone_dst_idx = 20;  /* 21 latents */
        CHECK(!run_pass(RAD_GEN_PASS_VLOAD, 0).failure.empty());
    }
}

RAD_TEST_MAIN()
