/* kvsnap.cpp -- save-on-unload / load-on-bringup KV prefix cache snapshot (local). */
#include "mem/kvsnap.h"

#include "device/directio.h"
#include "rad_internal.h"
#include "util/simd.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <filesystem>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "os/os.h"
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace rad {

namespace {

constexpr uint32_t kMagicHead = 0x53564B52u; /* "RKVS" */
constexpr uint32_t kMagicFoot = 0x524B5653u; /* "SVKR" */
constexpr uint32_t kVersion   = 1u;
constexpr uint64_t kAlign     = 4096ull;
constexpr uint64_t kMaxMeta   = 512ull << 20;
constexpr uint64_t kRestoredSessionBase = 1ull << 62;

/* (local) Format v2: two superblock copies at 0 and 4096, then extents (payloads and the index)
 * anywhere at or after 8192. The superblock with the highest valid generation names the live
 * index; the index names every live extent. A delta save writes only the payloads the file lacks
 * into free space, then the index, then one superblock: the durable superblock is the commit. */
constexpr uint32_t kVersion2   = 2u;
constexpr uint32_t kMagicIdx   = 0x49564B52u; /* "RKVI" */
constexpr uint64_t kSuperSlot  = 4096ull;
constexpr uint64_t kSuperArea  = 2 * kSuperSlot;
/* A delta save puts new entries in a gap only when it holds this many entry strides; otherwise at
 * the tail, so the new payload stays a few long sequential runs. */
constexpr uint64_t kGapMinStrides = 32;
/* A save that grows a file must leave this much free on its volume. On terra C: holds the WSL
 * vhdx, and WSL crashed twice when C: filled. */
constexpr uint64_t kFreeMargin = 2ull << 30;

struct SnapHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t fingerprint;
    uint64_t saved_wall_ns;
    int64_t  block_size;
    int64_t  entry_bytes;
    int64_t  ckpt_bytes;
    int64_t  checkpoint_interval;
    uint64_t n_entries;
    uint64_t n_ckpts;
    uint64_t n_sessions;
    uint64_t meta_bytes;
    uint64_t meta_checksum;
    uint64_t entry_data_off;
    uint64_t ckpt_data_off;
    uint64_t total_bytes;
    uint64_t reserved;
};
static_assert(sizeof(SnapHeader) == 128, "SnapHeader must be 128 bytes");

struct SnapFooter {
    uint32_t magic;
    uint32_t version;
    uint64_t total_bytes;
};
static_assert(sizeof(SnapFooter) == 16, "SnapFooter must be 16 bytes");

/* (local) v2 superblock: 128 bytes at the start of a 4 KiB slot; slot = gen % 2. */
struct SnapSuper {
    uint32_t magic;             /* kMagicHead, as v1: an old engine reads it and rejects the version */
    uint32_t version;           /* 2 */
    uint64_t gen;               /* 1, 2, 3, ... */
    uint64_t fingerprint;
    uint64_t saved_wall_ns;
    int64_t  block_size;
    int64_t  entry_bytes;
    int64_t  ckpt_bytes;
    int64_t  checkpoint_interval;
    uint64_t entry_stride;      /* align_up(entry_bytes, 4096) */
    uint64_t ckpt_stride;       /* align_up(ckpt_bytes, 4096) */
    uint64_t index_off;
    uint64_t index_bytes;       /* the blob, before its 4 KiB padding */
    uint64_t index_sum;
    uint64_t file_bytes;        /* end of the highest extent this gen uses; the file may be longer */
    uint64_t live_bytes;        /* sum of this gen's extents */
    uint64_t sb_sum;            /* checksum of the 120 bytes above */
};
static_assert(sizeof(SnapSuper) == 128, "SnapSuper must be 128 bytes");
static_assert(offsetof(SnapSuper, sb_sum) == 120, "sb_sum covers the 120 bytes before it");

struct IdxHead {
    uint32_t magic, version;
    /* (local) `reserved` carries the write tally (KvSnapState::written_total): the bytes every
     * save to this file has written, this one included. Files from before the tally hold 0
     * there, which reads as "no tally yet"; no reader ever checked the field, so writing it needs
     * no version change and older engines read the new files as before. */
    uint64_t gen, n_entries, n_ckpts, n_sessions, reserved;
};
static_assert(sizeof(IdxHead) == 48, "IdxHead must be 48 bytes");

struct IdxEntry {               /* then int32_t tokens[block_size] */
    uint64_t key_hi, key_lo, file_off, data_sum;
    int64_t  depth;
    uint64_t age_ns;
    uint8_t  n_children, pad[7];
};
static_assert(sizeof(IdxEntry) == 56, "IdxEntry must be 56 bytes");

struct IdxCkpt {
    uint64_t key_hi, key_lo, file_off, data_sum, session_idx;
    int64_t  pos;
    uint64_t age_ns, used, made, resumed;
};
static_assert(sizeof(IdxCkpt) == 80, "IdxCkpt must be 80 bytes");

uint64_t wall_now_ns() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    return ns > 0 ? (uint64_t)ns : 0ull;
}

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

int seek64(FILE* f, int64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, off, whence);
#else
    return fseeko(f, (off_t)off, whence);
#endif
}

int64_t tell64(FILE* f) {
#if defined(_WIN32)
    return (int64_t)_ftelli64(f);
#else
    return (int64_t)ftello(f);
#endif
}

bool sync_direct(const DirectFile& df) {
#if defined(_WIN32)
    return df.file().sync() == 0;
#else
    return ::fsync(df.fd()) == 0;
#endif
}

/* (local) Shrink or grow the open file to `bytes`. */
bool set_size_direct(const DirectFile& df, int64_t bytes) {
#if defined(_WIN32)
    return df.file().set_size(bytes) == 0;
#else
    return ::ftruncate(df.fd(), (off_t)bytes) == 0;
#endif
}

bool atomic_replace(const std::string& tmp, const std::string& dst) {
#if defined(_WIN32)
    return MoveFileExA(tmp.c_str(), dst.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(tmp.c_str(), dst.c_str()) == 0;
#endif
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t   cap = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    bool alloc(size_t bytes) {
        reset();
        const size_t A = (size_t)DirectFile::alignment();
        const size_t n = (bytes + A - 1) & ~(A - 1);
#if defined(_WIN32)
        ptr = static_cast<uint8_t*>(os::aligned_alloc(A, n));
#else
        void* p = nullptr;
        if (posix_memalign(&p, A, n) == 0) ptr = static_cast<uint8_t*>(p);
#endif
        if (!ptr) return false;
        cap = n;
        return true;
    }

    void reset() {
        if (!ptr) return;
#if defined(_WIN32)
        os::aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        cap = 0;
    }
};

/* Sequential O_DIRECT / FILE_FLAG_NO_BUFFERING writer with a 16 MiB aligned staging buffer.
 * Large page-aligned payloads (e.g. 153 MiB checkpoints) bypass the staging buffer and stream
 * straight from pinned HostArena memory; scattered smaller blocks coalesce into 16 MiB aligned
 * writes so unloading never pollutes the OS page cache. */
struct DirectWriter {
    static constexpr size_t kChunk = 16u << 20;
    DirectFile& df;
    AlignedBuf  stage;
    size_t      used = 0;
    int64_t     off  = 0;
    int64_t     written = 0;   /* (local) bytes handed to the file */

    explicit DirectWriter(DirectFile& f) : df(f) {}

    bool init() { return stage.alloc(kChunk); }

    bool flush_stage() {
        if (used == 0) return true;
        if (df.write_at(stage.ptr, off, (int64_t)used) != RAD_OK) return false;
        off += (int64_t)used;
        written += (int64_t)used;
        used = 0;
        return true;
    }

    /* (local) The file offset the next byte lands at. */
    int64_t pos() const { return off + (int64_t)used; }

    /* (local) Start a new run at `to` (4 KiB aligned): flush the staged run first. */
    bool seek(int64_t to) {
        if (to == pos()) return true;
        if (!flush_stage()) return false;
        off = to;
        return true;
    }

    bool write(const void* src, size_t n) {
        if (n == 0) return true;
        const size_t A = (size_t)DirectFile::alignment();
        const auto* p = static_cast<const uint8_t*>(src);
        if (used == 0 && n >= (4u << 20) &&
            ((uintptr_t)p % A) == 0 && (n % A) == 0 && (off % (int64_t)A) == 0) {
            while (n > 0) {
                const size_t step = std::min(n, kChunk);
                if (df.write_at(p, off, (int64_t)step) != RAD_OK) return false;
                p += step;
                off += (int64_t)step;
                written += (int64_t)step;
                n -= step;
            }
            return true;
        }
        while (n > 0) {
            const size_t room = stage.cap - used;
            const size_t step = std::min(n, room);
            std::memcpy(stage.ptr + used, p, step);
            used += step;
            p += step;
            n -= step;
            if (used == stage.cap && !flush_stage()) return false;
        }
        return true;
    }

    bool write_zeros(uint64_t n) {
        while (n > 0) {
            const size_t room = stage.cap - used;
            const size_t step = (size_t)std::min<uint64_t>(n, room);
            std::memset(stage.ptr + used, 0, step);
            used += step;
            n -= step;
            if (used == stage.cap && !flush_stage()) return false;
        }
        return true;
    }
};

struct BufWriter {
    std::vector<uint8_t> buf;
    template <class T>
    void put(const T& v) {
        const size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }
    void put_bytes(const void* p, size_t n) {
        if (n == 0) return;
        const size_t off = buf.size();
        buf.resize(off + n);
        std::memcpy(buf.data() + off, p, n);
    }
};

struct BufReader {
    const uint8_t* p = nullptr;
    size_t         n = 0;
    size_t         off = 0;
    template <class T>
    bool get(T* out) {
        if (off + sizeof(T) > n) return false;
        std::memcpy(out, p + off, sizeof(T));
        off += sizeof(T);
        return true;
    }
    bool get_bytes(void* out, size_t len) {
        if (off + len > n) return false;
        if (len > 0) std::memcpy(out, p + off, len);
        off += len;
        return true;
    }
};

void hash_file_head_into(uint64_t* h, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return;
    if (seek64(f, 0, SEEK_END) == 0) {
        const int64_t sz = tell64(f);
        kvsnap_hash_i64(h, sz);
        seek64(f, 0, SEEK_SET);
    }
    std::vector<uint8_t> head(65536);
    const size_t got = std::fread(head.data(), 1, head.size(), f);
    std::fclose(f);
    if (got > 0) kvsnap_hash_bytes(h, head.data(), got);
}

}  /* namespace */

void kvsnap_hash_bytes(uint64_t* h, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t v = *h;
    for (size_t i = 0; i < len; ++i) {
        v ^= p[i];
        v *= 1099511628211ull;
    }
    *h = v;
}

void kvsnap_hash_str(uint64_t* h, const std::string& s) {
    kvsnap_hash_i64(h, (int64_t)s.size());
    if (!s.empty()) kvsnap_hash_bytes(h, s.data(), s.size());
}

void kvsnap_hash_i64(uint64_t* h, int64_t v) {
    kvsnap_hash_bytes(h, &v, sizeof(v));
}

void kvsnap_hash_v040_layout(uint64_t* fp,
                             uint32_t checkpoint_dtype,
                             const std::string& state_cache_dtype,
                             const std::vector<KVGroupPlan>& plans) {
    kvsnap_hash_i64(fp, kKvSnapCompatEpoch);
    kvsnap_hash_i64(fp, (int64_t)checkpoint_dtype);
    kvsnap_hash_str(fp, state_cache_dtype);
    kvsnap_hash_i64(fp, (int64_t)plans.size());
    for (const KVGroupPlan& p : plans) {
        kvsnap_hash_i64(fp, (int64_t)p.kind);
        kvsnap_hash_i64(fp, p.bytes_per_state);
        kvsnap_hash_i64(fp, p.n_layers);
        kvsnap_hash_i64(fp, p.win_snap ? 1 : 0);
        kvsnap_hash_i64(fp, p.window_blocks);
        kvsnap_hash_i64(fp, p.drafter ? 1 : 0);
    }
}

uint64_t kvsnap_hash_model(const std::string& path) {
    namespace fs = std::filesystem;
    if (path.empty()) return 0;
    uint64_t h = 1469598103934665603ull;
    std::error_code ec;
    const fs::path p(path);
    if (fs::is_regular_file(p, ec)) {
        hash_file_head_into(&h, path);
        return h;
    }
    if (fs::is_directory(p, ec)) {
        const fs::path cfg = p / "config.json";
        if (fs::is_regular_file(cfg, ec)) hash_file_head_into(&h, cfg.string());
        std::vector<std::string> shards;
        for (const auto& de : fs::directory_iterator(p, ec)) {
            if (!de.is_regular_file(ec)) continue;
            if (de.path().extension() == ".safetensors") shards.push_back(de.path().string());
        }
        std::sort(shards.begin(), shards.end());
        for (const std::string& s : shards) hash_file_head_into(&h, s);
        return h;
    }
    return 0;
}

/* ------------------------------------------------------------------ v2 checksum (local) */

namespace {
uint64_t sum_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}
}  /* namespace */

uint64_t kvsnap_payload_sum(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint64_t n = (uint64_t)len;
    uint64_t lane[8] = { 0xc2b2ae3d27d4eb4full, 0x9e3779b185ebca87ull, 0x165667b19e3779f9ull ^ n,
                         0x85ebca77c2b2ae63ull, 0x27d4eb2f165667c5ull, 0x94d049bb133111ebull,
                         0x9e3779b97f4a7c15ull ^ n, 0xbf58476d1ce4e5b9ull };
    const size_t stripes = len / 64;
    if (stripes > 0) simd::stripe_acc_u64x8(lane, p, stripes);
    /* A length that is not a multiple of 64 (an odd ckpt_bytes): the tail zero-padded into one
     * more stripe; the length folded below tells it apart from real zeros. */
    const size_t tail = len - stripes * 64;
    if (tail > 0) {
        uint8_t last[64] = {};
        std::memcpy(last, p + stripes * 64, tail);
        simd::stripe_acc_u64x8(lane, last, 1);
    }
    uint64_t h = 0x6a09e667f3bcc908ull ^ n;
    for (int j = 0; j < 8; ++j) h = sum_mix64(h ^ lane[j]) + (uint64_t)j;
    return sum_mix64(h ^ (n * 0x9e3779b97f4a7c15ull));
}

/* ------------------------------------------------------------------ save */

namespace {

struct SaveEntry {
    BlockHash            key;
    int32_t              host_slot = -1;
    int64_t              depth = 0;
    uint64_t             age_ns = 0;
    uint8_t              n_children = 0;
    bool                 synced = false;    /* (local) the slot carries snap_synced */
    std::vector<int32_t> tokens;
};

struct SaveCkpt {
    BlockHash prefix;
    uint64_t  session_idx = 0;
    int64_t   pos = 0;
    int32_t   slot = -1;
    uint64_t  age_ns = 0;
    uint64_t  used = 0, made = 0, resumed = 0;
    bool      synced = false;               /* (local) */
};

struct SaveSession {
    uint64_t               session_idx = 0;
    int64_t                n_tokens = 0;
    uint64_t               first_age_ns = 0;
    uint64_t               last_age_ns = 0;
    std::string            label;
    std::vector<BlockHash> chain;
};

struct SaveSet {
    std::vector<SaveEntry>   entries;
    std::vector<SaveCkpt>    ckpts;
    std::vector<SaveSession> sessions;
    int64_t ckpts_dropped = 0, ckpts_orphan = 0;   /* (local) KvSnapMeta::ckpt_tips */
};

/* (local) The v2 extent sizes of one model. */
struct Geo {
    uint64_t entry_bytes = 0, ckpt_bytes = 0, entry_stride = 0, ckpt_stride = 0;
};

using Loc = KvSnapState::Loc;

/* What the save writes: live host entries that the prefix cache still names with a full block,
 * valid checkpoints whose prefix block is saved, and session chains cut at the first unsaved
 * block. Sorted most recently used first, shallower blocks first. */
void collect(const KvSnapMeta& meta, const PrefixCache& prefix, const IdleTiers& tiers,
             const HostArena* ck_store, uint64_t save_mono, SaveSet* set) {
    std::vector<PrefixCache::SnapEntry> pc_entries;
    std::vector<PrefixCache::SnapCkpt>  pc_ckpts;
    prefix.export_snap(&pc_entries, &pc_ckpts);

    std::vector<IdleTiers::SnapHostRec> tier_recs;
    std::vector<IdleTiers::SnapSession> tier_sessions;
    tiers.export_snap(&tier_recs, &tier_sessions);

    /* Index PrefixCache entries by key so we intersect cleanly with HostArena-backed records. */
    std::unordered_map<BlockHash, const PrefixCache::SnapEntry*, BlockHashHash> pc_map;
    pc_map.reserve(pc_entries.size());
    for (const auto& e : pc_entries) pc_map.emplace(e.key, &e);

    const HostArena& arena = tiers.arena();
    std::vector<SaveEntry>& entries = set->entries;
    entries.reserve(tier_recs.size());
    std::unordered_set<BlockHash, BlockHashHash> saved_keys;
    saved_keys.reserve(tier_recs.size());

    for (const auto& r : tier_recs) {
        if (r.host_slot < 0 || !arena.in_use(r.host_slot)) continue;
        auto it = pc_map.find(r.key);
        if (it == pc_map.end()) continue;
        const PrefixCache::SnapEntry& pe = *it->second;
        if ((int64_t)pe.tokens.size() != meta.block_size) continue;
        const uint64_t used = std::max(pe.used_ns, r.used_ns);
        SaveEntry se;
        se.key        = r.key;
        se.host_slot  = r.host_slot;
        se.depth      = r.depth;
        se.age_ns     = save_mono > used ? save_mono - used : 0;
        se.n_children = pe.n_children;
        se.synced     = r.snap_synced;
        se.tokens     = pe.tokens;
        saved_keys.insert(r.key);
        entries.push_back(std::move(se));
    }

    /* Most recently used first, shallower blocks before deeper blocks. */
    std::sort(entries.begin(), entries.end(), [](const SaveEntry& a, const SaveEntry& b) {
        if (a.age_ns != b.age_ns) return a.age_ns < b.age_ns;
        if (a.depth != b.depth)   return a.depth < b.depth;
        return a.key.hi != b.key.hi ? a.key.hi < b.key.hi : a.key.lo < b.key.lo;
    });

    /* Remap live session ids to compact 1..K indices. */
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    auto remap_sid = [&](uint64_t raw) -> uint64_t {
        auto it = sid_map.find(raw);
        if (it != sid_map.end()) return it->second;
        const uint64_t v = next_sid++;
        sid_map.emplace(raw, v);
        return v;
    };

    std::vector<SaveCkpt>& ckpts = set->ckpts;
    if (ck_store && ck_store->enabled() && meta.ckpt_bytes > 0) {
        ckpts.reserve(pc_ckpts.size());
        for (const auto& c : pc_ckpts) {
            if (c.slot < 0 || !ck_store->in_use(c.slot)) continue;
            if (!saved_keys.count(c.prefix)) continue;
            SaveCkpt sc;
            sc.prefix      = c.prefix;
            sc.session_idx = remap_sid(c.session);
            sc.pos         = c.pos;
            sc.slot        = c.slot;
            sc.age_ns      = save_mono > c.used_ns ? save_mono - c.used_ns : 0;
            sc.used        = c.used;
            sc.made        = c.made;
            sc.resumed     = c.resumed;
            sc.synced      = c.snap_synced;
            ckpts.push_back(sc);
        }
        /* (local) --prefix-cache-file-checkpoints tips: keep the deepest checkpoint on each
         * session chain (the saved run of it, as the session records below cut it). Sessions are
         * request ids, so "deepest per session id" would keep a retried request's dead tip and
         * drop nothing useful; matching by chain keys finds the leaf of each conversation. A
         * checkpoint on no saved chain is kept: nothing shows a deeper one replaces it. */
        if (meta.ckpt_tips && !ckpts.empty() && meta.block_size > 0) {
            std::vector<char> keep(ckpts.size(), 0), on_chain(ckpts.size(), 0);
            for (const auto& s : tier_sessions) {
                size_t n = 0;
                while (n < s.chain.size() && saved_keys.count(s.chain[n])) ++n;
                int64_t best = -1;
                for (size_t i = 0; i < ckpts.size(); ++i) {
                    const int64_t b = ckpts[i].pos / meta.block_size - 1;
                    if (b < 0 || (size_t)b >= n || !(s.chain[(size_t)b] == ckpts[i].prefix)) continue;
                    on_chain[i] = 1;
                    if (best < 0 || ckpts[i].pos > ckpts[(size_t)best].pos) best = (int64_t)i;
                }
                if (best >= 0) keep[(size_t)best] = 1;
            }
            size_t w = 0;
            for (size_t i = 0; i < ckpts.size(); ++i) {
                if (!on_chain[i]) { ++set->ckpts_orphan; keep[i] = 1; }
                if (keep[i]) ckpts[w++] = ckpts[i];
                else ++set->ckpts_dropped;
            }
            ckpts.resize(w);
        }
        std::sort(ckpts.begin(), ckpts.end(), [](const SaveCkpt& a, const SaveCkpt& b) {
            return a.used > b.used;
        });
    }

    std::vector<SaveSession>& sessions = set->sessions;
    sessions.reserve(tier_sessions.size());
    for (const auto& s : tier_sessions) {
        size_t keep = 0;
        while (keep < s.chain.size() && saved_keys.count(s.chain[keep])) ++keep;
        if (keep == 0) continue;
        SaveSession ss;
        ss.session_idx  = remap_sid(s.id);
        ss.chain.assign(s.chain.begin(), s.chain.begin() + (long)keep);
        ss.n_tokens     = std::min<int64_t>(s.n_tokens, (int64_t)keep * meta.block_size);
        ss.first_age_ns = save_mono > s.first_seen_ns ? save_mono - s.first_seen_ns : 0;
        ss.last_age_ns  = save_mono > s.last_used_ns  ? save_mono - s.last_used_ns  : 0;
        ss.label        = s.label;
        sessions.push_back(std::move(ss));
    }
}

/* The session records, the v1 layout unchanged. */
void put_sessions(BufWriter& w, const std::vector<SaveSession>& sessions) {
    for (const auto& s : sessions) {
        w.put(s.session_idx);
        w.put(s.n_tokens);
        w.put(s.first_age_ns);
        w.put(s.last_age_ns);
        const uint32_t llen = (uint32_t)s.label.size();
        const uint32_t clen = (uint32_t)s.chain.size();
        w.put(llen);
        w.put_bytes(s.label.data(), llen);
        w.put(clen);
        for (const BlockHash& h : s.chain) {
            w.put(h.hi);
            w.put(h.lo);
        }
    }
}

/* The index blob's size, which does not depend on the offsets it holds (the delta save places it
 * before it knows the payload checksums). */
uint64_t index_size(const SaveSet& set, int64_t block_size) {
    uint64_t n = sizeof(IdxHead) +
                 (uint64_t)set.entries.size() * (sizeof(IdxEntry) + 4ull * (uint64_t)block_size) +
                 (uint64_t)set.ckpts.size() * sizeof(IdxCkpt);
    for (const auto& s : set.sessions)
        n += 4 * sizeof(uint64_t) + 2 * sizeof(uint32_t) + s.label.size() + 16ull * s.chain.size();
    return n;
}

std::vector<uint8_t> build_index(uint64_t gen, const SaveSet& set, const std::vector<Loc>& eloc,
                                 const std::vector<Loc>& cloc) {
    BufWriter w;
    IdxHead h{};
    h.magic      = kMagicIdx;
    h.version    = kVersion2;
    h.gen        = gen;
    h.n_entries  = set.entries.size();
    h.n_ckpts    = set.ckpts.size();
    h.n_sessions = set.sessions.size();
    w.put(h);
    for (size_t i = 0; i < set.entries.size(); ++i) {
        const SaveEntry& e = set.entries[i];
        IdxEntry ie{};
        ie.key_hi     = e.key.hi;
        ie.key_lo     = e.key.lo;
        ie.file_off   = eloc[i].off;
        ie.data_sum   = eloc[i].sum;
        ie.depth      = e.depth;
        ie.age_ns     = e.age_ns;
        ie.n_children = e.n_children;
        w.put(ie);
        w.put_bytes(e.tokens.data(), e.tokens.size() * sizeof(int32_t));
    }
    for (size_t i = 0; i < set.ckpts.size(); ++i) {
        const SaveCkpt& c = set.ckpts[i];
        IdxCkpt ic{};
        ic.key_hi      = c.prefix.hi;
        ic.key_lo      = c.prefix.lo;
        ic.file_off    = cloc[i].off;
        ic.data_sum    = cloc[i].sum;
        ic.session_idx = c.session_idx;
        ic.pos         = c.pos;
        ic.age_ns      = c.age_ns;
        ic.used        = c.used;
        ic.made        = c.made;
        ic.resumed     = c.resumed;
        w.put(ic);
    }
    put_sessions(w, set.sessions);
    return std::move(w.buf);
}

/* (local) Put the write tally into a built index's IdxHead::reserved, before its checksum. */
void set_index_tally(std::vector<uint8_t>* idx, uint64_t total) {
    if (idx->size() >= sizeof(IdxHead))
        std::memcpy(idx->data() + offsetof(IdxHead, reserved), &total, sizeof(total));
}

uint64_t super_sum(const SnapSuper& sb) {
    return kvsnap_payload_sum(&sb, offsetof(SnapSuper, sb_sum));
}

/* The valid superblock with the highest generation in the 8 KiB super area, or false. */
bool pick_super(const uint8_t* area, SnapSuper* best) {
    bool found = false;
    for (int slot = 0; slot < 2; ++slot) {
        SnapSuper sb{};
        std::memcpy(&sb, area + (size_t)slot * kSuperSlot, sizeof(sb));
        if (sb.magic != kMagicHead || sb.version != kVersion2 || sb.gen == 0) continue;
        if ((sb.gen % 2) != (uint64_t)slot || super_sum(sb) != sb.sb_sum) continue;
        if (!found || sb.gen > best->gen) { *best = sb; found = true; }
    }
    return found;
}

/* One aligned 4 KiB write of `sb` into its slot. With `torn`, only the first 64 bytes of the new
 * superblock land over `old_slot` (tests: a write torn mid-sector). */
bool write_super(DirectFile& df, const SnapSuper& sb, const uint8_t* old_slot, bool torn) {
    AlignedBuf b;
    if (!b.alloc(kSuperSlot)) return false;
    if (torn && old_slot) {
        std::memcpy(b.ptr, old_slot, kSuperSlot);
        std::memcpy(b.ptr, &sb, 64);
    } else {
        std::memset(b.ptr, 0, kSuperSlot);
        std::memcpy(b.ptr, &sb, sizeof(sb));
    }
    return df.write_at(b.ptr, (int64_t)((sb.gen % 2) * kSuperSlot), (int64_t)kSuperSlot) == RAD_OK;
}

SnapSuper make_super(const KvSnapMeta& meta, const Geo& g, uint64_t gen, uint64_t save_wall,
                     uint64_t index_off, uint64_t index_bytes, uint64_t index_sum,
                     uint64_t file_bytes, uint64_t live_bytes) {
    SnapSuper sb{};
    sb.magic               = kMagicHead;
    sb.version             = kVersion2;
    sb.gen                 = gen;
    sb.fingerprint         = meta.fingerprint;
    sb.saved_wall_ns       = save_wall;
    sb.block_size          = meta.block_size;
    sb.entry_bytes         = meta.entry_bytes;
    sb.ckpt_bytes          = meta.ckpt_bytes;
    sb.checkpoint_interval = meta.checkpoint_interval;
    sb.entry_stride        = g.entry_stride;
    sb.ckpt_stride         = g.ckpt_stride;
    sb.index_off           = index_off;
    sb.index_bytes         = index_bytes;
    sb.index_sum           = index_sum;
    sb.file_bytes          = file_bytes;
    sb.live_bytes          = live_bytes;
    sb.sb_sum              = super_sum(sb);
    return sb;
}

/* Free bytes on the volume that holds `path`, or the test override. False when not known. */
bool free_space(const std::string& path, const KvSnapState* st, uint64_t* avail) {
    if (st && st->free_bytes_override >= 0) {
        *avail = (uint64_t)st->free_bytes_override;
        return true;
    }
    std::error_code ec;
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    const std::filesystem::space_info sp =
        std::filesystem::space(parent.empty() ? std::filesystem::path(".") : parent, ec);
    if (ec) return false;
    *avail = (uint64_t)sp.available;
    return true;
}

/* Clear everything a load or save fills; keep the knobs (sample size, test hooks). */
void reset_state(KvSnapState* st) {
    if (!st) return;
    KvSnapState fresh;
    fresh.sample_reused       = st->sample_reused;
    fresh.fail_after_step     = st->fail_after_step;
    fresh.tear_super          = st->tear_super;
    fresh.free_bytes_override = st->free_bytes_override;
    fresh.written_total       = st->written_total;   /* (local) a tally, not generation state */
    *st = std::move(fresh);
}

/* The new generation's records and extents, after a save committed it. */
void commit_state(KvSnapState* st, const SaveSet& set, const Geo& g, uint64_t gen,
                  const std::vector<Loc>& eloc, const std::vector<Loc>& cloc,
                  uint64_t index_off, uint64_t index_ext, uint64_t file_bytes,
                  uint64_t live_bytes, const std::vector<char>& e_new,
                  const std::vector<char>& c_new) {
    reset_state(st);
    st->valid      = true;
    st->gen        = gen;
    st->file_bytes = file_bytes;
    st->live_bytes = live_bytes;
    st->entries.reserve(set.entries.size());
    st->live.reserve(set.entries.size() + set.ckpts.size() + 1);
    for (size_t i = 0; i < set.entries.size(); ++i) {
        st->entries[set.entries[i].key] = eloc[i];
        st->live.emplace_back(eloc[i].off, g.entry_stride);
        if (e_new[i]) st->synced_entries.emplace_back(set.entries[i].key, set.entries[i].host_slot);
    }
    for (size_t i = 0; i < set.ckpts.size(); ++i) {
        st->ckpts[set.ckpts[i].prefix] = cloc[i];
        st->live.emplace_back(cloc[i].off, g.ckpt_stride);
        if (c_new[i]) st->synced_ckpts.emplace_back(set.ckpts[i].prefix, set.ckpts[i].slot);
    }
    st->live.emplace_back(index_off, index_ext);
    std::sort(st->live.begin(), st->live.end());
}

/* Full save: the v2 layout into `<path>.tmp` (superblock gen in slot gen % 2, the other slot
 * zero, payloads from 8192, index last), synced, then renamed over `path`. */
int save_full(const std::string& path, const KvSnapMeta& meta, const Geo& g, const SaveSet& set,
              const HostArena& arena, const HostArena* ck_store, uint64_t gen, uint64_t save_wall,
              uint64_t tally_base, KvSnapResult* out, KvSnapState* state) {
    std::vector<Loc> eloc(set.entries.size()), cloc(set.ckpts.size());
    uint64_t off = kSuperArea;
    for (auto& l : eloc) { l.off = off; off += g.entry_stride; }
    for (auto& l : cloc) { l.off = off; off += g.ckpt_stride; }
    const uint64_t index_off = off;

    /* Ensure parent directory exists. */
    {
        std::error_code ec;
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    }

    /* The temp file sits beside the old file until the rename: it needs its live bytes plus the
     * margin free, or the save is skipped and the old file (if any) stays as it is. */
    {
        const uint64_t need = (uint64_t)set.entries.size() * g.entry_stride +
                              (uint64_t)set.ckpts.size() * g.ckpt_stride + kFreeMargin;
        uint64_t avail = 0;
        if (free_space(path, state, &avail) && avail < need) {
            RAD_WARN("kv snap: not enough disk space for a full snapshot (%llu MiB free, %llu MiB "
                     "needed); skipped the save", (unsigned long long)(avail >> 20),
                     (unsigned long long)(need >> 20));
            return RAD_E_FULL;
        }
    }

    const std::string tmp = path + ".tmp";
    DirectFile df;
    if (df.open(tmp.c_str(), RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC |
                                 RAD_DIO_ALLOW_BUFFERED | RAD_DIO_NOSHARE_WRITE) != RAD_OK) {
        RAD_WARN("kv snap: cannot open %s for writing", tmp.c_str());
        return RAD_E_IO;
    }

    DirectWriter w(df);
    bool ok = w.init() && w.write_zeros(kSuperArea);
    for (size_t i = 0; ok && i < set.entries.size(); ++i) {
        const void* src = arena.at(set.entries[i].host_slot);
        if (!src) { ok = false; break; }
        eloc[i].sum = kvsnap_payload_sum(src, (size_t)g.entry_bytes);
        ok = w.write(src, (size_t)g.entry_bytes) && w.write_zeros(g.entry_stride - g.entry_bytes);
    }
    for (size_t i = 0; ok && i < set.ckpts.size(); ++i) {
        const void* src = ck_store ? ck_store->at(set.ckpts[i].slot) : nullptr;
        if (!src) { ok = false; break; }
        cloc[i].sum = kvsnap_payload_sum(src, (size_t)g.ckpt_bytes);
        ok = w.write(src, (size_t)g.ckpt_bytes) && w.write_zeros(g.ckpt_stride - g.ckpt_bytes);
    }
    std::vector<uint8_t> idx;
    uint64_t index_ext = 0, index_sum = 0, this_save = 0;
    if (ok) {
        idx = build_index(gen, set, eloc, cloc);
        index_ext = align_up_u64(idx.size(), kAlign);
        /* (local) What this save hands the file: everything so far (written or staged), the
         * padded index and one superblock slot; the same sum as `written` below. */
        this_save = (uint64_t)(w.written + (int64_t)w.used) + index_ext + kSuperSlot;
        set_index_tally(&idx, tally_base + this_save);
        index_sum = kvsnap_payload_sum(idx.data(), idx.size());
        ok = w.write(idx.data(), idx.size()) && w.write_zeros(index_ext - idx.size()) &&
             w.flush_stage();
    }
    const uint64_t file_bytes = index_off + index_ext;
    const uint64_t live_bytes = (uint64_t)set.entries.size() * g.entry_stride +
                                (uint64_t)set.ckpts.size() * g.ckpt_stride + index_ext;
    if (ok) {
        const SnapSuper sb = make_super(meta, g, gen, save_wall, index_off, idx.size(), index_sum,
                                        file_bytes, live_bytes);
        ok = write_super(df, sb, nullptr, false);
    }
    if (ok) ok = sync_direct(df);
    const int64_t written = w.written + (int64_t)kSuperSlot;
    /* Closed before the rename: MoveFileExA fails on an open target or source. */
    df.close();

    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        RAD_WARN("kv snap: failed writing %s", tmp.c_str());
        return RAD_E_IO;
    }
    if (!atomic_replace(tmp, path)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        RAD_WARN("kv snap: failed renaming %s -> %s", tmp.c_str(), path.c_str());
        return RAD_E_IO;
    }

    if (state) {
        const std::vector<char> all_e(set.entries.size(), 1), all_c(set.ckpts.size(), 1);
        commit_state(state, set, g, gen, eloc, cloc, index_off, index_ext, file_bytes, live_bytes,
                     all_e, all_c);
        state->source_version = (int)kVersion2;
        state->written_total  = tally_base + this_save;
    }
    if (out) {
        out->bytes          = (int64_t)file_bytes;
        out->bytes_written  = written;
        out->written_total  = (int64_t)(tally_base + this_save);
        out->payload_bytes  = (int64_t)(live_bytes - index_ext);
        out->index_bytes    = (int64_t)idx.size();
        out->entries_new    = (int64_t)set.entries.size();
        out->ckpts_new      = (int64_t)set.ckpts.size();
        out->file_bytes     = (int64_t)file_bytes;
        out->live_bytes     = (int64_t)live_bytes;
        out->gen            = gen;
        out->version        = (int)kVersion2;
    }
    return RAD_OK;
}

/* save_delta's answer when the delta cannot go ahead: do a full save for `reason`. */
constexpr int kNeedFull = 1;
/* save_delta's answer when the disk is too full: nothing written, gen N kept, no full save. */
constexpr int kKeptPrevious = 2;

/* Delta save, plan steps 2-13. RAD_OK: committed gen N+1. kNeedFull: nothing written, `*reason`
 * says why a full save must run instead. kKeptPrevious: low disk space, nothing written, `st`
 * still describes gen N. Negative: an I/O error (or a test hook) after writes
 * began; gen N on disk is intact, and the caller does not retry. */
int save_delta(const std::string& path, const KvSnapMeta& meta, const Geo& g, const SaveSet& set,
               const HostArena& arena, const HostArena* ck_store, uint64_t save_wall,
               KvSnapResult* out, KvSnapState* st, std::string* reason) {
    /* Step 2: the file must still be the generation this engine knows. No write sharing: a second
     * writer cannot open it meanwhile. */
    DirectFile df;
    if (df.open(path.c_str(), RAD_DIO_WRITE | RAD_DIO_ALLOW_BUFFERED | RAD_DIO_NOSHARE_WRITE) !=
        RAD_OK) {
        *reason = "gen-mismatch";
        return kNeedFull;
    }
    const int64_t cur_size = df.size();
    AlignedBuf area;
    SnapSuper sb{};
    if (cur_size < (int64_t)kSuperArea || !area.alloc(kSuperArea) ||
        df.read_at(area.ptr, 0, (int64_t)kSuperArea) != RAD_OK || !pick_super(area.ptr, &sb) ||
        sb.gen != st->gen || sb.file_bytes != st->file_bytes ||
        cur_size < (int64_t)sb.file_bytes || sb.fingerprint != meta.fingerprint ||
        sb.block_size != meta.block_size || sb.entry_bytes != meta.entry_bytes ||
        sb.ckpt_bytes != meta.ckpt_bytes || sb.checkpoint_interval != meta.checkpoint_interval ||
        sb.entry_stride != g.entry_stride || sb.ckpt_stride != g.ckpt_stride) {
        df.close();
        *reason = "gen-mismatch";
        return kNeedFull;
    }
    const uint64_t gen = st->gen + 1;

    /* Step 3: a record is reused when its slot carries the bit AND gen N has its key. */
    const size_t ne = set.entries.size(), nc = set.ckpts.size();
    std::vector<Loc>  eloc(ne), cloc(nc);
    std::vector<char> e_new(ne, 1), c_new(nc, 1);
    int64_t n_reused_e = 0, n_reused_c = 0;
    for (size_t i = 0; i < ne; ++i) {
        if (!set.entries[i].synced) continue;
        auto it = st->entries.find(set.entries[i].key);
        if (it == st->entries.end()) continue;
        eloc[i] = it->second;
        e_new[i] = 0;
        ++n_reused_e;
    }
    for (size_t i = 0; i < nc; ++i) {
        if (!set.ckpts[i].synced) continue;
        auto it = st->ckpts.find(set.ckpts[i].prefix);
        if (it == st->ckpts.end()) continue;
        cloc[i] = it->second;
        c_new[i] = 0;
        ++n_reused_c;
    }

    /* A sample of reused slots hashed against the index: a slot whose bytes changed without its
     * bit being cleared (a missed clear) would be saved stale. */
    if (st->sample_reused > 0 && n_reused_e + n_reused_c > 0) {
        std::vector<std::pair<const void*, std::pair<size_t, uint64_t>>> reused;
        reused.reserve((size_t)(n_reused_e + n_reused_c));
        for (size_t i = 0; i < ne; ++i)
            if (!e_new[i]) reused.push_back({ arena.at(set.entries[i].host_slot),
                                              { (size_t)g.entry_bytes, eloc[i].sum } });
        for (size_t i = 0; i < nc; ++i)
            if (!c_new[i]) reused.push_back({ ck_store ? ck_store->at(set.ckpts[i].slot) : nullptr,
                                              { (size_t)g.ckpt_bytes, cloc[i].sum } });
        const size_t want = std::min(reused.size(), (size_t)st->sample_reused);
        for (size_t k = 0; k < want; ++k) {
            const auto& r = reused[k * reused.size() / want];
            if (!r.first || kvsnap_payload_sum(r.first, r.second.first) != r.second.second) {
                RAD_WARN("kv snap: a reused slot no longer matches generation %llu on disk (a "
                         "missed snap_synced clear); writing a full snapshot",
                         (unsigned long long)st->gen);
                df.close();
                *reason = "sample-mismatch";
                return kNeedFull;
            }
        }
    }

    /* Step 5: free space is the gaps between gen N's extents in [8192, file_bytes), plus the
     * tail. Never inside a gen N extent, also not one of an entry the restore skipped. */
    std::vector<std::pair<uint64_t, uint64_t>> live = st->live;   /* sorted (off, len) */
    std::sort(live.begin(), live.end());
    std::vector<std::pair<uint64_t, uint64_t>> gaps;
    uint64_t cur = kSuperArea;
    for (const auto& x : live) {
        if (x.first > cur) gaps.emplace_back(cur, x.first - cur);
        cur = std::max(cur, x.first + x.second);
    }
    uint64_t tail = std::max(cur, st->file_bytes);
    const uint64_t old_file_bytes = st->file_bytes;

    auto first_fit = [&](uint64_t len) -> uint64_t {
        for (auto& gp : gaps) {
            if (gp.second < len) continue;
            const uint64_t o = gp.first;
            gp.first += len;
            gp.second -= len;
            return o;
        }
        const uint64_t o = tail;
        tail += len;
        return o;
    };

    /* Step 6: checkpoints first-fit, then entries in contiguous runs (a gap only when it holds
     * kGapMinStrides strides, else the tail), then the index first-fit. */
    for (size_t i = 0; i < nc; ++i)
        if (c_new[i]) cloc[i].off = first_fit(g.ckpt_stride);
    {
        size_t i = 0;
        auto next_new = [&]() {
            while (i < ne && !e_new[i]) ++i;
            return i < ne;
        };
        for (auto& gp : gaps) {
            uint64_t room = gp.second / g.entry_stride;
            if (room < kGapMinStrides) continue;
            while (room > 0 && next_new()) {
                eloc[i++].off = gp.first;
                gp.first += g.entry_stride;
                gp.second -= g.entry_stride;
                --room;
            }
        }
        while (next_new()) {
            eloc[i++].off = tail;
            tail += g.entry_stride;
        }
    }
    /* The index after the entries: it is written after them, so at the tail it must be the
     * highest extent, or NTFS zero-fills the range below it first. */
    const uint64_t idx_bytes = index_size(set, meta.block_size);
    const uint64_t index_ext = align_up_u64(idx_bytes, kAlign);
    const uint64_t index_off = first_fit(index_ext);

    /* The new generation's extents; assert that no new one overlaps a gen N extent. */
    uint64_t new_file_bytes = index_off + index_ext;
    uint64_t new_live = index_ext;
    int64_t  in_gaps = 0;
    struct Job { uint64_t off; const void* src; uint64_t bytes, stride; uint64_t* sum; };
    std::vector<Job> jobs;
    jobs.reserve(ne + nc);
    for (size_t i = 0; i < ne; ++i) {
        new_file_bytes = std::max(new_file_bytes, eloc[i].off + g.entry_stride);
        new_live += g.entry_stride;
        if (e_new[i])
            jobs.push_back({ eloc[i].off, arena.at(set.entries[i].host_slot), g.entry_bytes,
                             g.entry_stride, &eloc[i].sum });
    }
    for (size_t i = 0; i < nc; ++i) {
        new_file_bytes = std::max(new_file_bytes, cloc[i].off + g.ckpt_stride);
        new_live += g.ckpt_stride;
        if (c_new[i])
            jobs.push_back({ cloc[i].off, ck_store ? ck_store->at(set.ckpts[i].slot) : nullptr,
                             g.ckpt_bytes, g.ckpt_stride, &cloc[i].sum });
    }
    auto off_bad = [](uint64_t off) { return off < kSuperArea || off % kAlign != 0; };
    auto overlaps_live = [&](uint64_t off, uint64_t len) {
        auto it = std::upper_bound(live.begin(), live.end(), std::make_pair(off, ~(uint64_t)0));
        if (it != live.end() && it->first < off + len) return true;
        if (it != live.begin()) {
            --it;
            if (it->first + it->second > off) return true;
        }
        return false;
    };
    bool overlap = off_bad(index_off) || overlaps_live(index_off, index_ext);
    if (index_off < old_file_bytes) in_gaps += (int64_t)index_ext;
    for (const Job& j : jobs) {
        if (!j.src) {
            df.close();
            RAD_WARN("kv snap: a slot to save has no host memory; writing a full snapshot");
            *reason = "no-state";
            return kNeedFull;
        }
        overlap = overlap || off_bad(j.off) || overlaps_live(j.off, j.stride);
        if (j.off < old_file_bytes) in_gaps += (int64_t)j.stride;
    }
    if (overlap) {
        df.close();
        RAD_ERR("kv snap: delta allocation overlaps generation %llu (a bug); writing a full "
                "snapshot instead", (unsigned long long)st->gen);
        *reason = "alloc-overlap";
        return kNeedFull;
    }

    /* The only full-save rule besides a mismatch: the new generation's file would exceed 1.5 x its
     * live bytes (the superblock area not counted), so a rewrite compacts it. */
    /* (local) The limit is KvSnapMeta::compact_pct (--prefix-cache-file-compact), 150 upstream. */
    if ((new_file_bytes - kSuperArea) * 100 > new_live * (uint64_t)meta.compact_pct) {
        df.close();
        *reason = "compaction";
        return kNeedFull;
    }

    /* The file grows to the highest new extent during the save, before the truncate. */
    /* Low space never falls back to a full save, which needs the old file plus a whole temp file:
     * gen N stays as it is and nothing is written. */
    if (tail > (uint64_t)cur_size) {
        uint64_t avail = 0;
        if (free_space(path, st, &avail) && avail < tail - (uint64_t)cur_size + kFreeMargin) {
            df.close();
            RAD_WARN("kv snap: not enough disk space for a delta; kept the previous snapshot "
                     "(generation %llu)", (unsigned long long)st->gen);
            return kKeptPrevious;
        }
    }

    /* Known before any write: a test that stops the save early reads where the new extents went. */
    if (out) {
        out->bytes_in_gaps = in_gaps;
        out->gen           = gen;
    }

    auto hook = [&](int step) {
        if (st->fail_after_step != step) return false;
        RAD_WARN("kv snap: test hook: delta save gen %llu stops after step %d",
                 (unsigned long long)gen, step);
        return true;
    };

    /* Step 7: payloads in ascending file order, staged into 16 MiB aligned writes with a seek per
     * run, so tail writes extend the file in order. */
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.off < b.off; });
    DirectWriter w(df);
    bool ok = w.init();
    uint64_t payload_written = 0;
    for (size_t k = 0; ok && k < jobs.size(); ++k) {
        const Job& j = jobs[k];
        *j.sum = kvsnap_payload_sum(j.src, (size_t)j.bytes);
        ok = w.seek((int64_t)j.off) && w.write(j.src, (size_t)j.bytes) &&
             w.write_zeros(j.stride - j.bytes);
        payload_written += j.stride;
    }
    if (ok) ok = w.flush_stage();
    if (!ok) {
        RAD_WARN("kv snap: delta save to %s failed writing payloads; generation %llu kept",
                 path.c_str(), (unsigned long long)st->gen);
        return RAD_E_IO;
    }
    if (hook(7)) return RAD_E_IO;

    /* Step 8: the index of gen N+1, new and reused offsets. */
    std::vector<uint8_t> idx = build_index(gen, set, eloc, cloc);
    if ((uint64_t)idx.size() != idx_bytes) {
        RAD_ERR("kv snap: index size %llu != planned %llu (a bug); generation %llu kept",
                (unsigned long long)idx.size(), (unsigned long long)idx_bytes,
                (unsigned long long)st->gen);
        return RAD_E_STATE;
    }
    /* (local) The payloads (flushed above), the padded index and one superblock slot: the same
     * sum as out->bytes_written below. */
    const uint64_t tally_base = st->written_total;
    const uint64_t this_save = (uint64_t)(w.written + (int64_t)w.used) + index_ext + kSuperSlot;
    set_index_tally(&idx, tally_base + this_save);
    const uint64_t index_sum = kvsnap_payload_sum(idx.data(), idx.size());
    ok = w.seek((int64_t)index_off) && w.write(idx.data(), idx.size()) &&
         w.write_zeros(index_ext - idx.size()) && w.flush_stage();
    if (!ok) {
        RAD_WARN("kv snap: delta save to %s failed writing the index; generation %llu kept",
                 path.c_str(), (unsigned long long)st->gen);
        return RAD_E_IO;
    }
    if (hook(8)) return RAD_E_IO;

    /* Step 9: payload, index and the new file size are durable. */
    if (!sync_direct(df)) {
        RAD_WARN("kv snap: delta save to %s failed to sync; generation %llu kept", path.c_str(),
                 (unsigned long long)st->gen);
        return RAD_E_IO;
    }
    if (hook(9)) return RAD_E_IO;

    /* Step 10: superblock N+1 into slot (N+1) % 2, which holds gen N-1 that nothing needs. */
    const SnapSuper nsb = make_super(meta, g, gen, save_wall, index_off, idx_bytes, index_sum,
                                     new_file_bytes, new_live);
    const uint8_t* old_slot = area.ptr + (gen % 2) * kSuperSlot;
    if (st->tear_super && st->fail_after_step == 10) {
        (void)write_super(df, nsb, old_slot, /*torn=*/true);
        (void)sync_direct(df);
        hook(10);
        return RAD_E_IO;
    }
    if (!write_super(df, nsb, nullptr, false)) {
        RAD_WARN("kv snap: delta save to %s failed writing the superblock", path.c_str());
        return RAD_E_IO;
    }
    if (hook(10)) return RAD_E_IO;

    /* Step 11: the durable superblock is the commit point. */
    if (!sync_direct(df)) {
        RAD_WARN("kv snap: delta save to %s failed to sync the superblock", path.c_str());
        return RAD_E_IO;
    }
    if (hook(11)) return RAD_E_IO;

    /* Step 12: shrink to the new generation. A torn gen N+2 superblock falls back to N+1, so gen N
     * is never read again. A failed truncate only leaves dead bytes past file_bytes. */
    const int64_t now_size = df.size();
    if (now_size > (int64_t)new_file_bytes) {
        if (!set_size_direct(df, (int64_t)new_file_bytes) || !sync_direct(df))
            RAD_WARN("kv snap: could not shrink %s to %llu bytes", path.c_str(),
                     (unsigned long long)new_file_bytes);
    }
    if (hook(12)) return RAD_E_IO;
    df.close();

    /* Step 13. */
    commit_state(st, set, g, gen, eloc, cloc, index_off, index_ext, new_file_bytes, new_live,
                 e_new, c_new);
    st->source_version = (int)kVersion2;
    st->written_total  = tally_base + this_save;
    if (out) {
        out->bytes          = (int64_t)new_file_bytes;
        out->bytes_written  = w.written + (int64_t)kSuperSlot;
        out->written_total  = (int64_t)(tally_base + this_save);
        out->payload_bytes  = (int64_t)payload_written;
        out->index_bytes    = (int64_t)idx_bytes;
        out->entries_reused = n_reused_e;
        out->ckpts_reused   = n_reused_c;
        out->entries_new    = (int64_t)ne - n_reused_e;
        out->ckpts_new      = (int64_t)nc - n_reused_c;
        out->bytes_in_gaps  = in_gaps;
        out->file_bytes     = (int64_t)new_file_bytes;
        out->live_bytes     = (int64_t)new_live;
        out->gen            = gen;
        out->version        = (int)kVersion2;
    }
    return RAD_OK;
}

}  /* namespace */

int kvsnap_save(const std::string& path,
                const KvSnapMeta& meta,
                const PrefixCache& prefix,
                const IdleTiers& tiers,
                const HostArena* ck_store,
                KvSnapResult* out,
                KvSnapState* state) {
    if (out) *out = KvSnapResult{};
    if (path.empty() || !prefix.enabled() || !tiers.host_on()) return RAD_E_INVAL;
    if (meta.block_size <= 0 || meta.entry_bytes <= 0) return RAD_E_INVAL;
    if (state) {
        state->synced_entries.clear();
        state->synced_ckpts.clear();
    }

    const uint64_t t0 = rad_mono_ns();
    const uint64_t save_wall = wall_now_ns();
    const uint64_t tally_base = state ? state->written_total : 0;   /* (local) */
    if (out) out->written_total = (int64_t)tally_base;

    SaveSet set;
    collect(meta, prefix, tiers, ck_store, t0, &set);
    if (out) { out->ckpts_dropped = set.ckpts_dropped; out->ckpts_orphan = set.ckpts_orphan; }

    if (set.entries.empty() && set.ckpts.empty()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        reset_state(state);
        if (out) out->seconds = (double)(rad_mono_ns() - t0) * 1e-9;
        return RAD_OK;
    }

    Geo g;
    g.entry_bytes  = (uint64_t)meta.entry_bytes;
    g.ckpt_bytes   = meta.ckpt_bytes > 0 ? (uint64_t)meta.ckpt_bytes : 0;
    g.entry_stride = align_up_u64(g.entry_bytes, kAlign);
    g.ckpt_stride  = align_up_u64(g.ckpt_bytes, kAlign);
    const HostArena& arena = tiers.arena();

    std::string reason;
    if (!state) {
        reason = "no-state";
    } else if (!state->valid) {
        reason = state->source_version == (int)kVersion ? "v1" : "no-state";
    } else {
        const int rc = save_delta(path, meta, g, set, arena, ck_store, save_wall, out, state,
                                  &reason);
        if (rc == RAD_OK) {
            if (out) {
                out->entries  = (int64_t)set.entries.size();
                out->ckpts    = (int64_t)set.ckpts.size();
                out->sessions = (int64_t)set.sessions.size();
                out->seconds  = (double)(rad_mono_ns() - t0) * 1e-9;
            }
            return RAD_OK;
        }
        if (rc < 0) return rc;
        if (rc == kKeptPrevious) {
            if (out) {
                out->gen = state->gen;
                out->seconds = (double)(rad_mono_ns() - t0) * 1e-9;
            }
            return RAD_E_FULL;
        }
    }

    const uint64_t gen = (state ? state->gen : 0) + 1;
    const int rc = save_full(path, meta, g, set, arena, ck_store, gen, save_wall, tally_base, out,
                             state);
    if (rc != RAD_OK) {
        reset_state(state);
        return rc;
    }
    if (out) {
        out->entries     = (int64_t)set.entries.size();
        out->ckpts       = (int64_t)set.ckpts.size();
        out->sessions    = (int64_t)set.sessions.size();
        out->full_reason = reason;
        out->seconds     = (double)(rad_mono_ns() - t0) * 1e-9;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ load */

namespace {

struct LoadEntry {
    BlockHash            key;
    int64_t              depth = 0;
    uint64_t             age_ns = 0;
    uint8_t              n_children = 0;
    uint64_t             file_off = 0;
    uint64_t             sum = 0;       /* (local) v2 only */
    std::vector<int32_t> tokens;
};
struct LoadCkpt {
    BlockHash prefix;
    uint64_t  session_idx = 0;
    int64_t   pos = 0;
    uint64_t  age_ns = 0;
    uint64_t  used = 0, made = 0, resumed = 0;
    uint64_t  file_off = 0;
    uint64_t  sum = 0;
};
struct LoadSession {
    uint64_t               session_idx = 0;
    int64_t                n_tokens = 0;
    uint64_t               first_age_ns = 0;
    uint64_t               last_age_ns = 0;
    std::string            label;
    std::vector<BlockHash> chain;
};

/* One file's records, whichever format they came from. */
struct Parsed {
    int                      version = 0;
    bool                     has_sums = false;
    uint64_t                 saved_wall_ns = 0;
    uint64_t                 meta_bytes = 0;
    SnapSuper                sb{};            /* v2 */
    uint64_t                 written_total = 0;  /* v2: IdxHead::reserved, the write tally */
    std::vector<LoadEntry>   entries;
    std::vector<LoadCkpt>    ckpts;
    std::vector<LoadSession> sessions;
};

bool read_sessions(BufReader& mr, std::vector<LoadSession>* out, const std::string& path) {
    for (size_t i = 0; i < out->size(); ++i) {
        LoadSession& s = (*out)[i];
        uint32_t llen = 0, clen = 0;
        if (!mr.get(&s.session_idx) || !mr.get(&s.n_tokens) ||
            !mr.get(&s.first_age_ns) || !mr.get(&s.last_age_ns) || !mr.get(&llen)) {
            RAD_WARN("kv snap: %s corrupt session table; starting cold", path.c_str());
            return false;
        }
        if (llen > mr.n - mr.off) {
            RAD_WARN("kv snap: %s corrupt session label; starting cold", path.c_str());
            return false;
        }
        s.label.resize(llen);
        if (!mr.get_bytes(s.label.data(), llen) || !mr.get(&clen)) {
            RAD_WARN("kv snap: %s corrupt session label; starting cold", path.c_str());
            return false;
        }
        if ((uint64_t)clen * 16ull > mr.n - mr.off) {
            RAD_WARN("kv snap: %s corrupt session chain; starting cold", path.c_str());
            return false;
        }
        s.chain.resize(clen);
        for (uint32_t k = 0; k < clen; ++k) {
            if (!mr.get(&s.chain[k].hi) || !mr.get(&s.chain[k].lo)) {
                RAD_WARN("kv snap: %s corrupt session chain; starting cold", path.c_str());
                return false;
            }
        }
    }
    return true;
}

/* The v1 layout: header, metadata, packed payloads, footer (the pre-v2 code path). */
int parse_v1(const std::string& path, const KvSnapMeta& meta, DirectFile& df, int64_t file_size,
             Parsed* ps) {
    if (file_size < (int64_t)(sizeof(SnapHeader) + sizeof(SnapFooter))) {
        RAD_WARN("kv snap: %s is truncated (%lld bytes); starting cold",
                 path.c_str(), (long long)file_size);
        return RAD_E_FORMAT;
    }

    SnapHeader hdr{};
    SnapFooter ftr{};
    if (df.read_at(&hdr, 0, (int64_t)sizeof(hdr)) != RAD_OK) return RAD_E_IO;
    if (df.read_at(&ftr, file_size - (int64_t)sizeof(ftr), (int64_t)sizeof(ftr)) != RAD_OK)
        return RAD_E_IO;

    if (hdr.magic != kMagicHead || hdr.version != kVersion ||
        ftr.magic != kMagicFoot || ftr.version != kVersion ||
        hdr.total_bytes != (uint64_t)file_size || ftr.total_bytes != (uint64_t)file_size) {
        RAD_WARN("kv snap: %s header/footer invalid or truncated; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    if (hdr.fingerprint != meta.fingerprint) {
        RAD_WARN("kv snap: %s fingerprint mismatch (model or KV layout changed); starting cold",
                 path.c_str());
        return RAD_E_FORMAT;
    }
    if (hdr.block_size != meta.block_size || hdr.entry_bytes != meta.entry_bytes ||
        hdr.ckpt_bytes != meta.ckpt_bytes || hdr.checkpoint_interval != meta.checkpoint_interval) {
        RAD_WARN("kv snap: %s geometry mismatch; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    if (hdr.meta_bytes > kMaxMeta ||
        sizeof(SnapHeader) + hdr.meta_bytes > hdr.entry_data_off ||
        hdr.entry_data_off > hdr.ckpt_data_off ||
        hdr.ckpt_data_off > (uint64_t)file_size - sizeof(SnapFooter)) {
        RAD_WARN("kv snap: %s section bounds invalid; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    if (hdr.n_entries > ((hdr.ckpt_data_off - hdr.entry_data_off) / (uint64_t)hdr.entry_bytes)) {
        RAD_WARN("kv snap: %s entry payload bounds invalid; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    if (hdr.n_ckpts > 0 &&
        (hdr.ckpt_bytes <= 0 ||
         hdr.n_ckpts > (((uint64_t)file_size - sizeof(SnapFooter) - hdr.ckpt_data_off) /
                        (uint64_t)hdr.ckpt_bytes))) {
        RAD_WARN("kv snap: %s checkpoint payload bounds invalid; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }

    std::vector<uint8_t> mbuf((size_t)hdr.meta_bytes);
    if (hdr.meta_bytes > 0 &&
        df.read_at(mbuf.data(), (int64_t)sizeof(SnapHeader), (int64_t)mbuf.size()) != RAD_OK) {
        RAD_WARN("kv snap: %s failed reading metadata; starting cold", path.c_str());
        return RAD_E_IO;
    }
    uint64_t cksum = 1469598103934665603ull;
    kvsnap_hash_bytes(&cksum, mbuf.data(), mbuf.size());
    if (cksum != hdr.meta_checksum) {
        RAD_WARN("kv snap: %s metadata checksum mismatch; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }

    BufReader mr{ mbuf.data(), mbuf.size(), 0 };
    ps->entries.resize((size_t)hdr.n_entries);
    for (size_t i = 0; i < ps->entries.size(); ++i) {
        LoadEntry& e = ps->entries[i];
        e.file_off = hdr.entry_data_off + (uint64_t)i * (uint64_t)hdr.entry_bytes;
        e.tokens.resize((size_t)hdr.block_size);
        if (!mr.get(&e.key.hi) || !mr.get(&e.key.lo) || !mr.get(&e.depth) ||
            !mr.get(&e.age_ns) || !mr.get(&e.n_children) ||
            !mr.get_bytes(e.tokens.data(), e.tokens.size() * sizeof(int32_t))) {
            RAD_WARN("kv snap: %s corrupt entry table; starting cold", path.c_str());
            return RAD_E_FORMAT;
        }
    }
    ps->ckpts.resize((size_t)hdr.n_ckpts);
    for (size_t i = 0; i < ps->ckpts.size(); ++i) {
        LoadCkpt& c = ps->ckpts[i];
        c.file_off = hdr.ckpt_data_off + (uint64_t)i * (uint64_t)hdr.ckpt_bytes;
        if (!mr.get(&c.prefix.hi) || !mr.get(&c.prefix.lo) || !mr.get(&c.session_idx) ||
            !mr.get(&c.pos) || !mr.get(&c.age_ns) || !mr.get(&c.used) ||
            !mr.get(&c.made) || !mr.get(&c.resumed)) {
            RAD_WARN("kv snap: %s corrupt checkpoint table; starting cold", path.c_str());
            return RAD_E_FORMAT;
        }
    }
    ps->sessions.resize((size_t)hdr.n_sessions);
    if (!read_sessions(mr, &ps->sessions, path)) return RAD_E_FORMAT;
    if (mr.off != mr.n) {
        RAD_WARN("kv snap: %s trailing metadata bytes; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    ps->version       = (int)kVersion;
    ps->has_sums      = false;
    ps->saved_wall_ns = hdr.saved_wall_ns;
    ps->meta_bytes    = hdr.meta_bytes;
    return RAD_OK;
}

/* (local) The v2 layout: the newest valid superblock, its index, every record's extent. */
int parse_v2(const std::string& path, const KvSnapMeta& meta, DirectFile& df, int64_t file_size,
             Parsed* ps) {
    if (file_size < (int64_t)kSuperArea) {
        RAD_WARN("kv snap: %s is truncated (%lld bytes); starting cold",
                 path.c_str(), (long long)file_size);
        return RAD_E_FORMAT;
    }
    AlignedBuf area;
    if (!area.alloc(kSuperArea)) return RAD_E_NOMEM;
    if (df.read_at(area.ptr, 0, (int64_t)kSuperArea) != RAD_OK) return RAD_E_IO;
    SnapSuper sb{};
    if (!pick_super(area.ptr, &sb)) {
        RAD_WARN("kv snap: %s has no valid superblock; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    if (sb.fingerprint != meta.fingerprint) {
        RAD_WARN("kv snap: %s fingerprint mismatch (model or KV layout changed); starting cold",
                 path.c_str());
        return RAD_E_FORMAT;
    }
    const uint64_t entry_stride = align_up_u64((uint64_t)std::max<int64_t>(meta.entry_bytes, 0), kAlign);
    const uint64_t ckpt_stride  = align_up_u64((uint64_t)std::max<int64_t>(meta.ckpt_bytes, 0), kAlign);
    if (sb.block_size != meta.block_size || sb.entry_bytes != meta.entry_bytes ||
        sb.ckpt_bytes != meta.ckpt_bytes || sb.checkpoint_interval != meta.checkpoint_interval ||
        sb.entry_stride != entry_stride || sb.ckpt_stride != ckpt_stride) {
        RAD_WARN("kv snap: %s geometry mismatch; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    const uint64_t index_ext = align_up_u64(sb.index_bytes, kAlign);
    if ((uint64_t)file_size < sb.file_bytes || sb.index_bytes > kMaxMeta ||
        sb.index_bytes < sizeof(IdxHead) || sb.index_off < kSuperArea ||
        sb.index_off % kAlign != 0 || sb.index_off + index_ext > sb.file_bytes) {
        RAD_WARN("kv snap: %s superblock bounds invalid or file truncated; starting cold",
                 path.c_str());
        return RAD_E_FORMAT;
    }
    /* The newest valid superblock's index must check out. Going to the older slot instead is not
     * safe: a crashed later save may have reused that generation's dead gaps. */
    AlignedBuf ib;
    if (!ib.alloc((size_t)index_ext)) return RAD_E_NOMEM;
    if (df.read_at(ib.ptr, (int64_t)sb.index_off, (int64_t)index_ext) != RAD_OK) {
        RAD_WARN("kv snap: %s failed reading the index; starting cold", path.c_str());
        return RAD_E_IO;
    }
    if (kvsnap_payload_sum(ib.ptr, (size_t)sb.index_bytes) != sb.index_sum) {
        RAD_WARN("kv snap: %s index checksum mismatch (generation %llu); starting cold",
                 path.c_str(), (unsigned long long)sb.gen);
        return RAD_E_FORMAT;
    }

    BufReader mr{ ib.ptr, (size_t)sb.index_bytes, 0 };
    IdxHead h{};
    if (!mr.get(&h) || h.magic != kMagicIdx || h.version != kVersion2 || h.gen != sb.gen) {
        RAD_WARN("kv snap: %s index header invalid; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    ps->written_total = h.reserved;
    const uint64_t erec = sizeof(IdxEntry) + 4ull * (uint64_t)meta.block_size;
    if (h.n_entries > sb.index_bytes / erec || h.n_ckpts > sb.index_bytes / sizeof(IdxCkpt) ||
        h.n_sessions > sb.index_bytes || (h.n_ckpts > 0 && meta.ckpt_bytes <= 0)) {
        RAD_WARN("kv snap: %s index counts invalid; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    auto extent_ok = [&](uint64_t off, uint64_t len) {
        return off % kAlign == 0 && off >= kSuperArea && off + len <= sb.file_bytes &&
               off + len > off;
    };
    ps->entries.resize((size_t)h.n_entries);
    for (size_t i = 0; i < ps->entries.size(); ++i) {
        LoadEntry& e = ps->entries[i];
        IdxEntry ie{};
        e.tokens.resize((size_t)meta.block_size);
        if (!mr.get(&ie) || !mr.get_bytes(e.tokens.data(), e.tokens.size() * sizeof(int32_t)) ||
            !extent_ok(ie.file_off, entry_stride)) {
            RAD_WARN("kv snap: %s corrupt entry table; starting cold", path.c_str());
            return RAD_E_FORMAT;
        }
        e.key        = BlockHash{ ie.key_hi, ie.key_lo };
        e.depth      = ie.depth;
        e.age_ns     = ie.age_ns;
        e.n_children = ie.n_children;
        e.file_off   = ie.file_off;
        e.sum        = ie.data_sum;
    }
    ps->ckpts.resize((size_t)h.n_ckpts);
    for (size_t i = 0; i < ps->ckpts.size(); ++i) {
        LoadCkpt& c = ps->ckpts[i];
        IdxCkpt ic{};
        if (!mr.get(&ic) || !extent_ok(ic.file_off, ckpt_stride)) {
            RAD_WARN("kv snap: %s corrupt checkpoint table; starting cold", path.c_str());
            return RAD_E_FORMAT;
        }
        c.prefix      = BlockHash{ ic.key_hi, ic.key_lo };
        c.session_idx = ic.session_idx;
        c.pos         = ic.pos;
        c.age_ns      = ic.age_ns;
        c.used        = ic.used;
        c.made        = ic.made;
        c.resumed     = ic.resumed;
        c.file_off    = ic.file_off;
        c.sum         = ic.data_sum;
    }
    ps->sessions.resize((size_t)h.n_sessions);
    if (!read_sessions(mr, &ps->sessions, path)) return RAD_E_FORMAT;
    if (mr.off != mr.n) {
        RAD_WARN("kv snap: %s trailing index bytes; starting cold", path.c_str());
        return RAD_E_FORMAT;
    }
    ps->version       = (int)kVersion2;
    ps->has_sums      = true;
    ps->saved_wall_ns = sb.saved_wall_ns;
    ps->meta_bytes    = sb.index_bytes;
    ps->sb            = sb;
    return RAD_OK;
}

}  /* namespace */

int kvsnap_load(const std::string& path,
                const KvSnapMeta& meta,
                PrefixCache* prefix,
                IdleTiers* tiers,
                HostArena* ck_store,
                KvSnapResult* out,
                KvSnapState* state) {
    if (out) *out = KvSnapResult{};
    reset_state(state);
    if (state) state->written_total = 0;   /* (local) the file's tally, if any, replaces it */
    if (path.empty() || !prefix || !tiers || !prefix->enabled() || !tiers->host_on())
        return RAD_E_INVAL;

    const uint64_t t0 = rad_mono_ns();
    {
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) && !ec) return RAD_E_NOTFOUND;
    }
    DirectFile df;
    if (df.open(path.c_str(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED) != RAD_OK) {
        if (errno == ENOENT) return RAD_E_NOTFOUND;
        RAD_WARN("kv snap: cannot open %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }

    const int64_t file_size = df.size();
    if (file_size < 0) return RAD_E_IO;
    if (file_size < 8) {
        RAD_WARN("kv snap: %s is truncated (%lld bytes); starting cold",
                 path.c_str(), (long long)file_size);
        return RAD_E_FORMAT;
    }

    /* (local) Dispatch on the version after the shared magic. A v2 superblock sits in slot
     * gen % 2, so a fresh gen 1 file has zeros at offset 0 and its superblock at 4096. */
    uint32_t head[2] = { 0, 0 }, head1[2] = { 0, 0 };
    if (df.read_at(head, 0, (int64_t)sizeof(head)) != RAD_OK) return RAD_E_IO;
    if (file_size >= (int64_t)(kSuperSlot + sizeof(head1)) &&
        df.read_at(head1, (int64_t)kSuperSlot, (int64_t)sizeof(head1)) != RAD_OK)
        return RAD_E_IO;
    const bool v2 = (head[0] == kMagicHead && head[1] == kVersion2) ||
                    (head1[0] == kMagicHead && head1[1] == kVersion2);
    Parsed ps;
    int prc = RAD_E_FORMAT;
    if (head[0] == kMagicHead && head[1] == kVersion) {
        prc = parse_v1(path, meta, df, file_size, &ps);
    } else if (v2) {
        prc = parse_v2(path, meta, df, file_size, &ps);
    } else {
        RAD_WARN("kv snap: %s header/footer invalid or truncated; starting cold", path.c_str());
    }
    if (prc != RAD_OK) return prc;

    std::vector<LoadEntry>&   all_entries  = ps.entries;
    std::vector<LoadCkpt>&    all_ckpts    = ps.ckpts;
    std::vector<LoadSession>& all_sessions = ps.sessions;
    const int64_t entry_bytes = meta.entry_bytes;
    const int64_t ckpt_bytes  = meta.ckpt_bytes;

    const uint64_t load_mono = rad_mono_ns();
    const uint64_t load_wall = wall_now_ns();
    const uint64_t since_save = load_wall > ps.saved_wall_ns ? load_wall - ps.saved_wall_ns : 0;
    const uint64_t ttl_ns = meta.ttl_s > 0 ? (uint64_t)meta.ttl_s * 1000000000ull : 0;
    auto mono_for_age = [&](uint64_t age) -> uint64_t {
        const uint64_t tot = since_save + age;
        return load_mono > tot ? load_mono - tot : 1ull;
    };

    /* Select entries up to HostArena capacity (entries are already sorted most-recent & shallowest
     * first, preserving prefix closure for chains stamped with one clock). */
    HostArena& arena = tiers->arena();
    const int64_t max_entries = arena.free_slots();
    std::vector<size_t> sel_entries;
    sel_entries.reserve((size_t)std::min<int64_t>(max_entries, (int64_t)all_entries.size()));
    std::unordered_set<BlockHash, BlockHashHash> kept_keys;
    kept_keys.reserve(sel_entries.capacity());

    int64_t skipped_exp = 0, skipped_cap = 0;
    for (size_t i = 0; i < all_entries.size(); ++i) {
        const LoadEntry& e = all_entries[i];
        if (ttl_ns > 0 && since_save + e.age_ns >= ttl_ns) {
            ++skipped_exp;
            continue;
        }
        if ((int64_t)sel_entries.size() >= max_entries) {
            ++skipped_cap;
            continue;
        }
        if (kept_keys.insert(e.key).second) sel_entries.push_back(i);
    }

    /* Select valid checkpoints whose prefix block is kept and fit in ck_store. */
    std::vector<size_t> sel_ckpts;
    if (ck_store && ck_store->enabled() && meta.ckpt_bytes > 0) {
        const int64_t max_ckpts = ck_store->free_slots();
        sel_ckpts.reserve((size_t)std::min<int64_t>(max_ckpts, (int64_t)all_ckpts.size()));
        for (size_t i = 0; i < all_ckpts.size(); ++i) {
            const LoadCkpt& c = all_ckpts[i];
            if (ttl_ns > 0 && since_save + c.age_ns >= ttl_ns) {
                ++skipped_exp;
                continue;
            }
            if (!kept_keys.count(c.prefix)) continue;
            if ((int64_t)sel_ckpts.size() >= max_ckpts) {
                ++skipped_cap;
                continue;
            }
            sel_ckpts.push_back(i);
        }
    }

    /* Stream entry & checkpoint payloads directly into pinned HostArena slots via O_DIRECT /
     * FILE_FLAG_NO_BUFFERING, coalescing contiguous spans into 16 MiB chunks and reading across
     * multiple threads so NVMe queue depth stays saturated without double-buffering in RAM.
     * (local) Slots are allocated in file order, so file-contiguous records land slot-contiguous
     * and the span merge still joins them; the commit below keeps the selection order. */
    std::vector<int32_t> entry_slot(sel_entries.size(), -1);
    std::vector<int32_t> ckpt_slot(sel_ckpts.size(), -1);

    auto rollback_slots = [&] {
        for (int32_t s : entry_slot) if (s >= 0) arena.free(s);
        for (int32_t s : ckpt_slot) if (s >= 0 && ck_store) ck_store->free(s);
    };

    /* (local) A record to check after its read: one that lies in one span is checked by the
     * reader of that span; one split over spans (a checkpoint over 16 MiB) after all reads. */
    struct VerifyRec {
        const uint8_t* dst = nullptr;
        int64_t        len = 0;
        uint64_t       sum = 0;
        uint64_t       off = 0;
    };
    struct ReadSpan {
        uint8_t* dst = nullptr;
        int64_t  off = 0;
        int64_t  len = 0;
        size_t   v_begin = 0, v_end = 0;   /* (local) single-span records, in `vrecs` */
    };
    constexpr int64_t kReadChunk = 16ll << 20;
    std::vector<ReadSpan> spans;
    spans.reserve(sel_entries.size() / 16 + sel_ckpts.size() * 10 + 16);
    std::vector<VerifyRec> vrecs, post_vrecs;
    if (ps.has_sums) vrecs.reserve(sel_entries.size() + sel_ckpts.size());

    /* Returns the index of the first span the range landed in. */
    auto push_span = [&](uint8_t* dst, int64_t off, int64_t len) -> size_t {
        if (!spans.empty()) {
            ReadSpan& back = spans.back();
            if (back.off + back.len == off && back.dst + back.len == dst &&
                back.len + len <= kReadChunk) {
                back.len += len;
                return spans.size() - 1;
            }
        }
        const size_t first = spans.size();
        while (len > 0) {
            const int64_t step = std::min(len, kReadChunk);
            ReadSpan sp;
            sp.dst = dst;
            sp.off = off;
            sp.len = step;
            sp.v_begin = sp.v_end = vrecs.size();
            spans.push_back(sp);
            dst += step;
            off += step;
            len -= step;
        }
        return first;
    };
    auto push_record = [&](uint8_t* dst, uint64_t off, int64_t len, uint64_t sum) {
        if (len <= 0) return;
        const size_t first = push_span(dst, (int64_t)off, len);
        if (!ps.has_sums) return;
        const VerifyRec vr{ dst, len, sum, off };
        if (first == spans.size() - 1) {
            vrecs.push_back(vr);
            spans.back().v_end = vrecs.size();
        } else {
            post_vrecs.push_back(vr);
        }
    };

    std::vector<size_t> e_order(sel_entries.size());
    for (size_t k = 0; k < e_order.size(); ++k) e_order[k] = k;
    std::stable_sort(e_order.begin(), e_order.end(), [&](size_t a, size_t b) {
        return all_entries[sel_entries[a]].file_off < all_entries[sel_entries[b]].file_off;
    });
    std::vector<size_t> c_order(sel_ckpts.size());
    for (size_t k = 0; k < c_order.size(); ++k) c_order[k] = k;
    std::stable_sort(c_order.begin(), c_order.end(), [&](size_t a, size_t b) {
        return all_ckpts[sel_ckpts[a]].file_off < all_ckpts[sel_ckpts[b]].file_off;
    });

    int64_t payload_bytes = 0;
    for (size_t k : e_order) {
        const int32_t slot = arena.alloc();
        if (slot < 0) {
            /* A prefix of the records in file order would break prefix closure: start cold. */
            rollback_slots();
            RAD_WARN("kv snap: %s: host arena slot allocation failed during restore; starting "
                     "cold", path.c_str());
            return RAD_E_FULL;
        }
        entry_slot[k] = slot;
        auto* dst = static_cast<uint8_t*>(arena.at(slot));
        if (!dst) { rollback_slots(); return RAD_E_IO; }
        const LoadEntry& e = all_entries[sel_entries[k]];
        push_record(dst, e.file_off, entry_bytes, e.sum);
        payload_bytes += entry_bytes;
    }

    for (size_t k : c_order) {
        const int32_t slot = ck_store->alloc();
        if (slot < 0) {
            rollback_slots();
            RAD_WARN("kv snap: %s: checkpoint slot allocation failed during restore; starting "
                     "cold", path.c_str());
            return RAD_E_FULL;
        }
        ckpt_slot[k] = slot;
        auto* dst = static_cast<uint8_t*>(ck_store->at(slot));
        if (!dst) { rollback_slots(); return RAD_E_IO; }
        const LoadCkpt& c = all_ckpts[sel_ckpts[k]];
        push_record(dst, c.file_off, ckpt_bytes, c.sum);
        payload_bytes += ckpt_bytes;
    }

    /* (local) v2 reads more, smaller spans after many delta saves. */
    const size_t kMaxReaders = ps.version == (int)kVersion2 ? 8 : 4;
    const size_t n_workers = (payload_bytes >= (4ll << 20) && spans.size() > 1)
                                 ? std::min(kMaxReaders, spans.size())
                                 : 1;
    std::atomic<size_t>   next_span{0};
    std::atomic<size_t>   next_post{0};
    std::atomic<bool>     io_failed{false};
    std::atomic<bool>     sum_failed{false};
    std::atomic<uint64_t> bad_off{0};

    auto check = [&](const VerifyRec& vr) {
        if (kvsnap_payload_sum(vr.dst, (size_t)vr.len) == vr.sum) return true;
        bad_off.store(vr.off, std::memory_order_relaxed);
        sum_failed.store(true, std::memory_order_relaxed);
        return false;
    };
    auto run_worker = [&](DirectFile& reader) {
        for (;;) {
            if (io_failed.load(std::memory_order_relaxed) ||
                sum_failed.load(std::memory_order_relaxed)) return;
            const size_t i = next_span.fetch_add(1, std::memory_order_relaxed);
            if (i >= spans.size()) return;
            const ReadSpan& sp = spans[i];
            if (reader.read_at(sp.dst, sp.off, sp.len) != RAD_OK) {
                io_failed.store(true, std::memory_order_relaxed);
                return;
            }
            for (size_t v = sp.v_begin; v < sp.v_end; ++v)
                if (!check(vrecs[v])) return;
        }
    };
    auto run_post = [&] {
        for (;;) {
            if (sum_failed.load(std::memory_order_relaxed)) return;
            const size_t i = next_post.fetch_add(1, std::memory_order_relaxed);
            if (i >= post_vrecs.size()) return;
            if (!check(post_vrecs[i])) return;
        }
    };

    if (n_workers <= 1) {
        run_worker(df);
        if (!io_failed.load() && !sum_failed.load()) run_post();
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_workers - 1);
        for (size_t t = 1; t < n_workers; ++t) {
            workers.emplace_back([&] {
                DirectFile wdf;
                if (wdf.open(path.c_str(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED) != RAD_OK) {
                    io_failed.store(true, std::memory_order_relaxed);
                    return;
                }
                run_worker(wdf);
            });
        }
        run_worker(df);
        for (auto& th : workers) th.join();
        if (!io_failed.load() && !sum_failed.load() && !post_vrecs.empty()) {
            std::vector<std::thread> checkers;
            const size_t n_check = std::min(n_workers, post_vrecs.size());
            for (size_t t = 1; t < n_check; ++t) checkers.emplace_back(run_post);
            run_post();
            for (auto& th : checkers) th.join();
        }
    }

    if (io_failed.load(std::memory_order_relaxed)) {
        rollback_slots();
        RAD_WARN("kv snap: %s read error in payload; starting cold", path.c_str());
        return RAD_E_IO;
    }
    if (sum_failed.load(std::memory_order_relaxed)) {
        rollback_slots();
        RAD_WARN("kv snap: %s payload checksum mismatch at offset %llu (a bug or a media fault); "
                 "starting cold", path.c_str(), (unsigned long long)bad_off.load());
        return RAD_E_FORMAT;
    }
    const int64_t bytes_read = (int64_t)ps.meta_bytes + payload_bytes;

    /* All I/O succeeded — commit into IdleTiers and PrefixCache (no partial state on I/O error). */
    std::unordered_set<BlockHash, BlockHashHash> loaded_keys;
    loaded_keys.reserve(sel_entries.size());
    int64_t n_loaded_entries = 0;
    for (size_t k = 0; k < sel_entries.size(); ++k) {
        if (entry_slot[k] < 0) continue;
        LoadEntry& e = all_entries[sel_entries[k]];
        const uint64_t used_ns = mono_for_age(e.age_ns);
        if (tiers->import_host_rec(e.key, entry_slot[k], e.depth, used_ns) != RAD_OK) {
            arena.free(entry_slot[k]);
            continue;
        }
        if (prefix->import_host_entry(e.key, std::move(e.tokens), e.n_children, used_ns) != RAD_OK) {
            tiers->forget(e.key);
            continue;
        }
        loaded_keys.insert(e.key);
        ++n_loaded_entries;
    }

    int64_t n_loaded_ckpts = 0;
    for (size_t k = 0; k < sel_ckpts.size(); ++k) {
        if (ckpt_slot[k] < 0) continue;
        const LoadCkpt& c = all_ckpts[sel_ckpts[k]];
        const uint64_t sid = kRestoredSessionBase | c.session_idx;
        const uint64_t used_ns = mono_for_age(c.age_ns);
        if (!loaded_keys.count(c.prefix) ||
            prefix->import_checkpoint(sid, c.pos, c.prefix, ckpt_slot[k],
                                      c.used, c.made, c.resumed, used_ns) != RAD_OK) {
            ck_store->free(ckpt_slot[k]);
            continue;
        }
        ++n_loaded_ckpts;
    }

    int64_t n_loaded_sessions = 0;
    for (const auto& s : all_sessions) {
        size_t keep = 0;
        while (keep < s.chain.size() && loaded_keys.count(s.chain[keep])) ++keep;
        if (keep == 0) continue;
        std::vector<BlockHash> chain(s.chain.begin(), s.chain.begin() + (long)keep);
        const int64_t n_tok = std::min<int64_t>(s.n_tokens, (int64_t)keep * meta.block_size);
        const uint64_t sid = kRestoredSessionBase | s.session_idx;
        tiers->import_session(sid, chain, n_tok,
                              mono_for_age(s.first_age_ns),
                              mono_for_age(s.last_age_ns),
                              s.label);
        ++n_loaded_sessions;
    }

    /* (local) The generation on disk, ALL its records and extents, loaded or not: a delta save
     * reuses the loaded ones and never allocates over any of them. A v1 file leaves the state
     * invalid, so the next save is a full v2 save. */
    if (state) {
        state->source_version = ps.version;
        if (ps.version == (int)kVersion2) {
            const uint64_t es = ps.sb.entry_stride, cs = ps.sb.ckpt_stride;
            state->valid      = true;
            state->gen        = ps.sb.gen;
            state->file_bytes = ps.sb.file_bytes;
            state->entries.reserve(all_entries.size());
            state->live.reserve(all_entries.size() + all_ckpts.size() + 1);
            uint64_t live_bytes = 0;
            for (const LoadEntry& e : all_entries) {
                state->entries.emplace(e.key, Loc{ e.file_off, e.sum });
                state->live.emplace_back(e.file_off, es);
                live_bytes += es;
            }
            for (const LoadCkpt& c : all_ckpts) {
                state->ckpts.emplace(c.prefix, Loc{ c.file_off, c.sum });
                state->live.emplace_back(c.file_off, cs);
                live_bytes += cs;
            }
            const uint64_t ix = align_up_u64(ps.sb.index_bytes, kAlign);
            state->live.emplace_back(ps.sb.index_off, ix);
            live_bytes += ix;
            std::sort(state->live.begin(), state->live.end());
            state->live_bytes = live_bytes;
            state->written_total = ps.written_total;
        }
    }

    if (out) {
        out->entries          = n_loaded_entries;
        out->ckpts            = n_loaded_ckpts;
        out->sessions         = n_loaded_sessions;
        out->bytes            = bytes_read;
        out->skipped_expired  = skipped_exp;
        out->skipped_capacity = skipped_cap;
        out->spans            = (int64_t)spans.size();
        out->version          = ps.version;
        out->gen              = ps.version == (int)kVersion2 ? ps.sb.gen : 0;
        out->written_total    = ps.version == (int)kVersion2 ? (int64_t)ps.written_total : 0;
        out->file_bytes       = ps.version == (int)kVersion2 ? (int64_t)ps.sb.file_bytes : file_size;
        out->seconds          = (double)(rad_mono_ns() - t0) * 1e-9;
    }
    return RAD_OK;
}

}  /* namespace rad */
