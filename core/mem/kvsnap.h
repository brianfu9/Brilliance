/* kvsnap.h -- save-on-unload / load-on-bringup persistence for the KV prefix cache (local).
 *
 * Writes ONLY live host-resident attention KV entries, valid committed linear-state checkpoints,
 * and IdleTiers session chains atomically to one sequential file when an engine unloads cleanly,
 * and restores them straight into pinned host memory on the next load (zero VRAM touched until a
 * returning conversation hits and promotes its chain).
 *
 * Zero SSD writes happen during normal inference.
 *
 * Privacy: cached KV blocks and token ids are a lossless function of prompt text and are stored
 * unencrypted on local disk. Callers log this clearly when --prefix-cache-file is set.
 */
#pragma once

#include "mem/hostarena.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/prefix.h"
#include "rad_core.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad {

struct KvSnapMeta {
    uint64_t fingerprint = 0;
    int64_t  block_size = 0;
    int64_t  entry_bytes = 0;
    int64_t  ckpt_bytes = 0;
    int64_t  checkpoint_interval = 0;
    int64_t  ttl_s = 0;            /* > 0: expire items older than ttl_s on load */
    bool     ckpt_tips = false;    /* (local) save only the deepest checkpoint on each session chain */
    int64_t  compact_pct = 150;    /* (local) full rewrite when file > compact_pct % of live bytes */
};

struct KvSnapResult {
    int64_t entries = 0;
    int64_t ckpts = 0;
    int64_t sessions = 0;
    int64_t bytes = 0;             /* save: the file's size; load: metadata + payload bytes read */
    int64_t skipped_expired = 0;
    int64_t skipped_capacity = 0;
    double  seconds = 0.0;
    /* (local) delta snapshot (format v2). Save: bytes this save wrote (payload + index +
     * superblocks), records carried over from the previous generation without a write, the new
     * generation, and why it was a full save ("" for a delta). Load: the format and generation. */
    int64_t     bytes_written = 0;
    int64_t     payload_bytes = 0;     /* save: new entry + checkpoint extents written */
    int64_t     index_bytes = 0;       /* the index blob, before its 4 KiB padding */
    int64_t     entries_reused = 0;
    int64_t     ckpts_reused = 0;
    int64_t     entries_new = 0;
    int64_t     ckpts_new = 0;
    int64_t     bytes_in_gaps = 0;     /* save: new extents placed below the old file_bytes */
    int64_t     file_bytes = 0;        /* v2: end of the highest extent of the generation */
    int64_t     live_bytes = 0;        /* v2: sum of the generation's extents */
    int64_t     spans = 0;             /* load: payload reads after merging */
    int64_t     disk_bytes = 0;        /* load: payload bytes read, the padding between records included */
    double      parse_s = 0.0;         /* load: the index, and choosing what to restore */
    double      read_s = 0.0;          /* load: the payload reads, with their copies and checksums */
    uint64_t    gen = 0;
    int         version = 0;
    std::string full_reason;           /* save: "v1", "no-state", "gen-mismatch", "compaction", ... */
    /* (local) The write tally (KvSnapState::written_total): save, after this save; load, what the
     * v2 file carried (0 for v1, or a v2 file written before the tally). */
    int64_t     written_total = 0;
    /* (local) Save: checkpoints left out by KvSnapMeta::ckpt_tips (below a deeper one on every
     * session chain that holds them), and checkpoints on no saved chain (kept). */
    int64_t     ckpts_dropped = 0;
    int64_t     ckpts_orphan = 0;
};

/* (local) What the engine knows about the v2 generation on disk, from the last load or save. One
 * per engine. A record is reused by a delta save only when its slot carries the `snap_synced` bit
 * (IdleTiers::Rec, PrefixCache::Ckpt) AND its key is in `entries` / `ckpts` here: the bit means
 * "this slot holds exactly the bytes at entries[key].off in generation `gen`". */
struct KvSnapState {
    bool     valid = false;            /* describes a committed v2 generation on disk */
    uint64_t gen = 0, file_bytes = 0, live_bytes = 0;
    struct Loc { uint64_t off = 0, sum = 0; };
    std::unordered_map<BlockHash, Loc, BlockHashHash> entries, ckpts;  /* ALL records of gen, loaded or not */
    std::vector<std::pair<uint64_t, uint64_t>> live;                   /* (off, len) of every extent of gen, incl. index */
    /* Output: the records this save wrote, each with the host / checkpoint slot it read. The
     * caller sets the bit only while the key still holds that slot. */
    std::vector<std::pair<BlockHash, int32_t>> synced_entries, synced_ckpts;
    int      source_version = 0;       /* format of the file last loaded or saved (1 or 2), 0 if none */
    /* (local) Write tally: bytes every successful save to this file has written (payload, index,
     * superblock slot), this process's and, via IdxHead::reserved, earlier runs'. A load sets it
     * from the file (0 when the file has none or does not load); a save adds what it wrote and
     * stores the sum in the index; reset_state keeps it, so a failed or full save does not lose
     * it. A save that fails after writing does not count its bytes. */
    uint64_t written_total = 0;

    /* A delta save hashes up to this many reused slots and compares them with the index: a
     * mismatch means a missed clear of the bit, and the save becomes a full save. 0 disables. */
    int64_t sample_reused = 16;
    /* Tests only: a delta save stops after this step (7..12 of the plan) as a crash would, with
     * no cleanup and `state` unchanged. `tear_super` makes step 10 write only the first half of
     * the new superblock over the old slot, then stop. */
    int  fail_after_step = 0;
    bool tear_super = false;
    /* Tests only: >= 0 replaces the volume's free bytes in the free-space checks. */
    int64_t free_bytes_override = -1;
};

/* Hash a model path's identity: for a regular file, size + first 64 KiB (container header); for a
 * directory (HF checkpoint), config.json + first safetensors file's size & 64 KiB header. Returns 0
 * if unreadable. */
uint64_t kvsnap_hash_model(const std::string& path);

/* FNV-1a 64-bit incremental helper for building fingerprints. */
void kvsnap_hash_bytes(uint64_t* h, const void* data, size_t len);
void kvsnap_hash_str(uint64_t* h, const std::string& s);
void kvsnap_hash_i64(uint64_t* h, int64_t v);

/* Hand-bumped epoch for KV/state numerical compatibility; bump when a kernel change alters
 * rounding without changing tensor geometry. Do NOT hash RAD_VERSION. */
inline constexpr int64_t kKvSnapCompatEpoch = 1;

/* Hash v0.4.0 KV/checkpoint layout fields into `fp`: compat epoch, checkpoint_dtype,
 * state_cache_dtype, and per-plan kind / bytes_per_state / drafter-window layout. */
void kvsnap_hash_v040_layout(uint64_t* fp,
                             uint32_t checkpoint_dtype,
                             const std::string& state_cache_dtype,
                             const std::vector<KVGroupPlan>& plans);

/* (local) The write bound for --prefix-cache-file. A save is skipped when the model's saves wrote
 * `budget_bytes` or more in the last 24 hours (any stop), or, with an interval set, when a stop
 * that is not final (a fleet unload or swap) comes less than `min_interval_s` after the model's
 * last save. A skipped save leaves the file at its older generation, which the next load
 * restores. Any 24 hours write at most the budget plus one save. */
struct KvSnapGate {
    bool    final_stop = true;      /* a shutdown, not an unload */
    int64_t since_last_s = -1;      /* seconds since the model's last save; -1 none known */
    int64_t min_interval_s = 0;     /* 0: no interval */
    int64_t written_24h = 0;        /* bytes the model's saves wrote in the last 24 h */
    int64_t budget_bytes = 0;       /* 0: no budget */
};
/* "" to save; otherwise "budget" or "interval". */
std::string kvsnap_save_gate(const KvSnapGate& g);

/* Atomically save live host entries, valid checkpoints, and sessions to `path`.
 * If 0 entries and 0 checkpoints remain, removes any stale `path` and returns RAD_OK.
 * (local) Writes format v2. With a valid `state` that matches the file, a delta save writes only
 * the payloads the file lacks, the index and one superblock; otherwise (or with a null state) a
 * full save writes `<path>.tmp` and renames it. On RAD_OK `state` describes the new generation
 * and `state->synced_*` name the records this save wrote; the caller marks them synced. */
/* (local) Low disk space: a full save that lacks its live bytes + 2 GiB free, or a delta that lacks
 * its growth + 2 GiB, writes nothing and returns RAD_E_FULL; after a delta the previous generation
 * stays on disk and `state` still describes it. */
int kvsnap_save(const std::string& path,
                const KvSnapMeta& meta,
                const PrefixCache& prefix,
                const IdleTiers& tiers,
                const HostArena* ck_store,
                KvSnapResult* out = nullptr,
                KvSnapState* state = nullptr);

/* Load a snapshot from `path` into a freshly configured `prefix`, `tiers`, and `ck_store`.
 * Returns RAD_E_NOTFOUND silently when `path` does not exist.
 * (local) Reads v1 and v2. A v1 file restores and leaves `state` invalid (the next save is a full
 * v2 save); a v2 file fills `state` with every record and extent of its generation. Every v2
 * payload's checksum is verified; a mismatch rolls back and returns RAD_E_FORMAT.
 * On fingerprint mismatch, truncation, or checksum error, logs RAD_WARN and returns RAD_E_FORMAT
 * leaving `prefix`, `tiers`, and `ck_store` untouched. */
int kvsnap_load(const std::string& path,
                const KvSnapMeta& meta,
                PrefixCache* prefix,
                IdleTiers* tiers,
                HostArena* ck_store,
                KvSnapResult* out = nullptr,
                KvSnapState* state = nullptr);

/* (local) The payload checksum of the v2 format: XXH3-style lanes (util/simd.h) over the whole
 * 64-byte stripes, the tail zero-padded into one more stripe, folded with the length. */
uint64_t kvsnap_payload_sum(const void* data, size_t len);

}  /* namespace rad */
