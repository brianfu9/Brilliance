/* disk_writes.h -- (local) the write ledger: the bytes this server's own files write to the drive,
 * by source and by day, so the dashboard can show the drive wear the models cause.
 *
 * Sources: "kvsnap:<model>" (a model's prefix-cache file, counted per save), "history" (the request
 * rows, appends and trims), "bodies" (the request/reply bodies). Each write site adds the bytes it
 * handed to the operating system; what the drive itself writes for them (its page and block
 * rounding, the file system's metadata) is more, by an amount the server cannot see.
 *
 * Days are local dates. With a file (init), the per-day totals survive restarts and prefix-cache
 * file rewrites: flush() rewrites it when something changed, at most as often as it is called (the
 * fleet's status calls it at most once a minute). Without one the ledger counts in memory only.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "util/json.h"

namespace rad::disk_writes {

/* Count `bytes` written by `source` today. Thread-safe; cheap (a mutex and a map update). */
void add(const std::string& source, int64_t bytes);

/* Load the ledger kept at `path` (a missing or unreadable file starts it empty) and keep it there. */
void init(const std::string& path);

/* Write the ledger to its file if it changed since the last flush. False when the write failed. */
bool flush();

/* (local) Prefill the prefix-cache file saved: `tokens` of `model` that a request took from
 * entries the file restored, each entry counted once per load (TierJob::from_file). `pos2` is the
 * sum of (2p + 1) over those tokens' positions p, so a prefill cost T(n) = a*n + b*n^2 gives the
 * time they would have taken as a*tokens + b*pos2. Kept by day in the same file. */
void add_reuse(const std::string& model, int64_t tokens, int64_t pos2);

/* (local) One finished request's prefill, for the cost curve of `model`: `computed` tokens after
 * `cached` reused ones took `ms`. */
struct PrefillSample { double computed = 0, cached = 0, ms = 0; };

/* (local) Fit T(n) = a*n + b*n^2 (ms) to `samples` (each costs T(cached + computed) - T(cached))
 * and keep it for `model` when at least 30 samples of 512 or more computed tokens fit. A model with
 * no good fit keeps its last one, which the file keeps across restarts. */
void fit_prefill_cost(const std::string& model, const std::vector<PrefillSample>& samples);

/* {"since": first day, "days": {"YYYY-MM-DD": {source: bytes}}, "total": {source: bytes},
 *  "reuse": {"days": {day: {model: {"tokens", "saved_s"}}}, "total": {model: {...}}},
 *  "cost": {model: {"a_ms", "b_ms", "samples", "fitted"}}},
 * the days newest last, at most `max_days` of them (the totals cover every day kept). "saved_s" is
 * absent for a model with no cost curve yet. */
Json report(int max_days = 90);

/* (local) The prefix-cache file of `model` saved now and wrote `bytes`. The ledger keeps the saves
 * of the last 24 hours (and always the newest), in its file, so the write bound survives an unload
 * and a restart. */
void note_save(const std::string& model, int64_t bytes);

/* (local) Bytes the saves of `model` wrote in the last 24 hours (the rolling window of the
 * --prefix-cache-file-budget). */
int64_t save_bytes_24h(const std::string& model);

/* (local) Seconds since the newest note_save(model), or -1 when none is known. */
int64_t seconds_since_save(const std::string& model);

/* Tests: forget everything, and stop keeping a file. */
void reset_for_test();

}  // namespace rad::disk_writes
