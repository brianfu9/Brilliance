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

#include "util/json.h"

namespace rad::disk_writes {

/* Count `bytes` written by `source` today. Thread-safe; cheap (a mutex and a map update). */
void add(const std::string& source, int64_t bytes);

/* Load the ledger kept at `path` (a missing or unreadable file starts it empty) and keep it there. */
void init(const std::string& path);

/* Write the ledger to its file if it changed since the last flush. False when the write failed. */
bool flush();

/* {"since": first day, "days": {"YYYY-MM-DD": {source: bytes}}, "total": {source: bytes}},
 * the days newest last, at most `max_days` of them (the totals cover every day kept). */
Json report(int max_days = 90);

/* Tests: forget everything, and stop keeping a file. */
void reset_for_test();

}  // namespace rad::disk_writes
