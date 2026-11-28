/* directio.h -- the file tier's reader (spec §5.4): O_DIRECT reads into pinned buffers, used by
 * the weight tier and the KV tier.
 *
 * The page cache is avoided for two reasons:
 *   - it is a second copy of every byte already headed for a pinned buffer;
 *   - it evicts. A large tier read through the page cache throws out the mapped `.rad` pool's
 *     pages, which shows up later as an untraceable decode stall.
 *
 * O_DIRECT requires the file offset, transfer length and buffer address to be block-aligned.
 * rad_dev_alloc memory is (host.cpp) and .rad pads movement units to RAD_ALIGN_UNIT
 * (rad_format.h), so every mover read takes the unbounced path. The bounce is for other callers.
 */
#pragma once
#include <atomic>
#include <cstdint>
#if defined(_WIN32)
#include "os/os.h"   /* Brilliance: os::File, FILE_FLAG_NO_BUFFERING (win/os) */
#endif

namespace rad {

/* Bytes the drive has returned through this reader, monotonically. The stall
 * watchdog (aql.cpp) counts this alongside the queues' read indices: a host wait
 * that moves nothing anywhere -- no queue advanced, no read came back -- is the
 * only one that reports a stall. */
inline std::atomic<uint64_t> dio_progress{0};

enum {
    RAD_DIO_READ   = 1,
    RAD_DIO_WRITE  = 2,      /* implies read: a partial block is a read-modify-write */
    RAD_DIO_CREATE = 4,
    RAD_DIO_TRUNC  = 8,

    /* Open buffered when the filesystem refuses O_DIRECT, instead of failing. Off by default: a
     * silent buffered fallback makes the weight tier ~3x slower and is invisible in a profile.
     * For tests, which run on whatever /tmp is. */
    RAD_DIO_ALLOW_BUFFERED = 16,

    /* Open directly without O_DIRECT (intentionally using the Linux page cache, no warning). */
    RAD_DIO_BUFFERED = 32,

    /* (local) Refuse other writers while this handle is open (Windows: no FILE_SHARE_WRITE, so a
     * second engine cannot open the KV snapshot for writing at the same time). No effect on
     * POSIX, which has no share modes. v0.4.0: 64, because upstream took 32 for RAD_DIO_BUFFERED
     * (design adaptation a). */
    RAD_DIO_NOSHARE_WRITE = 64,
};

class DirectFile {
public:
    DirectFile() = default;
    ~DirectFile();
    DirectFile(const DirectFile&)            = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /* RAD_OK, or a negative RAD_E_*. `flags` is the RAD_DIO_* set above. */
    int  open(const char* path, int flags);
    /* Create a new visible named file at `path` (O_CREAT | O_EXCL | O_RDWR, plus O_DIRECT unless
     * RAD_DIO_BUFFERED is set; falls back to buffered I/O when RAD_DIO_ALLOW_BUFFERED is set and
     * the filesystem refuses O_DIRECT). On EEXIST, preserves errno == EEXIST and returns RAD_E_IO
     * without logging an error so callers can retry with a new filename. */
    int  open_named(const char* path, int flags);
    void close();

    bool    is_open() const { return fd_ >= 0; }
    /* Whether the open actually got O_DIRECT. False only under RAD_DIO_ALLOW_BUFFERED. */
    bool    direct() const  { return direct_; }
    int     fd() const      { return fd_; }
#if defined(_WIN32)
    /* Brilliance: the handle positional reads go through, where fd() names no CRT descriptor. */
    const rad::os::File& file() const { return f_; }
#endif
    int64_t size() const;

    /* Exact reads and writes: a short transfer is RAD_E_IO, never a partial success, so callers
     * need no byte-count check.
     *
     * Thread safety: concurrent read_at()/write_at() calls on the same DirectFile are safe ONLY
     * when every call takes the aligned fast path (off, bytes, and dst/src address are all
     * multiples of alignment()), where each call issues a stateless pread/pwrite. Misaligned calls
     * share the unsynchronized internal bounce buffer and are NOT thread-safe. */
    int  read_at(void* dst, int64_t off, int64_t bytes);
    /* An extent rounded out to the alignment, which may end past end of file: the rounding of a
     * range in the file's last, partial block. Reads `bytes` (or to end of file) and succeeds when
     * at least the first `need` bytes arrived, so the rounding never needs the file to be padded. */
    int  read_covering(void* dst, int64_t off, int64_t bytes, int64_t need);
    int  write_at(const void* src, int64_t off, int64_t bytes);

    /* The alignment every fast-path extent must satisfy. A fixed 4096 rather than the device's
     * logical block size (often 512, see STATX_DIOALIGN): it covers every real requirement, equals
     * RAD_ALIGN_UNIT, and keeps behaviour independent of the filesystem. */
    static constexpr int64_t alignment() { return 4096; }

private:
    int  bounce_ready();

#if defined(_WIN32)
    /* Brilliance: the handle, opened with FILE_FLAG_NO_BUFFERING where direct_. fd_ is 0 while it
     * is open, so is_open() reads the same on both platforms; fd() is not a CRT descriptor here. */
    rad::os::File f_;
    const rad::os::File& io() const { return f_; }
#else
    int io() const { return fd_; }
#endif
    int      fd_      = -1;
    bool     direct_  = false;
    uint8_t* bounce_  = nullptr;
    int64_t  bounce_bytes_ = 0;
};

}  /* namespace rad */
