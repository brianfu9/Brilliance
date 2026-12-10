/* container_keep.h -- (local) a second view of a model's container, held while the model is cold.
 *
 * On Windows the first mapping of a file that no other view maps drops every page the file cache
 * holds of it. An unloaded model has no view, so the RadFile::open of its next load threw away the
 * n-gram table --ngram-warm had cached (19 GiB, about 10 s to read back), though the pages had
 * outlived the unload. With another view alive when the engine maps the container they stay. An
 * open handle without a view does not help.
 *
 * Made while the engine's own view is alive (after the load), so making it drops nothing. It is
 * never read through: address space, no commit, no lock, no pin. The cached pages stay reclaimable.
 *
 * While it is held Windows refuses to truncate the file. A rename or a delete works, but the file
 * keeps its disk space until release(). A write in place is not refused, hence the stamp.
 *
 * Not thread-safe: the fleet's worker of the model, or the fleet thread once that worker is joined.
 * A no-op off Windows, where a mapping drops nothing. */
#pragma once

#include <string>
#if defined(_WIN32)
#include "os/os.h"
#endif

namespace rad {

class ContainerKeep {
public:
    const std::string& path() const { return path_; }
#if defined(_WIN32)
    bool held() const { return view_.valid(); }

    /* Hold `path`. True when it is held on return; a file held already is left as it is. */
    bool hold(const std::string& path) {
        if (held()) return true;
        os::FileStamp st;
        if (!os::file_stamp(path, &st)) return false;
        file_ = os::File::open(path, os::File::Read);
        if (!file_.valid() || !view_.map_readonly(path)) { release(); return false; }
        stamp_ = st;
        path_  = path;
        return true;
    }

    /* Held, and `path` no longer names the file as it was: another file, a change in place, or no
     * file. The change time is left out: a rename or a new attribute moves it. */
    bool stale(const std::string& path) const {
        if (!held()) return false;
        os::FileStamp st;
        return path != path_ || !os::file_stamp(path, &st) || st.device != stamp_.device ||
               st.inode != stamp_.inode || st.bytes != stamp_.bytes ||
               st.mtime_s != stamp_.mtime_s || st.mtime_ns != stamp_.mtime_ns;
    }

    void release() {
        view_.unmap();
        file_.close();
        path_.clear();
    }

private:
    os::MappedFile view_;
    os::File       file_;
    os::FileStamp  stamp_;
#else
    bool held() const { return false; }
    bool hold(const std::string&) { return false; }
    bool stale(const std::string&) const { return false; }
    void release() {}

private:
#endif
    std::string path_;
};

}  /* namespace rad */
