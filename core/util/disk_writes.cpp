/* disk_writes.cpp -- (local) the write ledger. See disk_writes.h. */
#include "util/disk_writes.h"

#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <sstream>

namespace rad::disk_writes {
namespace {

constexpr size_t kKeepDays = 400;   /* the file keeps a little over a year of days */

struct Ledger {
    std::mutex mu;
    std::map<std::string, std::map<std::string, int64_t>> days;   /* local date -> source -> bytes */
    std::string path;
    bool dirty = false;
};

Ledger& ledger() {
    static Ledger l;
    return l;
}

std::string today() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char d[16];
    std::snprintf(d, sizeof d, "%04d-%02d-%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
    return d;
}

void trim_locked(Ledger& l) {
    while (l.days.size() > kKeepDays) l.days.erase(l.days.begin());
}

}  // namespace

void add(const std::string& source, int64_t bytes) {
    if (bytes <= 0 || source.empty()) return;
    Ledger& l = ledger();
    const std::string d = today();
    std::lock_guard<std::mutex> lk(l.mu);
    l.days[d][source] += bytes;
    l.dirty = true;
    trim_locked(l);
}

void init(const std::string& path) {
    Ledger& l = ledger();
    std::map<std::string, std::map<std::string, int64_t>> read;
    {
        std::ifstream in(path, std::ios::binary);
        if (in) {
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const Json j = Json::parse(text, nullptr, false);
            if (j.is_object() && j.contains("days") && j["days"].is_object())
                for (const auto& [day, srcs] : j["days"].items()) {
                    if (!srcs.is_object()) continue;
                    for (const auto& [src, n] : srcs.items())
                        if (n.is_number()) read[day][src] = n.get<int64_t>();
                }
        }
    }
    std::lock_guard<std::mutex> lk(l.mu);
    /* What was counted before init (a write during start-up) adds to what the file holds. */
    for (const auto& [day, srcs] : l.days)
        for (const auto& [src, n] : srcs) read[day][src] += n;
    l.days = std::move(read);
    l.path = path;
    trim_locked(l);
}

bool flush() {
    Ledger& l = ledger();
    std::string path, text;
    {
        std::lock_guard<std::mutex> lk(l.mu);
        if (l.path.empty() || !l.dirty) return true;
        Json days = Json::object();
        for (const auto& [day, srcs] : l.days) {
            Json s = Json::object();
            for (const auto& [src, n] : srcs) s[src] = n;
            days[day] = std::move(s);
        }
        text = Json{ { "version", 1 }, { "days", std::move(days) } }.dump(1);
        path = l.path;
        l.dirty = false;
    }
    const std::string tmp = path + ".tmp";
    bool ok = false;
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out << text << '\n';
        out.close();
        ok = (bool)out;
    }
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   /* replaces `path` (MoveFileEx on Windows) */
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        std::lock_guard<std::mutex> lk(l.mu);
        l.dirty = true;   /* try again at the next flush */
        return false;
    }
    return true;
}

Json report(int max_days) {
    Ledger& l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    Json days = Json::object(), total = Json::object();
    std::map<std::string, int64_t> sum;
    const size_t skip = max_days > 0 && l.days.size() > (size_t)max_days ? l.days.size() - (size_t)max_days : 0;
    size_t i = 0;
    for (const auto& [day, srcs] : l.days) {
        for (const auto& [src, n] : srcs) sum[src] += n;
        if (i++ < skip) continue;
        Json s = Json::object();
        for (const auto& [src, n] : srcs) s[src] = n;
        days[day] = std::move(s);
    }
    for (const auto& [src, n] : sum) total[src] = n;
    return Json{ { "since", l.days.empty() ? Json() : Json(l.days.begin()->first) },
                 { "days", std::move(days) }, { "total", std::move(total) } };
}

void reset_for_test() {
    Ledger& l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    l.days.clear();
    l.path.clear();
    l.dirty = false;
}

}  // namespace rad::disk_writes
