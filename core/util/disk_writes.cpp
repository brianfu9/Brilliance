/* disk_writes.cpp -- (local) the write ledger. See disk_writes.h. */
#include "util/disk_writes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <sstream>
#include <vector>

namespace rad::disk_writes {
namespace {

constexpr size_t kKeepDays = 400;   /* the file keeps a little over a year of days */

struct Reuse { int64_t tokens = 0, pos2 = 0; };
struct Cost  { double a = 0, b = 0; int64_t samples = 0; std::string fitted; };

struct Ledger {
    std::mutex mu;
    std::map<std::string, std::map<std::string, int64_t>> days;   /* local date -> source -> bytes */
    std::map<std::string, std::map<std::string, Reuse>> reuse;    /* local date -> model -> reuse */
    std::map<std::string, Cost> cost;                             /* model -> prefill cost curve */
    /* model -> its saves of the last 24 h, oldest first: (unix time, bytes); the newest always */
    std::map<std::string, std::vector<std::pair<int64_t, int64_t>>> saves;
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

constexpr int64_t kWindowS = 86400;   /* the budget's rolling window */

/* Drops saves older than the window, keeping the newest (the interval reads its time). */
void trim_saves(std::vector<std::pair<int64_t, int64_t>>& v, int64_t now) {
    size_t drop = 0;
    while (drop + 1 < v.size() && now - v[drop].first >= kWindowS) ++drop;
    v.erase(v.begin(), v.begin() + (long)drop);
}

void trim_locked(Ledger& l) {
    while (l.days.size() > kKeepDays) l.days.erase(l.days.begin());
    while (l.reuse.size() > kKeepDays) l.reuse.erase(l.reuse.begin());
}

int64_t num(const Json& j, const char* k) {
    return j.is_object() && j.contains(k) && j[k].is_number() ? j[k].get<int64_t>() : 0;
}

/* Seconds the reused tokens would have taken to prefill, or a negative number with no curve. */
double saved_s(const Ledger& l, const std::string& model, const Reuse& r) {
    auto it = l.cost.find(model);
    if (it == l.cost.end() || it->second.samples <= 0) return -1.0;
    return (it->second.a * (double)r.tokens + it->second.b * (double)r.pos2) / 1000.0;
}

Json reuse_json(const Ledger& l, const std::string& model, const Reuse& r) {
    Json o = { { "tokens", r.tokens } };
    const double s = saved_s(l, model, r);
    if (s >= 0) o["saved_s"] = std::round(s * 10.0) / 10.0;
    return o;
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

void add_reuse(const std::string& model, int64_t tokens, int64_t pos2) {
    if (tokens <= 0 || model.empty()) return;
    Ledger& l = ledger();
    const std::string d = today();
    std::lock_guard<std::mutex> lk(l.mu);
    Reuse& r = l.reuse[d][model];
    r.tokens += tokens;
    r.pos2 += std::max<int64_t>(pos2, 0);
    l.dirty = true;
    trim_locked(l);
}

void fit_prefill_cost(const std::string& model, const std::vector<PrefillSample>& samples) {
    if (model.empty()) return;
    /* Least squares on ms = a*n + b*((c+n)^2 - c^2), trimmed: requests that waited behind other
     * work or ran with a cold card are slow for reasons the curve does not model. Three rounds,
     * each dropping what lies beyond 4 times the median absolute residual. */
    std::vector<std::array<double, 3>> rows;   /* x1, x2, y */
    for (const PrefillSample& s : samples) {
        if (!(s.computed >= 512) || !(s.ms > 0) || !(s.cached >= 0)) continue;
        const double t = s.cached + s.computed;
        rows.push_back({ s.computed, t * t - s.cached * s.cached, s.ms });
    }
    if (rows.size() < 30) return;
    std::vector<char> keep(rows.size(), 1);
    double a = 0, b = 0;
    size_t used = 0;
    for (int round = 0; round < 3; ++round) {
        double s11 = 0, s12 = 0, s22 = 0, s1y = 0, s2y = 0;
        used = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (!keep[i]) continue;
            const auto& r = rows[i];
            s11 += r[0] * r[0]; s12 += r[0] * r[1]; s22 += r[1] * r[1];
            s1y += r[0] * r[2]; s2y += r[1] * r[2];
            ++used;
        }
        const double det = s11 * s22 - s12 * s12;
        if (used < 30 || !(std::fabs(det) > 0)) return;
        a = (s1y * s22 - s2y * s12) / det;
        b = (s11 * s2y - s12 * s1y) / det;
        std::vector<double> res;
        for (size_t i = 0; i < rows.size(); ++i)
            if (keep[i]) res.push_back(std::fabs(rows[i][2] - a * rows[i][0] - b * rows[i][1]));
        std::nth_element(res.begin(), res.begin() + (long)(res.size() / 2), res.end());
        const double cut = std::max(4.0 * res[res.size() / 2], 1.0);
        for (size_t i = 0; i < rows.size(); ++i)
            keep[i] = std::fabs(rows[i][2] - a * rows[i][0] - b * rows[i][1]) < cut;
    }
    /* A negative slope means the samples cannot separate the terms (all prompts one length). */
    if (!(a > 0) || b < 0 || used < 30) return;
    Ledger& l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    Cost& c = l.cost[model];
    c.a = a;
    c.b = b;
    c.samples = (int64_t)used;
    c.fitted = today();
    l.dirty = true;
}

void note_save(const std::string& model, int64_t bytes) {
    if (model.empty()) return;
    Ledger& l = ledger();
    const int64_t now = (int64_t)std::time(nullptr);
    std::lock_guard<std::mutex> lk(l.mu);
    auto& v = l.saves[model];
    v.emplace_back(now, std::max<int64_t>(bytes, 0));
    trim_saves(v, now);
    l.dirty = true;
}

int64_t save_bytes_24h(const std::string& model) {
    Ledger& l = ledger();
    const int64_t now = (int64_t)std::time(nullptr);
    std::lock_guard<std::mutex> lk(l.mu);
    auto it = l.saves.find(model);
    if (it == l.saves.end()) return 0;
    int64_t sum = 0;
    for (const auto& [t, b] : it->second)
        if (now - t < kWindowS) sum += b;
    return sum;
}

int64_t seconds_since_save(const std::string& model) {
    Ledger& l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    auto it = l.saves.find(model);
    if (it == l.saves.end() || it->second.empty()) return -1;
    return std::max<int64_t>((int64_t)std::time(nullptr) - it->second.back().first, 0);
}

void init(const std::string& path) {
    Ledger& l = ledger();
    std::map<std::string, std::map<std::string, int64_t>> read;
    std::map<std::string, std::map<std::string, Reuse>> read_reuse;
    std::map<std::string, Cost> read_cost;
    std::map<std::string, std::vector<std::pair<int64_t, int64_t>>> read_saves;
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
            if (j.is_object() && j.contains("reuse") && j["reuse"].is_object())
                for (const auto& [day, models] : j["reuse"].items()) {
                    if (!models.is_object()) continue;
                    for (const auto& [m, r] : models.items())
                        read_reuse[day][m] = Reuse{ num(r, "tokens"), num(r, "pos2") };
                }
            if (j.is_object() && j.contains("cost") && j["cost"].is_object())
                for (const auto& [m, c] : j["cost"].items()) {
                    if (!c.is_object() || !c.contains("a_ms") || !c["a_ms"].is_number()) continue;
                    Cost k;
                    k.a = c["a_ms"].get<double>();
                    k.b = c.contains("b_ms") && c["b_ms"].is_number() ? c["b_ms"].get<double>() : 0.0;
                    k.samples = num(c, "samples");
                    k.fitted = c.contains("fitted") && c["fitted"].is_string() ? c["fitted"].get<std::string>() : "";
                    read_cost[m] = k;
                }
            if (j.is_object() && j.contains("saves") && j["saves"].is_object())
                for (const auto& [m, list] : j["saves"].items()) {
                    if (!list.is_array()) continue;
                    for (const auto& e : list)
                        if (e.is_array() && e.size() == 2 && e[0].is_number() && e[1].is_number())
                            read_saves[m].emplace_back(e[0].get<int64_t>(), e[1].get<int64_t>());
                }
        }
    }
    std::lock_guard<std::mutex> lk(l.mu);
    /* What was counted before init (a write during start-up) adds to what the file holds. */
    for (const auto& [day, srcs] : l.days)
        for (const auto& [src, n] : srcs) read[day][src] += n;
    for (const auto& [day, models] : l.reuse)
        for (const auto& [m, r] : models) {
            read_reuse[day][m].tokens += r.tokens;
            read_reuse[day][m].pos2 += r.pos2;
        }
    for (const auto& [m, c] : l.cost) read_cost[m] = c;   /* a fit made before init is newer */
    {
        /* Saves counted before init are newer than the file's. */
        const int64_t now = (int64_t)std::time(nullptr);
        for (const auto& [m, v] : l.saves)
            read_saves[m].insert(read_saves[m].end(), v.begin(), v.end());
        for (auto& [m, v] : read_saves) {
            std::sort(v.begin(), v.end());
            trim_saves(v, now);
        }
    }
    l.days = std::move(read);
    l.reuse = std::move(read_reuse);
    l.cost = std::move(read_cost);
    l.saves = std::move(read_saves);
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
        Json reuse = Json::object();
        for (const auto& [day, models] : l.reuse) {
            Json m = Json::object();
            for (const auto& [model, r] : models) m[model] = { { "tokens", r.tokens }, { "pos2", r.pos2 } };
            reuse[day] = std::move(m);
        }
        Json cost = Json::object();
        for (const auto& [model, c] : l.cost)
            cost[model] = { { "a_ms", c.a }, { "b_ms", c.b }, { "samples", c.samples }, { "fitted", c.fitted } };
        Json saves = Json::object();
        for (const auto& [model, v] : l.saves) {
            Json a = Json::array();
            for (const auto& [t, b] : v) a.push_back(Json::array({ t, b }));
            saves[model] = std::move(a);
        }
        text = Json{ { "version", 1 }, { "days", std::move(days) }, { "reuse", std::move(reuse) },
                     { "cost", std::move(cost) }, { "saves", std::move(saves) } }.dump(1);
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

    Json rdays = Json::object(), rtotal = Json::object();
    std::map<std::string, Reuse> rsum;
    const size_t rskip = max_days > 0 && l.reuse.size() > (size_t)max_days ? l.reuse.size() - (size_t)max_days : 0;
    i = 0;
    for (const auto& [day, models] : l.reuse) {
        for (const auto& [m, r] : models) { rsum[m].tokens += r.tokens; rsum[m].pos2 += r.pos2; }
        if (i++ < rskip) continue;
        Json o = Json::object();
        for (const auto& [m, r] : models) o[m] = reuse_json(l, m, r);
        rdays[day] = std::move(o);
    }
    for (const auto& [m, r] : rsum) rtotal[m] = reuse_json(l, m, r);
    Json cost = Json::object();
    for (const auto& [m, c] : l.cost)
        cost[m] = { { "a_ms", c.a }, { "b_ms", c.b }, { "samples", c.samples }, { "fitted", c.fitted } };

    return Json{ { "since", l.days.empty() ? Json() : Json(l.days.begin()->first) },
                 { "days", std::move(days) }, { "total", std::move(total) },
                 { "reuse", Json{ { "days", std::move(rdays) }, { "total", std::move(rtotal) } } },
                 { "cost", std::move(cost) } };
}

void reset_for_test() {
    Ledger& l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    l.days.clear();
    l.reuse.clear();
    l.cost.clear();
    l.saves.clear();
    l.path.clear();
    l.dirty = false;
}

}  // namespace rad::disk_writes
