/* history_test.cpp -- the dashboard's hour of history (core/server/history.h).
 *
 *   Rows     what two consecutive /stats objects yield: instantaneous figures from one, rates from
 *            the difference, and nothing where a counter did not move
 *   Encoder  the encoder's busy share across a long pass, items a second and queue, and a gap where
 *            a counter went back
 *   Fleet    a card's telemetry, a model's state and its bytes on each card
 *   Ring     an hour is kept, a value a sample did not yield is null, and `since` cuts
 *   Requests a request is recorded once when it finishes, seen done or gone between two samples
 *   Starts   a model's counters start over with it: no rate across a restart
 *   Live     a response body carries the latest sample's object, and none for a model not open
 *
 * No server: JSON objects in, JSON out.
 */
#include "rad_test.h"

#include "server/history.h"
#include "util/disk_writes.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <ctime>
#include <fstream>
#include <string>

using namespace rad;
using namespace rad::server;

namespace {

double of(const History::Row& r, const std::string& k) {
    for (const auto& [name, v] : r)
        if (name == k) return v;
    return std::nan("");
}
bool has(const History::Row& r, const std::string& k) { return std::isfinite(of(r, k)); }

/* steps_prefill / steps_mixed stay 0 unless a test passes them: they show a sample carried prefill
 * work. */
json stats(int64_t started, double steps_decode, double step_ns_decode, double total_requests,
           double steps_prefill = 0, double steps_mixed = 0) {
    return json::parse(R"({"started_at": )" + std::to_string(started) + R"(, "decode_tps": 120.5, "prefill_tps": 900,
        "steps_prefill": )" + std::to_string(steps_prefill) + R"(, "steps_mixed": )" + std::to_string(steps_mixed) + R"(,
        "running": 2, "waiting": 1, "preempted": 0, "in_flight": 3, "prefix_hit_rate": 0.75,
        "kv_bytes_used": 4000, "kv_bytes_total": 16000, "kv_tokens_used": 1000, "kv_tokens_total": 4000, "kv_tokens_max": 6000,
        "kv_tokens_cached": 250,
        "step_ns_decode_best": 21000000, "jobs": {"running": 0, "done": 0, "last_ms": 0},
        "steps": )" + std::to_string(steps_decode) + R"(, "step_ns": )" + std::to_string(step_ns_decode) + R"(,
        "steps_decode": )" + std::to_string(steps_decode) + R"(, "step_ns_decode": )" + std::to_string(step_ns_decode) + R"(,
        "total_requests": )" + std::to_string(total_requests) + R"(,
        "draft_positions": [{"reached": )" + std::to_string(steps_decode) + R"(, "accepted": )" +
        std::to_string(steps_decode / 2) + R"(}], "requests": []})");
}

}  // namespace

TEST(one_stats_object_yields_the_instantaneous_figures_and_no_rate) {
    const History::Row r = History::model_row(stats(7, 100, 2.2e9, 10), nullptr, 0);
    CHECK_EQ(of(r, "decode"), 120.5);
    CHECK_EQ(of(r, "running"), 2.0);
    CHECK_EQ(of(r, "flight"), 3.0);
    CHECK_EQ(of(r, "hit"), 0.75);
    /* A quarter of the tokens are kept turns, so a quarter of the bytes. */
    CHECK_EQ(of(r, "kvKept"), 1000.0);
    CHECK_EQ(of(r, "kvRead"), 3000.0);
    /* The pool in tokens: held, what it holds now, and the most its carve could hold. */
    CHECK_EQ(of(r, "kvTokUsed"), 1000.0);
    CHECK_EQ(of(r, "kvTokCap"), 4000.0);
    CHECK_EQ(of(r, "kvTokMax"), 6000.0);
    CHECK_EQ(of(r, "kvTokKept"), 250.0);
    CHECK_EQ(of(r, "kvTokRead"), 750.0);
    CHECK_EQ(of(r, "stepBest"), 21.0);
    CHECK(!has(r, "step"));
    CHECK(!has(r, "reqRate"));
    CHECK(!has(r, "accept"));
}

TEST(two_stats_objects_yield_rates_over_the_time_between_them) {
    const json a = stats(7, 100, 2.2e9, 10), b = stats(7, 150, 3.3e9, 14);
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_EQ(of(r, "reqRate"), 2.0);                 /* four requests in two seconds */
    CHECK_EQ(of(r, "step"), 22.0);                   /* 1.1e9 ns over 50 steps */
    CHECK_EQ(of(r, "accept"), 0.5);                  /* 25 accepted of 50 reached */
    CHECK_EQ(of(r, "tokStep"), 1.5);
    /* No step ran: no step time, and the counters that did not move yield no acceptance. */
    const History::Row idle = History::model_row(a, &a, 1.0);
    CHECK(!has(idle, "step"));
    CHECK(!has(idle, "accept"));
    CHECK_EQ(of(idle, "reqRate"), 0.0);
}

/* The engine's decode rate is its own recent average and holds its last value when the device stops
 * advancing: while requests decode and no decode step finished, the rate is a gap, not that value. */
TEST(a_frozen_decode_rate_is_a_gap_not_a_stale_number) {
    const json a = stats(7, 100, 2.2e9, 10);
    json frozen = stats(7, 100, 2.2e9, 10);                       /* nothing moved */
    frozen["requests"] = json::parse(R"([{"id": "r1", "state": "decode"}])");
    CHECK(!has(History::model_row(frozen, &a, 1.0), "decode"));
    CHECK_EQ(of(History::model_row(frozen, &a, 1.0), "busy"), 1.0);
    /* With nothing decoding the held average is no reading at all: the rate is 0. */
    CHECK_EQ(of(History::model_row(stats(7, 100, 2.2e9, 10), &a, 1.0), "decode"), 0.0);
    /* The engine's own zero is a reading -- idle, nothing accepted -- not a leftover. */
    json idle = stats(7, 100, 2.2e9, 10);
    idle["decode_tps"] = 0.0;
    CHECK_EQ(of(History::model_row(idle, &a, 1.0), "decode"), 0.0);
    /* One step in the interval proves the number is current. */
    CHECK_EQ(of(History::model_row(stats(7, 101, 2.22e9, 10), &a, 1.0), "decode"), 120.5);
}

TEST(a_prompt_s_prefill_rate_is_its_fresh_tokens_over_its_own_prefill_time_once) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 100, 2.2e9, 10);
    b["requests"] = json::parse(R"([{"id": "r1", "state": "decode", "prompt": 5000, "cached": 1000, "prefill_s": 2.0}])");
    CHECK_EQ(of(History::model_row(b, &a, 1.0), "prefillRate"), 2000.0);
    /* The next sample sees the same request past its prefill: it is counted once. */
    CHECK(!has(History::model_row(b, &b, 1.0), "prefillRate"));
}

TEST(the_encoder_figures_come_from_two_stats_objects_and_a_reset_is_a_gap) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 100, 2.2e9, 10);
    a["encode_items"] = 4;  a["encode_patches"] = 4000; a["encode_ns"] = 1.0e9; a["encode_pending"] = 0;
    b["encode_items"] = 6;  b["encode_patches"] = 7000; b["encode_ns"] = 2.5e9; b["encode_pending"] = 1;
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_NEAR(of(r, "encBusy"), 0.75, 1e-12);       /* 1.5 s of encoding in two seconds */
    CHECK_EQ(of(r, "encRate"), 1.0);
    CHECK_EQ(of(r, "encPatch"), 1500.0);
    CHECK_EQ(of(r, "encWait"), 1.0);
    /* A 3 s pass read at 5 Hz: encode_ns grows as it runs, so every sample it spans reads fully
     * busy and the busy area is the pass, not one spike at its end. */
    json prev = b;
    double area = 0;
    for (int i = 1; i <= 15; ++i) {
        json cur = prev;
        cur["encode_ns"] = 2.5e9 + i * 0.2e9;
        const double v = of(History::model_row(cur, &prev, 0.2), "encBusy");
        CHECK_NEAR(v, 1.0, 1e-9);
        area += v * 0.2;
        prev = cur;
    }
    CHECK_NEAR(area, 3.0, 1e-9);
    /* A sample a little shorter than the server's clock says (sampler jitter) reads as fully busy. */
    json c = b;
    c["encode_ns"] = 2.5e9 + 0.21e9;
    CHECK_EQ(of(History::model_row(c, &b, 0.2), "encBusy"), 1.0);
    /* The counters went back without a new start: no rate, not a negative one. The queue is
     * instantaneous and still reads. */
    const History::Row back = History::model_row(a, &b, 1.0);
    CHECK(!has(back, "encBusy"));
    CHECK(!has(back, "encRate"));
    CHECK(!has(back, "encPatch"));
    CHECK_EQ(of(back, "encWait"), 0.0);
    /* A /stats object without the encoder's keys yields none of its figures. */
    const History::Row none = History::model_row(stats(7, 150, 3.3e9, 10), &a, 1.0);
    CHECK(!has(none, "encBusy"));
    CHECK(!has(none, "encWait"));
}


/* The prefill average is aged only by steps, so while the model only decodes it holds the last
 * prompt's rate: with no prompt in prefill the rate reads 0, not that value. */
TEST(a_held_prefill_rate_reads_zero_not_a_steady_throughput) {
    const json a = stats(7, 100, 2.2e9, 10);
    /* Fifty decode steps and no prefill work: the held number is a leftover; the rate is 0. */
    CHECK_EQ(of(History::model_row(stats(7, 150, 3.3e9, 10), &a, 1.0), "prefill"), 0.0);
    /* A prompt in prefill whose step has not finished yet: the rate is under way, so it stands. */
    json prefilling = stats(7, 150, 3.3e9, 10);
    prefilling["requests"] = json::parse(R"([{"id": "r1", "state": "prefill"}])");
    CHECK_EQ(of(History::model_row(prefilling, &a, 1.0), "prefill"), 900.0);
    /* One prefill-bearing step in the interval proves it is current. A mixed step carries a
     * prefill chunk as well as decode rows, so either shape licenses the figure. */
    CHECK_EQ(of(History::model_row(stats(7, 150, 3.3e9, 10, 1, 0), &a, 1.0), "prefill"), 900.0);
    CHECK_EQ(of(History::model_row(stats(7, 150, 3.3e9, 10, 0, 1), &a, 1.0), "prefill"), 900.0);
    /* The engine's own zero is a reading and always passes: the graph reads 0 through idle. */
    json idle = stats(7, 100, 2.2e9, 10);
    idle["prefill_tps"] = 0.0;
    CHECK_EQ(of(History::model_row(idle, &a, 1.0), "prefill"), 0.0);
    /* The ring's first sample has nothing to be gated against, so the figure stands. */
    CHECK_EQ(of(History::model_row(stats(7, 100, 2.2e9, 10), nullptr, 0), "prefill"), 900.0);
}

/* A prefill chunk can run for seconds and the counters are published when it ends, so the samples
 * inside it see no step advance: with the step open as a prefill-bearing one, the engine's last
 * rate is what is under way, and a zero (no prompt measured yet) is not a reading. */
TEST(a_running_prefill_step_keeps_the_prefill_line_drawing) {
    const json a = stats(7, 100, 2.2e9, 10);
    json inside = a;
    inside["step_open_phase"] = 0;
    inside["step_open_s"] = 1.5;
    CHECK_EQ(of(History::model_row(inside, &a, 0.2), "prefill"), 900.0);
    inside["step_open_phase"] = 2;
    CHECK_EQ(of(History::model_row(inside, &a, 0.2), "prefill"), 900.0);
    inside["prefill_tps"] = 0.0;
    CHECK(!has(History::model_row(inside, &a, 0.2), "prefill"));
    /* An open decode step with no prompt in prefill: the prefill rate is 0. */
    json decoding = a;
    decoding["step_open_phase"] = 1;
    CHECK_EQ(of(History::model_row(decoding, &a, 0.2), "prefill"), 0.0);
    /* An idle model with no requests, no step open and none finished is not busy. */
    json idle = a;
    idle["running"] = 0;
    idle["step_open_phase"] = -1;
    CHECK_EQ(of(History::model_row(idle, &a, 0.2), "busy"), 0.0);
}

/* Experts that all sit in VRAM have no hit rate and no moves to chart. */
TEST(expert_hits_and_moves_need_a_tiered_model) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 150, 3.3e9, 10);
    for (json* s : { &a, &b }) (*s)["experts"] = { { "tiered", false }, { "routed", 0 }, { "routed_res", 0 },
                                                   { "promotions", 0 }, { "demotions", 0 } };
    b["experts"]["routed"] = 100;
    b["experts"]["routed_res"] = 100;
    b["experts"]["promotions"] = 4;
    CHECK(!has(History::model_row(b, &a, 1.0), "expHit"));
    CHECK(!has(History::model_row(b, &a, 1.0), "expIn"));
    a["experts"]["tiered"] = true;
    b["experts"]["tiered"] = true;
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_EQ(of(r, "expHit"), 1.0);
    CHECK_EQ(of(r, "expIn"), 2.0);
}

/* KV given up a second, from /stats `kv_dropped`: one band per tier lost from, `dead` apart from
 * whichever tier lost it, moves to the host apart from losses; a counter that went back is no
 * negative rate. Snapshots by why. Without the objects, no figures. */
TEST(kv_drops_are_rates_by_where_they_went_and_dead_is_its_own_band) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 150, 3.3e9, 10);
    CHECK(!has(History::model_row(b, &a, 1.0), "dropVram"));
    auto drops = [](double vp, double vd, double th, double hp, double hd, double run, double hit) {
        return json{ { "vram", { { "pressure", vp }, { "reserve", 0 }, { "dead", vd } } },
                     { "vram_to_host", { { "pressure", th }, { "ttl", th } } },
                     { "host", { { "pressure", hp }, { "dead", hd } } },
                     { "running", { { "preempt", run } } },
                     { "hit", { { "no_snapshot", hit } } } };
    };
    a["kv_dropped"] = drops(100, 10, 50, 0, 0, 0, 1000);
    b["kv_dropped"] = drops(300, 50, 150, 40, 20, 64, 900);   /* `hit` went back */
    a["snapshots_dropped"] = { { "retention", 1 }, { "store_full", 0 }, { "ttl", 0 }, { "release", 0 }, { "dead", 0 } };
    b["snapshots_dropped"] = { { "retention", 3 }, { "store_full", 0 }, { "ttl", 0 }, { "release", 0 }, { "dead", 4 } };
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_EQ(of(r, "dropVram"), 100.0);
    CHECK_EQ(of(r, "dropDead"), 30.0);      /* (40 from VRAM + 20 from the host) / 2 s */
    CHECK_EQ(of(r, "dropHost"), 20.0);
    CHECK_EQ(of(r, "dropToHost"), 100.0);   /* every why of the move */
    CHECK_EQ(of(r, "dropRun"), 32.0);
    CHECK_EQ(of(r, "dropHit"), 0.0);
    CHECK_EQ(of(r, "snapRet"), 1.0);
    CHECK_EQ(of(r, "snapDead"), 2.0);
    CHECK_EQ(of(r, "snapFull"), 0.0);
}

TEST(the_fleet_row_holds_telemetry_states_and_bytes_per_card) {
    const json f = json::parse(R"({"models": [
        {"id": "a", "state": "resident", "cards": [0, 1], "vram_bytes_per_card": 1000},
        {"id": "b", "state": "parked", "cards": [1], "vram_bytes_per_card": 0},
        {"id": "c", "state": "cold"}],
      "cards": [{"card": 0, "busy": 0.5, "power_w": 200, "temp_c": 60, "free_bytes": 7, "mem_busy": 0.25,
                 "sclk_mhz": 2653, "mclk_mhz": 1258, "temp_mem_c": 68, "fan_pct": 93},
                {"card": 1, "free_bytes": 9}]})");
    const History::Row r = History::fleet_row(f);
    CHECK_EQ(of(r, "s:a"), 3.0);
    CHECK_EQ(of(r, "s:b"), 1.0);
    CHECK_EQ(of(r, "s:c"), 0.0);
    CHECK_EQ(of(r, "busy0"), 0.5);
    CHECK_EQ(of(r, "power0"), 200.0);
    CHECK_EQ(of(r, "temp0"), 60.0);
    CHECK_EQ(of(r, "memb0"), 0.25);
    CHECK_EQ(of(r, "sclk0"), 2653.0);
    CHECK_EQ(of(r, "mclk0"), 1258.0);
    CHECK_EQ(of(r, "tmem0"), 68.0);
    CHECK_EQ(of(r, "fan0"), 93.0);
    CHECK(!has(r, "busy1"));                         /* not sampled is a gap, not a zero */
    for (const char* k : { "memb1", "sclk1", "mclk1", "tmem1", "fan1" }) CHECK(!has(r, k));
    CHECK_EQ(of(r, "c0:a"), 1000.0);
    CHECK_EQ(of(r, "c1:a"), 1000.0);
    CHECK_EQ(of(r, "c0:b"), 0.0);                    /* a model with nothing on a card is an empty band */
    CHECK_EQ(of(r, "c1:c"), 0.0);
}

TEST(the_ring_keeps_an_hour_and_since_cuts) {
    History h;
    for (int i = 0; i < History::kKeepS + 10; ++i) h.model_sample("m", stats(7, 100 + i, 2.2e9 + 2e7 * i, 10), 1000.0 + i);
    json all = h.model_since("m", 0);
    CHECK_EQ((int)all["t"].size(), History::kKeepS);
    CHECK_EQ(all["t"][0].get<double>(), 1010.0);                    /* the ten oldest are gone */
    CHECK_EQ((int)all["c"]["decode"].size(), History::kKeepS);
    CHECK_EQ(all["keep_s"].get<int>(), History::kKeepS);
    json tail = h.model_since("m", 1000.0 + History::kKeepS + 7);
    CHECK_EQ((int)tail["t"].size(), 2);
    CHECK_EQ((int)tail["c"]["step"].size(), 2);
    CHECK_EQ(tail["c"]["step"][0].get<double>(), 20.0);
    /* A model nobody sampled answers with nothing. */
    CHECK_EQ((int)h.model_since("other", 0)["t"].size(), 0);
}

TEST(a_value_a_sample_did_not_yield_is_null_and_an_empty_column_is_left_out) {
    History h;
    h.model_sample("m", stats(7, 100, 2.2e9, 10), 10.0);
    h.model_sample("m", stats(7, 150, 3.3e9, 10), 11.0);
    json j = h.model_since("m", 0);
    CHECK(j["c"]["step"][0].is_null());              /* the first sample has no predecessor */
    CHECK_EQ(j["c"]["step"][1].get<double>(), 22.0);
    CHECK(!j["c"].contains("lkAr"));                 /* no link counters in these objects */
}

TEST(a_model_s_rows_carry_its_own_cards_figures_from_the_latest_fleet_sample) {
    /* /history?model= answers callers the fleet's routes refuse, so a model's rows carry what its
     * cards report, and only its cards'. */
    History h;
    h.fleet_sample(json::parse(R"({"models": [{"id": "m", "cards": [1, 2]}, {"id": "n", "cards": [0]}],
        "cards": [{"card": 0, "busy": 0.5},
                  {"card": 1, "busy": 1.0, "mem_busy": 0.35, "sclk_mhz": 2900, "fan_pct": 80},
                  {"card": 2, "busy": 0.9, "temp_c": 70}]})"), 10.0);
    h.model_sample("m", stats(7, 100, 2.2e9, 10), 10.0);
    json j = h.model_since("m", 0);
    CHECK_EQ(j["c"]["busy1"][0].get<double>(), 1.0);
    CHECK_EQ(j["c"]["memb1"][0].get<double>(), 0.35);
    CHECK_EQ(j["c"]["sclk1"][0].get<double>(), 2900.0);
    CHECK_EQ(j["c"]["fan1"][0].get<double>(), 80.0);
    CHECK_EQ(j["c"]["busy2"][0].get<double>(), 0.9);
    CHECK_EQ(j["c"]["temp2"][0].get<double>(), 70.0);
    CHECK(!j["c"].contains("busy0"));                /* another model's card */
    CHECK(!j["c"].contains("memb2"));                /* a figure the card did not report */
    /* A model the fleet names no cards for gets no card columns. */
    h.model_sample("x", stats(7, 100, 2.2e9, 10), 10.0);
    CHECK(!h.model_since("x", 0)["c"].contains("busy0"));
}

/* (local) A finished request comes from Server::record, not from the samples: it is numbered,
 * kept, and `since` cuts it by the time it ended (`t1`, unix milliseconds). */
TEST(a_finished_request_is_numbered_kept_and_cut_by_since) {
    History h;
    h.request_done("m", json::parse(R"({"rid": "r1", "t0": 1794590850000, "t1": 1794590851000, "out": 90})"));
    h.request_done("m", json::parse(R"({"rid": "r2", "t0": 1794590851000, "t1": 1794590852500, "out": 5})"));
    json r = h.model_since("m", 0)["requests"];
    REQUIRE_EQ((int)r.size(), 2);
    CHECK_EQ(r[0]["rid"].get<std::string>(), "r1");
    CHECK_EQ(r[0]["n"].get<int64_t>(), (int64_t)1);
    CHECK_EQ(r[1]["n"].get<int64_t>(), (int64_t)2);
    CHECK_EQ((int)h.model_since("m", 1794590851.0)["requests"].size(), 1);
    CHECK_EQ((int)h.model_since("m", 1794590852.5)["requests"].size(), 0);
    CHECK_EQ((int)h.model_since("other", 0)["requests"].size(), 0);
    /* The samples no longer make requests: a row that leaves the table records nothing. */
    json s = stats(7, 100, 2.2e9, 10);
    s["requests"] = json::parse(R"([{"id": "r9", "state": "decode", "prompt": 4, "cached": 0, "output": 1, "ctx": 5, "tps": 5}])");
    h.model_sample("m", s, 10.0);
    s["requests"] = json::array();
    h.model_sample("m", s, 11.0);
    CHECK_EQ((int)h.model_since("m", 0)["requests"].size(), 2);
}

namespace {
std::string temp_dir() {
    static std::atomic<int> seq{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::error_code ec;
    const auto base = std::filesystem::temp_directory_path(ec);
    if (ec) return std::string();
    const auto p = base / ("history_test_" + std::to_string(stamp) + "_" + std::to_string(++seq));
    std::filesystem::create_directories(p, ec);
    return ec ? std::string() : p.string();
}
void remove_dir(const std::string& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
int lines_of(const std::string& path) {
    std::ifstream in(path);
    std::string l;
    int n = 0;
    while (std::getline(in, l)) n += !l.empty();
    return n;
}
}  // namespace

/* (local) The write ledger counts by source and by day, keeps its days in its file across a
 * restart, and adds what was counted before the file was read to what the file holds. */
TEST(the_write_ledger_counts_by_source_and_survives_a_restart) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    const std::string file = dir + "/disk-writes.json";
    disk_writes::reset_for_test();
    disk_writes::init(file);
    disk_writes::add("kvsnap:qwen27b", 1000);
    disk_writes::add("kvsnap:qwen27b", 500);
    disk_writes::add("history", 20);
    disk_writes::add("history", 0);     /* nothing written: no entry */
    disk_writes::add("", 99);           /* no source: not counted */
    REQUIRE(disk_writes::flush());
    json r = disk_writes::report();
    CHECK_EQ(r["total"]["kvsnap:qwen27b"].get<int64_t>(), (int64_t)1500);
    CHECK_EQ(r["total"]["history"].get<int64_t>(), (int64_t)20);
    CHECK_EQ((int)r["total"].size(), 2);
    CHECK_EQ((int)r["days"].size(), 1);
    CHECK(r["since"].is_string());

    disk_writes::reset_for_test();       /* a restart */
    disk_writes::add("bodies", 7);       /* counted before the file is read */
    disk_writes::init(file);
    disk_writes::add("history", 5);
    r = disk_writes::report();
    CHECK_EQ(r["total"]["kvsnap:qwen27b"].get<int64_t>(), (int64_t)1500);
    CHECK_EQ(r["total"]["history"].get<int64_t>(), (int64_t)25);
    CHECK_EQ(r["total"]["bodies"].get<int64_t>(), (int64_t)7);
    disk_writes::reset_for_test();
}

/* (local) Every request row the history appends to its file is counted as a "history" write, to
 * the byte: the line and its newline. */
TEST(the_ledger_keeps_each_models_saves_of_the_last_24_hours_across_a_restart) {
    /* (local) The write bound reads the bytes of the model's saves in the last 24 hours and the
     * time of its newest save; both come back from the file after a restart. */
    namespace dw = rad::disk_writes;
    dw::reset_for_test();
    const std::string path = (std::filesystem::temp_directory_path() / "dw_saves_test.json").string();
    std::error_code ec;
    std::filesystem::remove(path, ec);
    dw::init(path);
    CHECK_EQ(dw::save_bytes_24h("m"), 0ll);
    CHECK_EQ(dw::seconds_since_save("m"), -1ll);
    dw::note_save("m", 1000);
    dw::note_save("m", 24);
    dw::note_save("other", 7);
    CHECK_EQ(dw::save_bytes_24h("m"), 1024ll);
    CHECK_EQ(dw::save_bytes_24h("other"), 7ll);
    CHECK(dw::seconds_since_save("m") >= 0 && dw::seconds_since_save("m") < 5);
    REQUIRE(dw::flush());
    dw::reset_for_test();
    CHECK_EQ(dw::seconds_since_save("m"), -1ll);
    dw::init(path);
    CHECK_EQ(dw::save_bytes_24h("m"), 1024ll);
    CHECK(dw::seconds_since_save("m") >= 0 && dw::seconds_since_save("m") < 5);
    CHECK_EQ(dw::seconds_since_save("none"), -1ll);
    dw::reset_for_test();
    /* A save older than the window no longer counts, but its time still feeds the interval. */
    {
        const int64_t old = (int64_t)std::time(nullptr) - 90000;
        std::ofstream o(path, std::ios::binary | std::ios::trunc);
        o << "{\"version\":1,\"saves\":{\"m\":[[" << old - 10 << ",500],[" << old << ",700]]}}";
    }
    dw::init(path);
    CHECK_EQ(dw::save_bytes_24h("m"), 0ll);
    CHECK(dw::seconds_since_save("m") >= 90000);
    dw::note_save("m", 30);
    CHECK_EQ(dw::save_bytes_24h("m"), 30ll);
    dw::reset_for_test();
    std::filesystem::remove(path, ec);
}

TEST(the_ledger_turns_file_reuse_into_saved_prefill_time_with_the_fitted_curve) {
    /* (local) Requests whose prefill follows T(n) = 0.5 n + 1e-6 n^2 ms: the fit recovers the
     * curve, and the tokens the file gave back become a*tokens + b*pos2 milliseconds. */
    namespace dw = rad::disk_writes;
    dw::reset_for_test();
    dw::add_reuse("m", 16, 0);
    {
        const json r = dw::report(90);
        const std::string day = r["reuse"]["days"].begin().key();
        CHECK_EQ(r["reuse"]["days"][day]["m"]["tokens"].get<int64_t>(), 16);
        CHECK(!r["reuse"]["days"][day]["m"].contains("saved_s"));   /* no curve yet */
    }
    std::vector<dw::PrefillSample> s;
    auto T = [](double n) { return 0.5 * n + 1e-6 * n * n; };
    for (int i = 0; i < 40; ++i) {
        const double cached = 1000.0 * (i % 7) * 10, computed = 600.0 + 400.0 * i;
        s.push_back({ computed, cached, T(cached + computed) - T(cached) });
    }
    s.push_back({ 2000, 0, 1e7 });     /* one request that waited behind others: trimmed */
    s.push_back({ 100, 0, 50 });       /* too short to fit on */
    dw::fit_prefill_cost("m", s);
    const json r = dw::report(90);
    REQUIRE(r["cost"].contains("m"));
    CHECK(std::fabs(r["cost"]["m"]["a_ms"].get<double>() - 0.5) < 1e-3);
    CHECK(std::fabs(r["cost"]["m"]["b_ms"].get<double>() - 1e-6) < 1e-9);
    /* 16 tokens at positions 0..15: 0.5 * 16 + 1e-6 * 256 ms. */
    dw::add_reuse("m", 16, 16 * 16);
    const json r2 = dw::report(90);
    CHECK_EQ(r2["reuse"]["total"]["m"]["tokens"].get<int64_t>(), 32);
    CHECK(std::fabs(r2["reuse"]["total"]["m"]["saved_s"].get<double>() - 0.0) < 0.05);

    /* The counts and the curve survive a restart through the file. */
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    const std::string path = dir + "/disk-writes.json";
    dw::reset_for_test();
    dw::init(path);
    dw::add_reuse("m", 1000000, 1000000LL * 1000000LL);
    dw::fit_prefill_cost("m", s);
    REQUIRE(dw::flush());
    dw::reset_for_test();
    dw::init(path);
    const json r3 = dw::report(90);
    CHECK_EQ(r3["reuse"]["total"]["m"]["tokens"].get<int64_t>(), 1000000);
    /* 0.5 * 1e6 + 1e-6 * 1e12 ms = 1.5e6 ms = 1500 s. */
    CHECK(std::fabs(r3["reuse"]["total"]["m"]["saved_s"].get<double>() - 1500.0) < 1.0);
    dw::reset_for_test();
}

TEST(each_request_row_written_counts_in_the_write_ledger) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    disk_writes::reset_for_test();
    {
        History h;
        h.set_dir(dir);
        for (int i = 0; i < 3; ++i)
            h.request_done("qwen27b", json::parse(R"({"t1": )" + std::to_string(1000 + i) + R"(, "out": 7})"));
    }
    const int64_t on_disk = (int64_t)std::filesystem::file_size(dir + "/qwen27b.jsonl");
    CHECK_EQ(disk_writes::report()["total"].value("history", (int64_t)-1), on_disk);
    disk_writes::reset_for_test();
}

/* (local) With a directory, the requests outlive the process: a new History reads them back,
 * numbers on from the last, and answers all of them as columns. */
TEST(the_request_log_survives_a_restart_and_numbers_on) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    {
        History h;
        h.set_dir(dir);
        for (int i = 0; i < 3; ++i)
            h.request_done("qwen27b", json::parse(R"({"t1": )" + std::to_string(1000 + i) + R"(, "out": 7, "ses": "s"})"));
    }
    CHECK_EQ(lines_of(dir + "/qwen27b.jsonl"), 3);
    History h;
    h.set_dir(dir);
    CHECK_EQ((int)h.model_since("qwen27b", 0)["requests"].size(), 3);
    h.request_done("qwen27b", json::parse(R"({"t1": 2000})"));
    const json b = json::parse(h.requests_body("qwen27b"));
    REQUIRE_EQ((int)b["rows"].size(), 4);
    const json& keys = b["keys"];
    REQUIRE_EQ(keys[0].get<std::string>(), "n");
    CHECK_EQ(b["rows"][3][0].get<int64_t>(), (int64_t)4);
    int ses = -1;
    for (size_t i = 0; i < keys.size(); ++i) if (keys[i].get<std::string>() == "ses") ses = (int)i;
    REQUIRE(ses >= 0);
    CHECK_EQ(b["rows"][0][ses].get<std::string>(), "s");
    CHECK(b["rows"][3][ses].is_null());
    /* A model's name never leaves the directory. */
    h.request_done("../x/y", json::parse(R"({"t1": 1})"));
    CHECK_EQ(lines_of(dir + "/.._x_y.jsonl") + lines_of(dir + "/_.._x_y.jsonl"), 1);
    remove_dir(dir);
}

/* (local) A file over the cap is cut to its newest kLogCap records when it is read. */
TEST(the_request_log_keeps_its_newest_records_up_to_the_cap) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    const int n = (int)History::kLogCap + 5;
    {
        std::ofstream out(dir + "/m.jsonl");
        for (int i = 1; i <= n; ++i) out << "{\"n\":" << i << ",\"t1\":" << i << "}\n";
        out << "{\"n\":";                         /* a torn last line */
    }
    History h;
    h.set_dir(dir);
    const json r = h.model_since("m", 0)["requests"];
    REQUIRE_EQ((int)r.size(), History::kRequests);
    CHECK_EQ(r[r.size() - 1]["n"].get<int64_t>(), (int64_t)n);
    CHECK_EQ(lines_of(dir + "/m.jsonl"), (int)History::kLogCap);
    h.request_done("m", json::parse(R"({"t1": 9999999})"));
    const json last = h.model_since("m", 0)["requests"];
    CHECK_EQ(last[last.size() - 1]["n"].get<int64_t>(), (int64_t)n + 1);
    remove_dir(dir);
}

/* (local) A directory that cannot be written costs nothing but the file: requests stay in memory. */
TEST(an_unwritable_request_log_keeps_requests_in_memory) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    const std::string blocker = dir + "/file";
    { std::ofstream f(blocker); f << "x"; }
    History h;
    h.set_dir(blocker + "/sub");
    h.request_done("m", json::parse(R"({"t1": 5})"));
    h.request_done("m", json::parse(R"({"t1": 6})"));
    CHECK_EQ((int)h.model_since("m", 0)["requests"].size(), 2);
    CHECK_EQ((int)json::parse(h.requests_body("m"))["rows"].size(), 2);
    remove_dir(dir);
}

/* A page asks for what came after the last sample time it was given. Times are sent to the
 * millisecond, so a sample taken between two milliseconds must not be later than its own sent
 * time: asked with it, the history answers with nothing of that sample. */
TEST(asking_with_the_last_time_given_does_not_repeat_a_sample) {
    for (double frac : { 0.0, 0.0004, 0.0006, 0.84561, 0.9996 }) {
        History h;
        json s = stats(7, 100, 2.2e9, 10);
        h.model_sample("m", s, 1794590850.0 + frac);
        h.model_sample("m", s, 1794590851.0 + frac);
        const json all = h.model_since("m", 0);
        REQUIRE_EQ((int)all["t"].size(), 2);
        const double last = all["t"][1].get<double>();
        /* The page sends the number back as text. */
        const double asked = std::strtod(json(last).dump().c_str(), nullptr);
        const json next = h.model_since("m", asked);
        CHECK_EQ((int)next["t"].size(), 0);
        /* Asked with the sample before, it gets exactly the last one. */
        const json one = h.model_since("m", all["t"][0].get<double>());
        CHECK_EQ((int)one["t"].size(), 1);
        h.fleet_sample(json::parse(R"({"models": [], "cards": [{"card": 0, "free_bytes": 7}]})"), 1794590851.0 + frac);
        const json f = h.fleet_since(0);
        REQUIRE_EQ((int)f["t"].size(), 1);
        CHECK_EQ((int)h.fleet_since(f["t"][0].get<double>())["t"].size(), 0);
    }
}

TEST(a_restarted_model_yields_no_rate_across_the_restart) {
    History h;
    h.model_sample("m", stats(7, 5000, 9e10, 400), 10.0);
    h.model_sample("m", stats(8, 10, 2.2e8, 1), 11.0);        /* started_at moved: counters began again */
    json j = h.model_since("m", 0);
    CHECK(!j["c"].contains("step"));
    h.model_sample("m", stats(8, 20, 4.4e8, 3), 12.0);
    j = h.model_since("m", 0);
    CHECK_EQ(j["c"]["step"][2].get<double>(), 22.0);
    CHECK_EQ(j["c"]["reqRate"][2].get<double>(), 2.0);
    h.forget("m");
    CHECK_EQ((int)h.model_since("m", 0)["t"].size(), 0);
}

TEST(a_body_carries_the_latest_sample_s_object_as_live) {
    History h;
    CHECK_EQ(h.fleet_body(0), R"({"keep_s":3600,"t":[],"c":{},"live":null})");
    const json s = stats(7, 100, 2.2e9, 10);
    h.model_sample("m", s, 10.0, R"({"decode_tps":120.5})");
    json b = json::parse(h.model_body("m", 0));
    CHECK_EQ(b["live"]["decode_tps"].get<double>(), 120.5);
    CHECK_EQ((int)b["t"].size(), 1);
    /* A model that is not open keeps its history and has no live object. */
    h.model_closed("m");
    b = json::parse(h.model_body("m", 0));
    CHECK(b["live"].is_null());
    CHECK_EQ((int)b["t"].size(), 1);
    CHECK(json::parse(h.model_body("unknown", 0))["live"].is_null());
}

namespace {
int key_index(const json& keys, const std::string& name) {
    for (size_t i = 0; i < keys.size(); ++i)
        if (keys[i].is_string() && keys[i].get<std::string>() == name) return (int)i;
    return -1;
}
}  // namespace

TEST(multi_model_global_n_survives_restart_and_ignores_tmp_and_torn_lines) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    {
        History h;
        h.set_dir(dir);
        h.request_done("qwen27b", json::parse(R"({"t0":1000,"t1":1100,"model":"rad"})"));
        h.request_done("qwen3-asr", json::parse(R"({"t0":1050,"t1":1200,"model":"qwen3-asr","kind":"asr","audio_s":3.5})"));
        h.request_done("qwen-image-turbo", json::parse(R"({"t0":1100,"t1":1300,"model":"qwen-image-turbo","kind":"image"})"));
    }
    /* A leftover .jsonl.tmp file and a torn last line without '\n' must be ignored at startup. */
    {
        std::ofstream tmp(dir + "/qwen27b.jsonl.tmp");
        tmp << "{\"n\":99999,\"t1\":99999}\n";
    }
    {
        std::ofstream torn(dir + "/qwen3-asr.jsonl", std::ios::app);
        torn << "{\"n\":88888,\"t1\":";
    }

    History h;
    h.set_dir(dir);
    h.request_done("qwen27b", json::parse(R"({"t0":1400,"t1":1500,"model":"qwen27b"})"));

    const json page = json::parse(h.requests_page(RequestsQuery{}));
    const json& keys = page["keys"];
    const int i_n = key_index(keys, "n");
    const int i_fm = key_index(keys, "fm");
    const int i_model = key_index(keys, "model");
    const int i_kind = key_index(keys, "kind");
    const int i_audio = key_index(keys, "audio_s");
    REQUIRE(i_n >= 0 && i_fm >= 0 && i_model >= 0 && i_kind >= 0 && i_audio >= 0);
    CHECK_EQ(page["total"].get<int64_t>(), (int64_t)4);
    CHECK(!page["has_more"].get<bool>());
    CHECK_EQ(page["min_n"].get<int64_t>(), (int64_t)1);
    REQUIRE_EQ((int)page["rows"].size(), 4);
    CHECK_EQ(page["rows"][0][i_n].get<int64_t>(), (int64_t)1);
    CHECK_EQ(page["rows"][0][i_fm].get<std::string>(), "qwen27b");
    CHECK_EQ(page["rows"][0][i_model].get<std::string>(), "rad");
    CHECK_EQ(page["rows"][0][i_kind].get<std::string>(), "chat");
    CHECK_EQ(page["rows"][1][i_n].get<int64_t>(), (int64_t)2);
    CHECK_EQ(page["rows"][1][i_fm].get<std::string>(), "qwen3-asr");
    CHECK_EQ(page["rows"][1][i_kind].get<std::string>(), "asr");
    CHECK_EQ(page["rows"][1][i_audio].get<double>(), 3.5);
    CHECK_EQ(page["rows"][2][i_n].get<int64_t>(), (int64_t)3);
    CHECK_EQ(page["rows"][2][i_fm].get<std::string>(), "qwen-image-turbo");
    CHECK_EQ(page["rows"][2][i_kind].get<std::string>(), "image");
    /* Global monotonic n resumed at 4 (not 88889 or 100000). */
    CHECK_EQ(page["rows"][3][i_n].get<int64_t>(), (int64_t)4);
    CHECK_EQ(page["rows"][3][i_fm].get<std::string>(), "qwen27b");
    remove_dir(dir);
}

TEST(unknown_model_lookup_does_not_pollute_logs) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    History h;
    h.set_dir(dir);
    h.request_done("qwen27b", json::parse(R"({"t0":100,"t1":200})"));

    CHECK_EQ((int)h.model_since("ghost", 0)["requests"].size(), 0);
    CHECK_EQ((int)json::parse(h.model_body("ghost", 0))["requests"].size(), 0);
    RequestsQuery gq;
    gq.model = "ghost";
    const json gp = json::parse(h.requests_page(gq));
    CHECK_EQ((int)gp["rows"].size(), 0);
    CHECK_EQ(gp["total"].get<int64_t>(), (int64_t)0);
    CHECK(!gp["has_more"].get<bool>());
    CHECK_EQ(gp["min_n"].get<int64_t>(), (int64_t)0);

    const json all = json::parse(h.requests_page(RequestsQuery{}));
    CHECK_EQ((int)all["rows"].size(), 1);
    CHECK_EQ(all["total"].get<int64_t>(), (int64_t)1);
    remove_dir(dir);
}

TEST(requests_page_paging_filtering_fields_and_legacy_backfill) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    /* Legacy lines without fm or kind across two models. */
    {
        std::ofstream a(dir + "/m1.jsonl");
        a << "{\"n\":1,\"t0\":1000,\"t1\":1100,\"dms\":50}\n";
        a << "{\"n\":3,\"t0\":1200,\"t1\":1300,\"dms\":60}\n";
        a << "{\"n\":5,\"t0\":1400,\"t1\":1500,\"dms\":70}\n";
        std::ofstream b(dir + "/m2.jsonl");
        b << "{\"n\":2,\"t0\":1100,\"t1\":1200,\"dms\":80}\n";
        b << "{\"n\":4,\"t0\":1300,\"t1\":1400,\"dms\":90}\n";
        b << "{\"n\":6,\"t0\":1500,\"t1\":1600,\"dms\":100}\n";
    }
    History h;
    h.set_dir(dir);

    /* Newest page of 2. */
    RequestsQuery q1;
    q1.limit = 2;
    const json p1 = json::parse(h.requests_page(q1));
    const int i_n = key_index(p1["keys"], "n");
    const int i_fm = key_index(p1["keys"], "fm");
    const int i_kind = key_index(p1["keys"], "kind");
    REQUIRE(i_n >= 0 && i_fm >= 0 && i_kind >= 0);
    CHECK_EQ(p1["total"].get<int64_t>(), (int64_t)6);
    CHECK(p1["has_more"].get<bool>());
    CHECK_EQ(p1["min_n"].get<int64_t>(), (int64_t)5);
    REQUIRE_EQ((int)p1["rows"].size(), 2);
    CHECK_EQ(p1["rows"][0][i_n].get<int64_t>(), (int64_t)5);
    CHECK_EQ(p1["rows"][0][i_fm].get<std::string>(), "m1");
    CHECK_EQ(p1["rows"][0][i_kind].get<std::string>(), "chat");
    CHECK_EQ(p1["rows"][1][i_n].get<int64_t>(), (int64_t)6);
    CHECK_EQ(p1["rows"][1][i_fm].get<std::string>(), "m2");

    /* Older page via before_n=5. */
    RequestsQuery q2;
    q2.limit = 2;
    q2.before_n = p1["min_n"].get<int64_t>();
    const json p2 = json::parse(h.requests_page(q2));
    CHECK(p2["has_more"].get<bool>());
    CHECK_EQ(p2["min_n"].get<int64_t>(), (int64_t)3);
    REQUIRE_EQ((int)p2["rows"].size(), 2);
    CHECK_EQ(p2["rows"][0][i_n].get<int64_t>(), (int64_t)3);
    CHECK_EQ(p2["rows"][1][i_n].get<int64_t>(), (int64_t)4);

    /* Final older page via before_n=3. */
    RequestsQuery q3;
    q3.limit = 2;
    q3.before_n = p2["min_n"].get<int64_t>();
    const json p3 = json::parse(h.requests_page(q3));
    CHECK(!p3["has_more"].get<bool>());
    CHECK_EQ(p3["min_n"].get<int64_t>(), (int64_t)1);
    REQUIRE_EQ((int)p3["rows"].size(), 2);
    CHECK_EQ(p3["rows"][0][i_n].get<int64_t>(), (int64_t)1);
    CHECK_EQ(p3["rows"][1][i_n].get<int64_t>(), (int64_t)2);

    /* Gap catch-up via after_n=3 (with limit=2 takes oldest 2 after 3: n=4, 5). */
    RequestsQuery qa;
    qa.after_n = 3;
    qa.limit = 2;
    const json pa = json::parse(h.requests_page(qa));
    CHECK(pa["has_more"].get<bool>());
    REQUIRE_EQ((int)pa["rows"].size(), 2);
    CHECK_EQ(pa["rows"][0][i_n].get<int64_t>(), (int64_t)4);
    CHECK_EQ(pa["rows"][1][i_n].get<int64_t>(), (int64_t)5);

    /* Time-range + fields subset (ignoring unknown fields). */
    RequestsQuery qt;
    qt.t_from = 1250;
    qt.t_to = 1350;
    qt.fields = { "t0", "t1", "dms", "fm", "not_a_real_key" };
    const json pt = json::parse(h.requests_page(qt));
    REQUIRE_EQ((int)pt["keys"].size(), 4);
    CHECK_EQ(pt["keys"][0].get<std::string>(), "t0");
    CHECK_EQ(pt["keys"][1].get<std::string>(), "t1");
    CHECK_EQ(pt["keys"][2].get<std::string>(), "dms");
    CHECK_EQ(pt["keys"][3].get<std::string>(), "fm");
    /* Overlapping [1250, 1350]: n=3 [1200,1300] (t1=1300>=1250, t0=1200<=1350) and n=4 [1300,1400]. */
    REQUIRE_EQ((int)pt["rows"].size(), 2);
    CHECK_EQ(pt["rows"][0][3].get<std::string>(), "m1");
    CHECK_EQ(pt["rows"][1][3].get<std::string>(), "m2");
    remove_dir(dir);
}

TEST(handle_history_requests_enforces_operator_ok_for_all_and_single_model) {
    History h;
    h.request_done("qwen27b", json::parse(R"({"t0":100,"t1":200})"));
    h.request_done("qwen3-asr", json::parse(R"({"t0":200,"t1":300,"kind":"asr"})"));

    HttpRequest req_all;
    req_all.path = "/history/requests";
    const HttpResponse r_all_403 = handle_history_requests(h, req_all, false);
    CHECK_EQ(r_all_403.status, 403);
    CHECK_EQ(json::parse(r_all_403.body)["error"]["type"].get<std::string>(), "permission_error");

    HttpRequest req_model;
    req_model.path = "/history/requests";
    req_model.query["model"] = "qwen27b";
    const HttpResponse r_model_403 = handle_history_requests(h, req_model, false);
    CHECK_EQ(r_model_403.status, 403);

    const HttpResponse r_all_200 = handle_history_requests(h, req_all, true);
    CHECK_EQ(r_all_200.status, 200);
    CHECK_EQ((int)json::parse(r_all_200.body)["rows"].size(), 2);

    const HttpResponse r_model_200 = handle_history_requests(h, req_model, true);
    CHECK_EQ(r_model_200.status, 200);
    CHECK_EQ((int)json::parse(r_model_200.body)["rows"].size(), 1);

    HttpRequest req_fields;
    req_fields.path = "/history/requests";
    req_fields.query["fields"] = "n,fm,kind";
    req_fields.query["limit"] = "1";
    const HttpResponse r_f = handle_history_requests(h, req_fields, true);
    CHECK_EQ(r_f.status, 200);
    const json jf = json::parse(r_f.body);
    REQUIRE_EQ((int)jf["keys"].size(), 3);
    CHECK(jf["has_more"].get<bool>());
    REQUIRE_EQ((int)jf["rows"].size(), 1);
    CHECK_EQ(jf["rows"][0][1].get<std::string>(), "qwen3-asr");
}

TEST(model_body_and_since_omit_requests_when_not_operator) {
    History h;
    h.request_done("m", json::parse(R"({"t1":1000})"));
    const json s_no = h.model_since("m", 0, false);
    CHECK(!s_no.contains("requests"));
    const json b_no = json::parse(h.model_body("m", 0, false));
    CHECK(!b_no.contains("requests"));
    const json b_yes = json::parse(h.model_body("m", 0, true));
    REQUIRE(b_yes.contains("requests"));
    CHECK_EQ((int)b_yes["requests"].size(), 1);
}

TEST(fleet_body_activity_returns_non_adapter_model_stats_tail_and_oldest_n) {
    History h;
    const json s = stats(7, 100, 2.2e9, 10);
    h.model_sample("qwen27b", s, 10.0, R"({"decode_tps":68.5})");
    h.model_sample("qwen27b:lora", s, 10.0, R"({"decode_tps":68.5})");
    h.model_sample("qwen3-asr", s, 10.0, R"({"decode_tps":12.0})");
    h.fleet_sample(json::parse(R"({"models":[],"cards":[]})"), 10.0, R"({"models":[]})");

    h.request_done("qwen27b", json::parse(R"({"t1":1000})"));
    h.request_done("qwen3-asr", json::parse(R"({"t1":1100,"kind":"asr"})"));
    h.request_done("qwen27b", json::parse(R"({"t1":1200})"));

    /* When include_activity == false, matches plain fleet_body(0). */
    CHECK_EQ(h.fleet_body(0, false, 0, {"qwen27b"}), h.fleet_body(0));

    const json a1 = json::parse(h.fleet_body(0, true, 1, {"qwen27b", "qwen3-asr"}));
    REQUIRE(a1.contains("model_stats"));
    CHECK(a1["model_stats"].contains("qwen27b"));
    CHECK(a1["model_stats"].contains("qwen3-asr"));
    CHECK(!a1["model_stats"].contains("qwen27b:lora"));
    CHECK_EQ(a1["model_stats"]["qwen27b"]["decode_tps"].get<double>(), 68.5);
    CHECK_EQ(a1["oldest_n"].get<int64_t>(), (int64_t)0);
    REQUIRE_EQ((int)a1["requests"].size(), 2);
    CHECK_EQ(a1["requests"][0]["n"].get<int64_t>(), (int64_t)2);
    CHECK_EQ(a1["requests"][1]["n"].get<int64_t>(), (int64_t)3);

    /* Exceed kRequests in qwen27b so its ring evicts older records -> oldest_n reports front n. */
    for (int i = 0; i < History::kRequests + 10; ++i)
        h.request_done("qwen27b", json::parse(R"({"t1":)" + std::to_string(2000 + i) + "}"));
    /* Total requests in qwen27b: 2 + (500 + 10) = 512. Evicted: 12 (n=1, 3, 4..13).
     * Oldest kept in qwen27b ring is n=14. */
    const json a2 = json::parse(h.fleet_body(0, true, 500, {"qwen27b", "qwen3-asr"}));
    CHECK_EQ(a2["oldest_n"].get<int64_t>(), (int64_t)14);
    CHECK(!a2["requests"].empty());
    CHECK_EQ(a2["requests"][0]["n"].get<int64_t>(), (int64_t)501);
}

TEST(request_done_handles_invalid_utf8_without_throwing) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    History h;
    h.set_dir(dir);
    json rec = json::object();
    rec["t1"] = 1000;
    rec["err"] = std::string("bad\xff\xfe\x80utf8");
    rec["ua"] = std::string("agent\xc3");
    h.request_done("qwen27b", std::move(rec));

    const json m = h.model_since("qwen27b", 0);
    REQUIRE_EQ((int)m["requests"].size(), 1);
    const std::string dumped = m.dump();
    CHECK(dumped.find("\xef\xbf\xbd") != std::string::npos);

    const json page = json::parse(h.requests_page(RequestsQuery{}));
    REQUIRE_EQ((int)page["rows"].size(), 1);
    const json fl = json::parse(h.fleet_body(0, true, 0, {"qwen27b"}));
    REQUIRE_EQ((int)fl["requests"].size(), 1);
    remove_dir(dir);
}

/* (local) Bodies go to their own store; the row names where, survives a restart, and the cap drops
 * the oldest segments. */
TEST(request_bodies_are_kept_beside_the_row_and_found_by_its_locator) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    std::string loc;
    {
        History h;
        h.set_dir(dir);
        json rec = json::parse(R"({"rid": "chatcmpl-1", "t1": 1000, "out": 3})");
        rec["_body"] = { { "request", R"({"messages":[{"role":"user","content":"hi"}]})" },
                         { "reply", json::array({ { { "text", "hello" }, { "finish", "stop" } } }) } };
        h.request_done("qwen27b", rec);
        h.request_done("qwen27b", json::parse(R"({"rid": "chatcmpl-2", "t1": 1001})"));   /* no body */
        const json b = json::parse(h.requests_body("qwen27b"));
        int col = -1;
        for (size_t i = 0; i < b["keys"].size(); ++i) if (b["keys"][i] == "body") col = (int)i;
        REQUIRE(col >= 0);
        REQUIRE(b["rows"][0][col].is_string());
        loc = b["rows"][0][col].get<std::string>();
        CHECK(b["rows"][1][col].is_null());
        /* The row itself holds no body text. */
        CHECK(h.requests_body("qwen27b").find("hello") == std::string::npos);
    }
    History h;
    h.set_dir(dir);
    const json got = json::parse(h.body_at(loc, "chatcmpl-1"));
    CHECK_EQ(got["reply"][0]["text"].get<std::string>(), "hello");
    CHECK(got["request"].get<std::string>().find("\"hi\"") != std::string::npos);
    CHECK_EQ(got["model"].get<std::string>(), "qwen27b");
    CHECK(h.body_at(loc, "chatcmpl-other").empty());          /* rid must match */
    CHECK(h.body_at("9:0:10", "chatcmpl-1").empty());         /* no such segment */
    CHECK(h.body_at("../1:0:10", "chatcmpl-1").empty());      /* not a locator */
    remove_dir(dir);
}

TEST(the_body_store_cap_drops_whole_old_segments) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    History h;
    h.set_dir(dir);
    h.set_body_cap(History::kBodySegBytes + (History::kBodySegBytes / 2));
    const std::string big(History::kBodySegBytes / 3, 'x');
    std::string first, last;
    for (int i = 0; i < 9; ++i) {
        json rec = json::parse(R"({"t1": 1})");
        rec["rid"] = "r" + std::to_string(i);
        rec["_body"] = { { "request", big }, { "reply", json::array() } };
        h.request_done("m", rec);
    }
    const json b = json::parse(h.requests_body("m"));
    int col = -1;
    for (size_t i = 0; i < b["keys"].size(); ++i) if (b["keys"][i] == "body") col = (int)i;
    REQUIRE(col >= 0);
    first = b["rows"][0][col].get<std::string>();
    last = b["rows"][8][col].get<std::string>();
    CHECK(h.body_at(first, "r0").empty());                     /* its segment was dropped */
    CHECK(!h.body_at(last, "r8").empty());
    uintmax_t total = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir + "/bodies")) total += e.file_size();
    CHECK(total <= (uintmax_t)(History::kBodySegBytes * 2));
    remove_dir(dir);
}

/* (local) Old pkg-0077 .jsonl rows (without lora/body) load with null columns alongside new rows
 * that carry lora. */
TEST(legacy_pkg0077_jsonl_loads_with_lora_column) {
    const std::string dir = temp_dir();
    REQUIRE(!dir.empty());
    {
        std::ofstream out(dir + "/qwen27b.jsonl");
        out << R"({"n":1,"t0":1000,"t1":1100,"rid":"c1","model":"qwen27b","fm":"qwen27b","kind":"chat","path":"/v1/chat/completions","sse":true,"code":200,"err":"","src":"ip:127.0.0.1","ua":"test","cache":0,"in":5,"out":2,"dn":0,"da":0,"pms":1.0,"dms":2.0,"prms":0.0,"ms":3.0,"pps":5000.0,"tps":1000.0,"ttft":1.0,"audio_s":0.0,"ses":"s1","pri":0,"tag":""})" << '\n';
    }
    History h;
    h.set_dir(dir);
    h.request_done("qwen27b", json::parse(R"({"rid":"c2","t0":1200,"t1":1300,"model":"qwen27b:ad","lora":"qwen27b:ad"})"));
    const json p = json::parse(h.requests_body("qwen27b"));
    const int i_lora = key_index(p["keys"], "lora");
    const int i_body = key_index(p["keys"], "body");
    REQUIRE(i_lora >= 0 && i_body >= 0);
    REQUIRE_EQ((int)p["rows"].size(), 2);
    CHECK(p["rows"][0][i_lora].is_null());
    CHECK(p["rows"][0][i_body].is_null());
    CHECK_EQ(p["rows"][1][i_lora].get<std::string>(), "qwen27b:ad");
    remove_dir(dir);
}

RAD_TEST_MAIN()
