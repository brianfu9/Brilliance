/* fleet/policy.cpp -- card choice and eviction order (policy.h). */
#include "fleet/policy.h"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

namespace rad::fleet {

int64_t Resident::gives(int card) const {
    for (size_t i = 0; i < cards.size(); ++i)
        if (cards[i] == card) return i < charges.size() ? charges[i] : charge;
    return 0;
}

bool leaves_before(const Resident& a, const Resident& b) {
    if (a.parked != b.parked) return !a.parked;
    if (a.priority != b.priority) return a.priority < b.priority;
    if (a.busy != b.busy) return !a.busy;
    const double sa = a.idle_s / std::max(a.restore_s, 0.05);
    const double sb = b.idle_s / std::max(b.restore_s, 0.05);
    if (sa != sb) return sa > sb;
    return a.id < b.id;
}

namespace {

/* Every ascending subset of `n` indices of size k, in lexicographic order. */
void subsets(int n, int k, std::vector<std::vector<int>>* out) {
    if (k > n || k <= 0) return;
    std::vector<int> pick(k);
    for (int i = 0; i < k; ++i) pick[i] = i;
    for (;;) {
        out->push_back(pick);
        int i = k - 1;
        while (i >= 0 && pick[i] == n - k + i) --i;
        if (i < 0) return;
        ++pick[i];
        for (int j = i + 1; j < k; ++j) pick[j] = pick[j - 1] + 1;
    }
}

bool on(const Resident& r, int card) {
    return std::find(r.cards.begin(), r.cards.end(), card) != r.cards.end();
}

}  // namespace

bool plan_room(const std::vector<CardRoom>& cards, const std::vector<Resident>& residents, int tp,
               int64_t need, int priority, const std::vector<size_t>& forced,
               const std::vector<int>& prefer, const std::vector<int>* fixed, RoomPlan* out,
               std::string* why, const std::map<int, int64_t>* need_on, bool requester_preempts) {
    auto need_of = [&](int card) {
        if (need_on)
            if (const auto it = need_on->find(card); it != need_on->end()) return it->second;
        return need;
    };
    if (tp <= 0 || tp > (int)cards.size()) {
        *why = "it needs " + std::to_string(tp) + " cards and " + std::to_string(cards.size()) +
               " are available";
        return false;
    }
    std::vector<const Resident*> order;
    for (const Resident& r : residents)
        if (!r.pin && !r.keep && r.priority <= priority) order.push_back(&r);
    std::sort(order.begin(), order.end(),
              [](const Resident* a, const Resident* b) { return leaves_before(*a, *b); });
    /* A together group is one resident, so it is forced when any of its members is. */
    auto is_forced = [&](const Resident& r) {
        auto named = [&](size_t id) {
            return std::find(forced.begin(), forced.end(), id) != forced.end();
        };
        return r.members.empty() ? named(r.id)
                                 : std::any_of(r.members.begin(), r.members.end(), named);
    };

    std::vector<std::vector<int>> sets;
    if (fixed) {
        std::vector<int> idx;
        for (int c : *fixed)
            for (size_t i = 0; i < cards.size(); ++i)
                if (cards[i].card == c) idx.push_back((int)i);
        if ((int)idx.size() != tp) {
            *why = "its cards are not all available";
            return false;
        }
        std::sort(idx.begin(), idx.end());
        sets.push_back(idx);
    } else {
        subsets((int)cards.size(), tp, &sets);
    }

    /* (local) An exclusive-group partner leaves for this load whatever its priority, but not while
     * it is held: `keep` (a quantum, swap-hold or idle grace, Fleet::swap_held) and `pin` bind it as
     * they bind a model that may leave by choice. The caller waits and asks again. A `preempts`
     * requester takes a kept partner of lower priority all the same (Fleet::swap_held lets it pass
     * first; this is the safety net); a pinned one never. */
    for (const Resident& r : residents)
        if (is_forced(r) && (r.pin || (r.keep && !(requester_preempts && r.priority < priority)))) {
            *why = "a model of its exclusive group is " + std::string(r.pin ? "pinned" : "at work (swap-hold)");
            return false;
        }

    bool found = false;
    std::tuple<int64_t, int, int, size_t> best{};
    int64_t short_best = INT64_MAX;
    for (size_t si = 0; si < sets.size(); ++si) {
        const std::vector<int>& set = sets[si];
        std::map<int, int64_t> room;
        for (int i : set) room[cards[(size_t)i].card] = cards[(size_t)i].free;
        std::vector<const Resident*> gone;
        auto take = [&](const Resident* r) {
            gone.push_back(r);
            for (int c : r->cards)
                if (room.count(c)) room[c] += r->gives(c);
        };
        for (const Resident& r : residents)
            if (is_forced(r)) take(&r);
        auto shortfall = [&] {
            int64_t s = 0;
            for (auto& [c, f] : room) s += std::max<int64_t>(need_of(c) - f, 0);
            return s;
        };
        for (const Resident* r : order) {
            if (shortfall() == 0) break;
            if (std::find(gone.begin(), gone.end(), r) != gone.end()) continue;
            bool helps = false;
            for (int c : r->cards)
                if (room.count(c) && room[c] < need_of(c)) helps = true;
            if (helps) take(r);
        }
        const int64_t sf = shortfall();
        if (sf > 0) {
            short_best = std::min(short_best, sf);
            continue;
        }
        int64_t displaced = 0;
        for (const Resident* r : gone)
            for (int c : r->cards) displaced += r->gives(c);
        int not_preferred = 0;
        for (int i : set)
            if (std::find(prefer.begin(), prefer.end(), cards[(size_t)i].card) == prefer.end())
                ++not_preferred;
        /* Models that stay on the set's cards: fewer is better, so models spread over the cards
         * before they share one and each computes on a card of its own while it can. */
        int crowd = 0;
        for (const Resident& r : residents) {
            if (std::find(gone.begin(), gone.end(), &r) != gone.end()) continue;
            for (int i : set)
                if (on(r, cards[(size_t)i].card)) ++crowd;
        }
        const auto key = std::make_tuple(displaced, crowd, not_preferred, si);
        if (found && !(key < best)) continue;
        found = true;
        best = key;
        out->cards.clear();
        for (int i : set) out->cards.push_back(cards[(size_t)i].card);
        out->victims.clear();
        for (const Resident* r : gone) {
            if (r->members.empty()) out->victims.push_back(r->id);
            for (size_t m : r->members) out->victims.push_back(m);
        }
        out->displaced = displaced;
    }
    if (found) return true;

    /* Name what stays in the way: every resident that may not leave for this one. */
    std::string blocking;
    for (const Resident& r : residents)
        if (r.pin || r.keep || r.priority > priority)
            blocking += (blocking.empty() ? "" : ", ") + std::to_string(r.id);
    *why = "short by " + std::to_string(short_best == INT64_MAX ? need : short_best) +
           " bytes even after every model allowed to leave has left";
    if (!blocking.empty()) *why += "; staying: #" + blocking;
    return false;
}

std::vector<CardRoom> rooms_with_staying_flex(const std::vector<CardRoom>& cards,
                                              const std::vector<Resident>& residents,
                                              const std::vector<size_t>& forced,
                                              int priority,
                                              const std::vector<FlexOffer>& offers) {
    std::vector<CardRoom> out = cards;
    auto named = [&](size_t id) {
        return std::find(forced.begin(), forced.end(), id) != forced.end();
    };
    auto is_forced = [&](const Resident& r) {
        return r.members.empty() ? named(r.id)
                                 : std::any_of(r.members.begin(), r.members.end(), named);
    };
    std::set<size_t> staying;
    for (const Resident& r : residents) {
        if (is_forced(r)) continue;
        if (!(r.pin || r.keep || r.priority > priority)) continue;
        if (r.members.empty()) {
            staying.insert(r.id);
        } else {
            for (size_t id : r.members) staying.insert(id);
        }
    }
    for (const FlexOffer& o : offers) {
        if (o.bytes <= 0 || !staying.count(o.id)) continue;
        for (int c : o.cards) {
            for (CardRoom& cr : out) {
                if (cr.card == c) {
                    cr.free += o.bytes;
                    break;
                }
            }
        }
    }
    return out;
}

void merge_together(std::vector<Resident>* v, const std::vector<size_t>& at) {
    if (at.size() < 2) return;
    Resident u = (*v)[at[0]];
    u.members.clear();
    u.charges.clear();
    u.cards.clear();
    std::map<int, int64_t> per;
    for (size_t i : at) {
        const Resident& r = (*v)[i];
        if (r.members.empty()) u.members.push_back(r.id);
        u.members.insert(u.members.end(), r.members.begin(), r.members.end());
        for (int c : r.cards) per[c] += r.gives(c);
        u.priority = std::max(u.priority, r.priority);
        u.pin = u.pin || r.pin;
        u.keep = u.keep || r.keep;   /* (local) one held member holds the unit */
        u.busy = u.busy || r.busy;
        u.parked = u.parked && r.parked;
        u.idle_s = std::min(u.idle_s, r.idle_s);
        if (i != at[0]) u.restore_s += r.restore_s;
    }
    for (auto& [c, b] : per) { u.cards.push_back(c); u.charges.push_back(b); }
    for (size_t k = at.size(); k-- > 0;) v->erase(v->begin() + (long)at[k]);
    v->push_back(u);
}

bool swap_hold_decision(const HoldInput& h) {
    if (!h.eligible) return false;
    if (h.background) return true;
    /* (local) A `preempts` model at work loses its work if it leaves: no time bound. Two of equal
     * priority do not send each other away. */
    if (h.busy && h.victim_preempts && (!h.has_waiter || h.victim_priority >= h.waiter_priority))
        return true;
    /* (local) A `preempts` waiter of higher priority passes the quantum, swap-hold and idle-grace. */
    if (h.has_waiter && h.waiter_preempts && h.waiter_priority > h.victim_priority) return false;
    /* (local) An idle `preempts` model keeps its cards for its idle-grace whatever the wait, so
     * back-to-back jobs do not reload it. */
    if (!h.busy && h.victim_preempts && h.idle_grace_ms > 0 && h.last_used_ns &&
        h.now_ns > h.last_used_ns && h.now_ns - h.last_used_ns < (uint64_t)h.idle_grace_ms * 1000000ull)
        return true;
    if (h.quantum) return true;
    if (h.swap_hold_ms <= 0 || !h.has_waiter) return false;
    if (!h.busy) {
        /* (local) idle-grace: between two requests of one session a model has none open. It keeps its
         * cards this long after its last request ended, inside the same swap-hold bound, so a swap
         * does not fall in the gap and cost a reload for every turn. */
        if (h.idle_grace_ms <= 0 || !h.last_used_ns || h.now_ns <= h.last_used_ns ||
            h.now_ns - h.last_used_ns >= (uint64_t)h.idle_grace_ms * 1000000ull)
            return false;
    }
    /* A demand that has not started its wait (a warm-up, a plan before the wait) holds for the full time. */
    const uint64_t since = h.wait_since_ns;
    return since == 0 || since > h.now_ns || (h.now_ns - since) / 1000000ull < (uint64_t)h.swap_hold_ms;
}

int64_t flex_claim(int64_t need, int64_t want, int64_t kv_fixed, int64_t kv_ceiling,
                   int64_t kv_one, int64_t max_tokens, int64_t experts, int64_t expert_floor,
                   int64_t kv_min_tokens, int64_t experts_min_mib) {
    int64_t claim = need;
    if (kv_min_tokens > 0 && max_tokens > 0 && kv_ceiling > kv_fixed) {
        const int64_t t = std::min(kv_min_tokens, max_tokens);
        const int64_t kv = kv_fixed + (int64_t)((double)(kv_ceiling - kv_fixed) * (double)t /
                                                (double)max_tokens);
        claim += std::max<int64_t>(kv - kv_one, 0);
    }
    if (experts_min_mib > 0 && experts > expert_floor) {
        const int64_t e = std::min(experts_min_mib * ((int64_t)1 << 20), experts);
        claim += std::max<int64_t>(e - expert_floor, 0);
    }
    return std::max(need, std::min(claim, want));
}

FlexWait::FlexWait(std::vector<FlexWaitCard> cards, int64_t got, int64_t start_ms)
    : cards_(std::move(cards)), best_gain_(cards_.size(), 0), got_(got),
      start_ms_(start_ms), last_progress_ms_(start_ms) {}

bool FlexWait::done(int64_t now_ms, const std::vector<FlexWaitSample>& samples) {
    if (got_ <= 0 || cards_.empty() || samples.size() != cards_.size()) return true;
    const int64_t ninety = got_ * 9 / 10;
    bool all_met = true;
    bool all_ninety = true;
    bool progressed = false;
    for (size_t i = 0; i < cards_.size(); ++i) {
        const int64_t gain = samples[i].free - cards_[i].before;
        if (gain >= best_gain_[i] + kProgressMinBytes) {
            best_gain_[i] = gain;
            progressed = true;
        }
        const bool card_met = samples[i].room >= cards_[i].need || gain >= got_;
        const bool card_90  = samples[i].room >= cards_[i].need || gain >= ninety;
        if (!card_met) all_met = false;
        if (!card_90)  all_ninety = false;
    }
    if (progressed) last_progress_ms_ = now_ms;
    if (all_met) return true;
    const int64_t elapsed = now_ms - start_ms_;
    const int64_t quiet   = now_ms - last_progress_ms_;
    if (all_ninety && quiet >= kPost90QuietMs) return true;
    if (quiet >= kStallMs) return true;
    if (elapsed >= kHardCapMs) return true;
    if (elapsed >= kSoftCapMs && quiet >= kRisingGraceMs) return true;
    return false;
}

}  // namespace rad::fleet
