/* fleet/policy.h -- which cards a model loads on and who leaves to make room (docs/MULTIMODEL.md
 * §8.3, §8.4). Pure arithmetic on a snapshot, so the rules are tested without a card.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace rad::fleet {

/* A card as the fleet sees it now: the bytes a model may still claim on it (the driver's free
 * reading less the headroom). */
struct CardRoom {
    int     card = 0;
    int64_t free = 0;
};

/* A loaded model as a candidate to leave. */
struct Resident {
    size_t           id = 0;
    std::vector<int> cards;
    int64_t          charge = 0;    /* bytes it gives back on each of its cards when it leaves */
    int              priority = 0;
    bool             pin = false;   /* never leaves */
    bool             keep = false;  /* may not leave for this load (a member of its together group) */
    bool             busy = false;  /* requests in flight or waiting */
    double           idle_s = 0;    /* since its last request */
    double           restore_s = 1; /* how long it takes to come back */
    /* Parked already: it holds little VRAM and loses its host copy if it leaves, so it is the
     * last candidate whatever its priority. */
    bool             parked = false;
    /* Bytes it gives back on each of `cards`, when they differ (a together group leaving as one,
     * whose members sit on different cards); empty takes `charge` on every card. */
    std::vector<int64_t> charges;
    /* The models that leave with it (a together group): Resident::id of each, `id` included.
     * Empty means `id` alone. */
    std::vector<size_t>  members;

    int64_t gives(int card) const;
};

struct RoomPlan {
    std::vector<int>    cards;      /* the model's cards, ascending; rank i on cards[i] */
    std::vector<size_t> victims;    /* Resident::id of every model that leaves, in eviction order;
                                     * a unit's members follow one another */
    int64_t             displaced = 0;   /* bytes the victims held, summed over their cards */
};

/* The order models leave in: resident models before parked ones; then lower priority first; at
 * equal priority idle before busy; then the one that comes back cheapest relative to how long it
 * has been idle (idle_s / restore_s, highest first); then the lower id. True when `a` leaves
 * before `b`. */
bool leaves_before(const Resident& a, const Resident& b);

/* Cards for a model of `tp` ranks that needs `need` bytes on each, and the models that leave so it
 * fits. Candidates to leave are the residents that are neither pinned nor kept, at the model's
 * `priority` or lower; `forced` leave whatever happens (the other members of an exclusive group).
 * Among the card sets that can be made to fit, the one displacing the fewest bytes wins, then the
 * one whose cards keep the fewest other models (models spread before they share a card), then the
 * one with most cards in `prefer` (where the model was before), then the lowest cards. With
 * `fixed` set only that card set is considered. A card named in `need_on` needs that many bytes
 * instead of `need`: a parked model's ranks can each have a different part still on their cards.
 * A forced member that is pinned stays, and so does one that is kept, unless `requester_preempts`
 * and its priority is below `priority` (local: a `preempts` model sends a held partner away).
 *
 * True with *out filled, or false with *why naming what is in the way. */
bool plan_room(const std::vector<CardRoom>& cards, const std::vector<Resident>& residents, int tp,
               int64_t need, int priority, const std::vector<size_t>& forced,
               const std::vector<int>& prefer, const std::vector<int>* fixed, RoomPlan* out,
               std::string* why, const std::map<int, int64_t>* need_on = nullptr,
               bool requester_preempts = false);

/* (local) Flex bytes a staying resident can release on its cards without leaving. */
struct FlexOffer {
    size_t           id = 0;
    std::vector<int> cards;
    int64_t          bytes = 0;
};

/* (local) Project card free room after staying residents (not in `forced`, and pinned, kept, or
 * higher priority than `priority`) release their flex offers. */
std::vector<CardRoom> rooms_with_staying_flex(const std::vector<CardRoom>& cards,
                                              const std::vector<Resident>& residents,
                                              const std::vector<size_t>& forced,
                                              int priority,
                                              const std::vector<FlexOffer>& offers);

/* (local) The units of a together group leave as one (docs/MULTIMODEL.md §8.5): the residents at
 * `at` (indices into *v, ascending, two or more) are taken out of *v and one Resident that stands
 * for all of them goes at the end. It has the first one's id, every member's bytes on each card,
 * the highest priority, and it is pinned, kept or busy when any member is; parked only when every
 * member is. */
void merge_together(std::vector<Resident>* v, const std::vector<size_t>& at);

/* (local) What Fleet::swap_held decides from, as plain values. The victim is the model that may
 * have to leave; the waiter is the model that waits for its cards (none: `has_waiter` false). */
struct HoldInput {
    bool     eligible = false;    /* resident, loaded, not parked and not pinned or held by an admin load */
    bool     background = false;  /* a background job runs (a video): it cannot park mid-way */
    bool     busy = false;        /* requests open or queued */
    bool     quantum = false;     /* busy, and inside its quantum since it came on */
    bool     victim_preempts = false;
    int      victim_priority = 0;
    bool     has_waiter = false;
    bool     waiter_preempts = false;
    int      waiter_priority = 0;
    int64_t  swap_hold_ms = 0;
    int64_t  idle_grace_ms = 0;
    uint64_t now_ns = 0;
    uint64_t last_used_ns = 0;    /* the end of its last request; 0 none */
    uint64_t wait_since_ns = 0;   /* the start of the waiter's wait; 0 not started */
};

/* (local) Whether the victim keeps its cards against the waiter, in this order: a background job
 * holds; a busy `preempts` victim holds with no time bound against a waiter of its priority or
 * lower (or no waiter); a `preempts` waiter of higher priority passes every hold below; an idle
 * `preempts` victim holds for its idle-grace whatever the waiter's wait; then the quantum; then
 * swap-hold and idle-grace, bounded by the waiter's wait. */
bool swap_hold_decision(const HoldInput& h);

/* The claim a model gets in a fleet of several (§6.3): its need plus what its flex floor asks for,
 * never above what it can use. `kv_min_tokens` and `experts_min_mib` are the YAML flex floors
 * (-1 unset). The cache's cost of T tokens is kv_fixed + (kv_ceiling - kv_fixed) * T / max_tokens. */
int64_t flex_claim(int64_t need, int64_t want, int64_t kv_fixed, int64_t kv_ceiling,
                   int64_t kv_one, int64_t max_tokens, int64_t experts, int64_t expert_floor,
                   int64_t kv_min_tokens, int64_t experts_min_mib);

/* Wait-settle state machine after Engine::flex_release() unbacks VRAM (docs/MULTIMODEL.md §6).
 * Pure arithmetic on timestamps (ms) and per-card room/free snapshots, so it can be unit-tested
 * deterministically without a card or sleeps. */
struct FlexWaitCard {
    int64_t need = 0;     /* bytes the loading model needs on this card */
    int64_t before = 0;   /* free_on(card) immediately before flex_release */
};

struct FlexWaitSample {
    int64_t room = 0;     /* current room_on(card) */
    int64_t free = 0;     /* current free_on(card) */
};

class FlexWait {
public:
    static constexpr int64_t kProgressMinBytes = (int64_t)2 << 20;  /* 2 MiB: one VMem granule */
    static constexpr int64_t kPost90QuietMs    = 200;
    static constexpr int64_t kStallMs          = 1000;
    static constexpr int64_t kSoftCapMs        = 2000;
    static constexpr int64_t kHardCapMs        = 4000;
    static constexpr int64_t kRisingGraceMs    = 500;

    FlexWait(std::vector<FlexWaitCard> cards, int64_t got, int64_t start_ms);

    /* Feed a snapshot at `now_ms` (same card order as constructor). Returns true when waiting
     * should stop: every card reached its goal, settled past 90% of `got`, stalled, or timed out. */
    bool done(int64_t now_ms, const std::vector<FlexWaitSample>& samples);

private:
    std::vector<FlexWaitCard> cards_;
    std::vector<int64_t>      best_gain_;
    int64_t                   got_ = 0;
    int64_t                   start_ms_ = 0;
    int64_t                   last_progress_ms_ = 0;
};

}  // namespace rad::fleet
