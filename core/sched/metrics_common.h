/* metrics_common.h -- pass-through scheduler metrics shared by rad::SchedMetrics (core/sched/metrics.h)
 * and rad::server::SchedMetrics (core/server/iface.h).
 *
 * Pure POD with no engine or scheduler dependencies, so core/server/iface.h can inherit it without
 * pulling core/sched/ into the HTTP layer. bridge_metrics() (core/server/adapters.h) copies this
 * base in one assignment.
 */
#pragma once

#include "rad_core.h"

#include <cstdint>

namespace rad {

struct SchedMetricsCommon {
    /* Instantaneous running count. */
    int64_t running = 0;

    /* Cumulative counters. Monotonic, so a scraper can rate() them. */
    int64_t preemptions = 0;
    /* --preempt-wait-ms fallback: waits that ended by evicting cache blocks and forcing a running
     * victim, not just by the pool freeing itself. */
    int64_t preempt_forced = 0;
    /* --admit-kv-reserve: requests admission held at least once for KV room. */
    int64_t admit_kv_held = 0;
    /* --admit-claimant: claimants first marked (a big waiter crossed its hold window), claimants
     * admitted, and fillers refused by the capacity line-jump gate. */
    int64_t claimants_total = 0;
    int64_t claimant_admitted = 0;
    int64_t claimant_gate_blocked = 0;
    /* --flex-wait-ms (local): running requests held in place because their KV growth waited on
     * the fleet (one count per wait), waits that ran out and fell back on preemption, the
     * milliseconds held in waits that ended with the growth, and requests held now (a gauge). */
    int64_t flex_waits = 0;
    int64_t flex_wait_timeouts = 0;
    int64_t flex_wait_ms = 0;
    int64_t flex_waiting = 0;
    /* (local) Re-admissions after a preemption, the tokens those requests had computed when
     * preempted, how many of them the prefix cache gave back, and how many were computed again. */
    int64_t preempt_resumes = 0;
    int64_t preempt_resume_tokens = 0;
    int64_t preempt_resume_cached = 0;
    int64_t preempt_recomputed = 0;
    /* --sched-policy throughput, as of the last step: waiting requests aged (past
     * --sched-max-wait-ms, or an overdue preempted prefill), and how long the longest-waiting
     * request has waited (its arrival or its last preemption), in ms. */
    int64_t aged_waiting = 0;
    int64_t oldest_wait_ms = 0;
    int64_t steps = 0;

    /* Steps by shape. `steps_mixed` counts steps carrying both a prefill chunk and decode rows.
     * `decode_rows_unspeculated` counts every decode row that took no draft, for any reason
     * (depth 0, a request that may not speculate, a drafter with nothing to propose). */
    int64_t steps_prefill = 0;
    int64_t steps_mixed = 0;
    int64_t steps_decode = 0;
    /* --prefill-interleave: decode-only steps the hold inserted, issued ahead or not; each kept a
     * ready chunk out. */
    int64_t steps_held = 0;
    /* Brilliance: --chunk-slices: chunk groups started, and the layer-sliced sub-steps they issued
     * (a group of m contributes m, its first included). */
    int64_t steps_sliced = 0;
    int64_t substeps = 0;
    int64_t decode_rows_unspeculated = 0;
    /* Steps whose forward pass was enqueued behind the previous step before it committed
     * (Scheduler::step_next). Every other step leaves the card idle during the host's commit and
     * staging. */
    int64_t steps_ahead = 0;
    /* Prefill chunks capped to leave room for other work in the same step, by the fixed busy
     * policy or the adaptive mixed-step target. */
    int64_t prefill_chunks_capped = 0;
    /* --mixed-step-target-ms: mixed steps observed, those over their target, and the current
     * seeded or learned aggregate prefill-row cap (0 when the policy is disabled). */
    int64_t mixed_step_target_steps = 0;
    int64_t mixed_step_target_misses = 0;
    int64_t mixed_step_target_prefill_cap = 0;

    /* Runtime LoRA, by slot index (the names ride the same index: rad::Engine::lora_names()).
     * What has completed under each slot, and what runs there now. The scheduler counts rows;
     * a slot with no adapter is all-zero. */
    static const int MAX_LORA_SLOTS = 16;
    struct LoraCount {
        int64_t requests = 0;       /* closed Finished */
        int64_t prompt_tokens = 0;  /* summed over those */
        int64_t output_tokens = 0;
        int64_t running = 0;        /* instantaneous: rows on the card right now */
    };
    LoraCount loras[MAX_LORA_SLOTS] = {};

    /* Cumulative nanoseconds spent inside steps, total and for decode steps only. */
    int64_t step_ns = 0;
    int64_t step_ns_decode = 0;

    /* The single-sequence decode floor and the most recent window, nanoseconds (DecodeFloor). */
    int64_t step_ns_decode_best = 0;
    int64_t step_ns_decode_recent = 0;

    /* The encoder (engine_mm.cpp): items and patches encoded and the nanoseconds the passes took,
     * cumulative, and the items waiting for it or being encoded now. */
    int64_t encode_items = 0;
    int64_t encode_patches = 0;
    int64_t encode_ns = 0;
    int64_t encode_pending = 0;

    /* The step under way: its phase (RAD_PHASE_*, -1 when none) and how long it has run. */
    int     step_open_phase = -1;
    int64_t step_open_ns = 0;

    /* KV streaming: the rings' depth over every streamed group, and the resolve's cumulative misses
     * and bytes copied in from the host mirrors. Zero when nothing streams. */
    int64_t kv_resident_blocks = 0;
    int64_t kv_stream_misses = 0;
    int64_t kv_stream_bytes_in = 0;
    /* (local) Flex growth: the shortfall peak (the growth buffer), the tokens still lent to the
     * fleet (the unbacked part of the carve), and the fleet's grants and refusals so far. Shared
     * base so both rad and server SchedMetrics inherit it and bridge_metrics copies it via the
     * SchedMetricsCommon static_cast (v0.4.0 relocated the neighbouring kv_stream fields here). */
    int64_t kv_short_peak_blocks = 0;
    int64_t kv_loan_tokens = 0;
    int64_t flex_grow_granted = 0;
    int64_t flex_grow_refused_zero_room = 0;
    int64_t flex_grow_refused_short_room = 0;

    /* Prefix caching (§7.3). */
    int64_t attn_cached_tokens = 0;
    int64_t linear_cached_tokens = 0;
    int64_t prefix_evictions = 0;
    int64_t prefix_ckpt_evictions = 0;
    int64_t prefix_ckpt_retired = 0, prefix_ckpt_lru = 0, prefix_ckpt_refused = 0;
    int64_t prefix_expired = 0, prefix_ckpt_expired = 0;   /* --prefix-cache-ttl */
    int64_t prefix_released = 0, prefix_ckpt_released = 0; /* DELETE /sessions */
    int64_t hit_cut_no_snapshot = 0, hit_cut_window = 0, hit_cut_adopt = 0;
    int64_t hit_cut_resumed_below = 0;
    int64_t hit_cut_tokens = 0;
    int64_t prefix_restore_cuts = 0;
    /* (local) Admissions that restore linear state from a checkpoint (ckpt_src >= 0 when the
     * admission succeeds), and of those, the ones whose checkpoint was not the deepest of its
     * session chain at lookup time (CacheHit::ckpt_non_tip). Counted once per admission with the
     * hit accounting, not per lookup, so a refused-and-retried admission counts once. */
    int64_t ckpt_restores = 0;
    int64_t ckpt_restores_non_tip = 0;
    /* Tokens of KV given up, by DropFrom and DropWhy (radiance:kv_dropped_tokens_total), and
     * tokens a running sequence lost to preemption by recompute (what it published stays). */
    int64_t kv_dropped[kDropFroms][kDropWhys] = {};
    int64_t preempted_tokens = 0;
    /* Entries PrefixCache::sweep_dead gave up: cached KV nothing could hit. */
    int64_t prefix_ckpt_dead = 0;
    int64_t checkpoints_written = 0;

    /* Exact cumulative token counts. */
    int64_t prefill_tokens = 0;
    int64_t decode_tokens = 0;

    /* Speculation (§10). */
    /* Brilliance: the deepest chain the latest step with a drafting row allowed
     * (Scheduler::serial_begin's rounds, after every cut: the head's depth and --draft-depth-max);
     * 0 before the first such step, and under a block drafter, which never begins a serial chain. */
    int     draft_ceiling = 0;
    int64_t draft_tokens = 0;
    int64_t draft_accepted = 0;
    int64_t draft_refills = 0;
    int64_t draft_refill_tokens = 0;
    int64_t window_seed_failures = 0;
    int64_t draft_window_stale_ckpts = 0;
    int64_t draft_gated_steps = 0;
    int64_t draft_acc_gated_steps = 0;
    int64_t draft_reach_declined_steps = 0;
    int64_t draft_spec_off_seqs = 0;

    /* Per draft position: verifies reaching j and verifies accepting j. */
    enum { RAD_METRICS_MAX_SPEC = 64 };
    int     draft_depth_seen = 0;
    int64_t draft_pos_reached [RAD_METRICS_MAX_SPEC] = {};
    int64_t draft_pos_accepted[RAD_METRICS_MAX_SPEC] = {};

    /* Adaptive window (--draft-window adaptive). */
    bool    draft_adaptive = false;
    int64_t draft_verify_depth[RAD_METRICS_MAX_SPEC + 1] = {};

    /* Prompt lookup verify gate (sched/lookup.h). */
    int64_t lookup_proposals = 0;
    int64_t lookup_held = 0;
    int64_t lookup_held_drafts = 0;
    int64_t lookup_held_hits = 0;

    /* Depth 0 and hybrid (draft.h, scheduler.h). */
    int64_t draft_zero_cycles = 0;
    int64_t draft_probe_cycles = 0;
    int64_t draft_zero_moves = 0;
    int64_t hybrid_lookup = 0;
    int64_t hybrid_head = 0;
    int64_t hybrid_unahead = 0;

    /* --draft-suffix (suffix.h). A decode step not issued ahead because the sequence was in a
     * recurring pattern is counted in ahead_refused_suffix_hot (Brilliance). */
    int64_t suffix_steps = 0;
    int64_t suffix_rows = 0;
    int64_t suffix_accepted = 0;

    /* Brilliance: why Scheduler::step_next_locked did not issue the next step ahead of the commit
     * (S-07): one counter per reason, and only the first check that refuses counts. With
     * steps_ahead they are every step_next the engine made once a step was in flight, so /stats can
     * say where the gap between the engine's steps and engine_steps_ahead_total goes. A staging
     * failure is not a reason: it is a failure, not a policy. Reported by /stats, with steps_ahead,
     * as `steps_ahead_refused`. */
    int64_t ahead_refused_waiting = 0;     /* the queue head cannot be admitted here (a wait, a
                                            * card, a slot, an encode owed), or a row of the step
                                            * is no longer a running sequence */
    int64_t ahead_refused_held = 0;        /* --prefill-interleave or --mixed-step-target left the
                                            * step to step(), or the shares held a chunk back */
    int64_t ahead_refused_mid_prompt = 0;  /* a second chunk wants the step, or the next step would
                                            * carry a prefill row with no decode row beside it */
    int64_t ahead_refused_grammar = 0;     /* a grammar that cannot rewind decides at the commit */
    int64_t ahead_refused_suffix_hot = 0;  /* --draft-suffix: the history ended in a recurring
                                            * pattern (upstream's suffix_held_ahead) */
    int64_t ahead_refused_ends_every = 0;  /* the step in flight likely ends every request it
                                            * carries, or brings a scored row to its last token */
    int64_t ahead_refused_kv = 0;          /* the context limit, the KV pool, or a snapshot the
                                            * store dropped */
};

}  /* namespace rad */
