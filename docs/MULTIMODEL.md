# Multi-Model Serving (Fleet)

Radiance serves multiple models from one process behind one port (`radiance --config radiance.yaml`). Models are loaded on demand, parked or unloaded when cards are needed by another model, and isolated so a fault in one model does not kill the server.

---

## Architecture

- **One front, one engine per resident model:** The HTTP front accepts requests, routes them by `model` (or its `aliases`, or a pool's virtual id), and hands them to the model's `Engine`.
- **Card ledger (fixed vs. flex memory):**
  - *Fixed* memory is a model's weights, activations and minimum KV floor.
  - *Flex* memory is extra KV cache beyond the floor; the fleet shrinks flex pools before evicting another resident model, allowing multiple smaller models to share a card simultaneously.
- **Parking & eviction:** When a requested model needs VRAM held by an idle model, the fleet either **parks** the idle model (moving weights to host RAM or `memory.disk-tier` for fast restore) or **unloads** it.
- **Fault isolation:** If a worker faults during load or serving, it is marked failed and unloaded while other models continue serving.
- **Hot reload:** Send `SIGHUP` or `POST /admin/reload` to re-read `radiance.yaml` (adding/removing models and updating fleet parameters without restarting the front).

---

## Configuration (`radiance.yaml`)

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY

cards: all                # or [0, 1]

memory:
  gpu-headroom-mib: 96
  host-mib: 49152
  disk-tier: /var/lib/radiance/tier
  queue-reserve: 8        # keep >= 8 on fleets that park models

scheduler:
  load-timeout: 300s
  drain-timeout: 30s
  swap-hold: 60s          # keep a busy model resident at least 60s before swapping
  max-in-flight: 32       # global concurrent request cap (1..4096; omit for unlimited)
  warm-up: true

defaults:
  kv-cache-dtype: i8
  ttl: 15m                # unload/park after 15m idle

models:
  qwen-27b:
    model: /models/qwen3.8-27b-iq8r-dflash.rad
    aliases: ["default", "chat"]
    tp: 2
    priority: 10
    pin: false            # true = never evict
    park: ram             # ram | disk | unload
    flex: true            # allow KV pool to flex when sharing cards
    max-num-seqs: 16
    max-model-len: 131072

  minicpm:
    model: /models/minicpm5-2b-iq8r.rad
    tp: 1
    cards: [0]            # restrict to specific card(s)
    pin: true

  summarize:                   # not a model: a virtual id that routes to pool
    pool: [qwen-27b, minicpm]  # prefers warm member, else in order
    aliases: [assist]

groups:
  pair:
    together: [qwen-27b, minicpm]     # load and park together
  heavy:
    exclusive: [qwen-27b, video-gen]  # never resident at the same time
```

### Key Fleet Features

- **Virtual Pool IDs (`pool:`):** A `models:` entry that lists `pool: [id, id]` and names no `model:` file is a virtual id: a request naming it rides whichever member is resident — joining a load in flight, or loading the list's first member when none is — so a consumer that does not care which member answers never starts a swap. Members keep their own names; the scheduler never loads or parks the virtual id.
- **Swap Hold (`scheduler.swap-hold`):** Prevents thrashing under mixed traffic by holding a model resident for at least `swap-hold` after serving a request before evicting it for another model.
  - **(local) Exclusive groups & `scheduler.idle-grace`:** `swap-hold` binds an exclusive-group partner too: the group still sends the partner away, but only once it has no work or the hold has run out (`plan_room` refuses a forced victim that is `keep` or `pin`, and the waiter waits as for any model inside its quantum). `scheduler.idle-grace` extends the hold into the gaps of a session: a model keeps its cards that long after its last request ended (inside `swap-hold`), so a swap does not fall between two turns and cost a reload for each. Both are off at `0`.
  - **(local) Background jobs & `preempts` (`scheduler.preempt-drain`):** A model with a background job (a video) holds like a pinned model. Setting `preempts: true` on a model lets it outrank a held exclusive partner of lower priority (draining the partner for `scheduler.preempt-drain`, or `drain-timeout` when `0`), while keeping its own cards with no time bound while busy against equal or lower priority waiters (and for `idle-grace` when idle).
- **Live Concurrency Caps (`max-in-flight`):** Set globally under `scheduler.max-in-flight` (`1..4096`; omit for unlimited), or updated live at runtime via `POST /admin/max-in-flight` (global; `0` clears the cap) and `POST /admin/models/:name/max-in-flight` (per-model).
- **Two Models on One Card:** Possible whenever the sum of fixed footprints fits in VRAM (`gpu-headroom-mib` respected) and `flex: true` is enabled so KV pools share the remaining card memory.

---

## Fleet Admin API

All fleet admin endpoints require loopback access or a valid API key. The per-model commands name real models — a virtual id is refused with its member list:

| Method & Path | Action |
|---|---|
| `GET /admin/fleet` | Inspect fleet state, resident/parked models, card ledger and queue depths |
| `POST /admin/reload` | Hot-reload `radiance.yaml` (same as `SIGHUP`) |
| `POST /admin/max-in-flight` | Set live global concurrency cap (`{"max_in_flight": N}`, `0` clears) |
| `POST /admin/prefix-cache/save` | Dump resident prefix cache and checkpoints to disk on demand |
| `POST /admin/models/:name/load` | Explicitly load a model |
| `POST /admin/models/:name/park` | Park a resident model |
| `POST /admin/models/:name/unload` | Unload a model and free its resources |
| `POST /admin/models/:name/pin` | Pin a model so the scheduler never evicts it |
| `POST /admin/models/:name/unpin` | Remove pin |
| `POST /admin/models/:name/max-in-flight` | Set live concurrency cap (`{"max_in_flight": N}`) |

**(local) Admin refusal (`?force=1`):** Routes that send a model away (`/admin/models/:name/{unload,park,off}`, `/admin/pause`, `/unload`, `/api/models/unload[/:name]`) return `409` without changing state if a target has a background job or is a busy `preempts` model. Add `?force=1` to override.

**(local) Disk usage (`/admin/fleet`):** `GET /admin/fleet` also reports `disk: {volume, total_bytes, free_bytes, parts, scanned_at}` for the drive that holds `RADIANCE_HISTORY_DIR` (else the first `prefix-cache-file`'s), or `null` when the server has neither. `parts` lists the fleet's own files on that drive, each `{key, label, bytes, path}`: `kvsnap:<model>` for every model's `prefix-cache-file`, `history` (the history directory without its `bodies`), `bodies`, and `media` (`RADIANCE_MEDIA_OUT`, when it is on the same drive). The sizes are rescanned at most once a minute. `disk.writes` is the write ledger (`core/util/disk_writes.h`): the bytes the fleet's own files wrote, by local day and source (`kvsnap:<model>` per prefix-cache save, `history` for request rows and trims, `bodies`), the last 90 days with `total` over every day kept. It is current at every call, and it is kept in `<RADIANCE_HISTORY_DIR>/disk-writes.json` (saved with the scan, and at exit after the models' last saves), so it survives restarts and prefix-cache file rewrites. It counts the bytes the server hands to the operating system; the drive writes somewhat more. The dashboard's Overview shows today's writes in the Parked tile's place when no model can park.

`disk.writes.reuse` is what the prefix-cache files gave back: `days` (`{day: {model: {tokens, saved_s}}}`) and `total`. A token counts when a request first uses an entry that the model's `prefix-cache-file` restored at load, and only then: the entry's mark (`TierJob::from_file` in `core/mem/kvtier.h`) clears at that promotion, so a later hit on the same entry, and every hit on an entry the process computed itself, counts nothing. `saved_s` is the prefill those tokens would have taken, from the model's cost curve `T(n) = a*n + b*n^2` ms in `disk.writes.cost` (`{model: {a_ms, b_ms, samples, fitted}}`), fitted at each disk scan to the prefills of the model's last 500 finished requests (at least 30 of 512 or more computed tokens; the last good fit is kept in the file). It is absent until a model has a curve. The curve averages over whatever else the card ran, so `saved_s` is an estimate, not a measurement.

---

## Current Limitations

- A model's `tp` and `cards` assignment is fixed per YAML entry (a `tp: 2` entry will not dynamically shrink to `tp: 1` when one card is busy).
- Changing `server.host`, `server.port`, `cards`, or `memory.queue-reserve` requires a process restart; `POST /admin/reload` updates `models:`, `defaults:`, `groups:` and tunable `scheduler:` keys.
- In-flight requests are drained up to `scheduler.drain-timeout` before a model is evicted or unloaded.
