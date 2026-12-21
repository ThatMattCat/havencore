# postgres

Stores conversation history, per-turn metrics, automation schedules and logs, device grants and private reminder outcomes.

| | |
|---|---|
| **Port** | `5432` |
| **Health** | `pg_isready -U havencore -d havencore` (wired into compose) |
| **Image** | `postgres:15-alpine` |

## Schema

Initialized from [`init.sql`](./init.sql) on first boot. Tables:

- `conversation_histories` — archived conversations flushed by the
  `SessionOrchestratorPool` on one of three triggers: idle timeout with
  summarize-and-continue (default 90s; see `CONVERSATION_TIMEOUT` plus
  per-session override via `X-Idle-Timeout` / WS `idle_timeout`), LRU
  eviction when the pool hits its 64-session cap, or shutdown flush on
  agent restart/stop. `metadata.reset_reason` records which fired (idle
  rows carry `rolling_summary` and `idle_timeout_override` too). Rows are
  keyed by an externally-stable `session_id` (dashboard tab UUID, puck
  mac-hash), so one logical device accumulates multiple rows over time —
  and a session can be resumed by session ID via
  `POST /api/conversations/{session_id}/resume`
- `turn_metrics` — one row per agent turn, fed by the orchestrator's
  `METRIC` event; powers the `/metrics` dashboard page
- face profiles, images, detections and camera records

The agent initializes additional tables at startup for schedules, runs,
push registration, role policies, display layouts and [companion state](../../docs/services/postgres/README.md#companion-state).
Protect backups containing device permissions, endpoints or private tasks.

## Key env

From `.env`:

- `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` — used both by this
  container (via `env_file`) and by the agent for connection strings

## Volumes

- `postgres_data` (named volume) — database files
- `./init.sql` — mounted read-only into the init hook

## More

- Deep dive: [../../docs/services/postgres/README.md](../../docs/services/postgres/README.md)
- Conversation DB access layer:
  `services/agent/selene_agent/utils/conversation_db.py`
