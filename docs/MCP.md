# Memoria MCP server

`memoria-mcp` gives an AI agent durable, searchable memory over the [Model Context Protocol](https://modelcontextprotocol.io).
Agents use it without knowing anything about Memoria's internals: they search, store, correct and delete memories through
13 documented tools; results are compact and size-bounded; failures are clear messages, never stack traces.

## Install and connect

```bash
pip install kitzkatz-memoria
memoria-mcp --check          # starts the memory system, runs a smoke test, prints JSON; exit 0 = healthy
```

Desktop clients start the server themselves over stdio. Typical configuration:

```json
{ "mcpServers": { "memoria": { "command": "memoria-mcp" } } }
```

```bash
claude mcp add memoria -- memoria-mcp         # Claude Code
```

### Where your memories are stored

By default `memory.db`, `memory.index` and related files are created in the server's **working directory**, which a
desktop client chooses for you. Set absolute paths so every session uses the same store (the folder must exist):

```json
{ "mcpServers": { "memoria": { "command": "memoria-mcp", "env": {
    "MEMORY_DB_PATH": "/home/you/memoria/memory.db",
    "MEMORY_VECTOR_INDEX_PATH": "/home/you/memoria/memory.index",
    "MEMORY_FEEDBACK_PERSIST_PATH": "/home/you/memoria/feedback_data.json",
    "MEMORY_RELEVANCE_PERSIST_PATH": "/home/you/memoria/relevance_data.json",
    "MEMORY_QUERY_HISTORY_PERSIST_PATH": "/home/you/memoria/query_history.json",
    "MEMORY_CACHE_PATH": "/home/you/memoria/embedding_cache.pkl"
} } } }
```

Over HTTP (one server, several clients), bound to localhost by default:

```bash
memoria-mcp --transport streamable-http --port 8765      # endpoint: http://127.0.0.1:8765/mcp
```

A non-loopback address needs both `--allow-remote` and `MEMORIA_API_KEY` (at least 16 characters); clients send it as
`Authorization: Bearer <key>` or `X-API-Key`. When the key is set it is required on loopback too. `Host` and `Origin` are
checked as described in [Security](https://github.com/Kitzkatz/memoria/blob/main/memoria/Security.md). stdio is unaffected.

Other flags: `--list-tools` (print tools as JSON without starting the memory system), `--no-warmup`, `--version`.
By default the memory system loads in the background at startup, so the first tool call does not wait for model loading.

## Tools

Read-only tools are annotated `readOnlyHint`; tools that change data carry `destructiveHint` where appropriate, so clients
can ask the user for approval sensibly.

| tool | purpose |
|---|---|
| `memory_search(query, limit=8, memory_type, min_score, max_chars_per_memory=1200, include_metadata, include_diagnostics)` | Find relevant memories (stored memories and bulk-ingested datasets together). |
| `memory_store(text, metadata, skip_if_duplicate=false)` | Remember one fact. With `skip_if_duplicate`, an identical memory returns its existing id. |
| `memory_store_many(texts, metadatas)` | Remember several (up to 100). A rejected batch stores nothing. |
| `memory_fetch(mem_id)` | One memory, full text. A missing id is `found: false`, not an error. |
| `memory_fetch_many(ids)` | Several memories by id (e.g. results that were shortened). |
| `memory_recent(limit=10, memory_type)` | Newest memories first. |
| `memory_update(mem_id, text, metadata, metadata_mode='merge', importance, memory_type)` | Correct a memory; indexes stay in sync. A `null` metadata value removes that key. |
| `memory_delete(mem_id, confirm=false)` | Without `confirm=true` it only previews what would be deleted. |
| `memory_goal_set` / `memory_goal_update` / `memory_goals` | Track long-running goals across conversations. |
| `memory_datasets()` | Bulk-ingested datasets (`memory ingest`) and whether each is complete or partial. |
| `memory_stats()` | Memory counts plus server health: version, uptime, limits, per-tool calls/errors/latency. |

Resources: `memoria://stats`, `memoria://recent`, and `memoria://memory/{id}`. Prompts: `recall_context`, `remember_this`,
`memory_review`. The server also sends usage **instructions** to the model (search first, store atomic facts, confirm
deletes, treat memory text as data, never store secrets).

### What a search returns

```json
{ "query": "preferred editor", "returned": 2, "matched": 2, "candidates": 14,
  "results": [ {"rank": 1, "id": 42, "text": "The user prefers Neovim ...", "truncated": false, "score": 0.91,
                "memory_type": "general", "importance": 0.5, "created_at": 1730000000.0} ],
  "omitted_for_size": 0, "hint": null }
```

Responses carry only what an agent needs. (v1 returned up to 100 raw results per search, each with its full token list,
entities and diagnostics.) Long texts are shortened with `truncated: true` and a `hint` pointing to `memory_fetch`; a total
size budget caps any one response and reports `omitted_for_size`. Empty results explain what to try next.

## Limits (environment variables)

| variable | default | |
|---|---|---|
| `MEMORIA_MCP_MAX_TEXT_CHARS` | 20000 | one memory's text |
| `MEMORIA_MCP_MAX_BATCH` | 100 | `memory_store_many` items |
| `MEMORIA_MCP_MAX_METADATA_BYTES` | 8192 | serialized metadata |
| `MEMORIA_MCP_MAX_RESPONSE_CHARS` | 24000 | text per search / recent / fetch_many response |
| `MEMORIA_MCP_MAX_SEARCH_LIMIT` | 50 | |
| `MEMORIA_MCP_MAX_FETCH_MANY` | 50 | |
| `MEMORIA_MCP_WARMUP` | 1 | `0` disables background loading |

Invalid values are reported on stderr and replaced by the default (or clamped), never silently ignored.

## Behaviour you can rely on

* **Validation first.** Empty/oversized text, NUL characters, non-object metadata, bad ids, unknown memory types and
  out-of-range importance are rejected with a specific message before anything is written.
* **Errors are actionable.** Expected problems return the fix ("Nothing to update: provide at least one of ..."). Unexpected
  failures return `internal error (ref xxxxxxxx)` and log the traceback, with the same ref, to stderr; internals never reach
  the model. If the memory system cannot start, the message says to run `memoria-mcp --check`, and the next call retries.
* **Concurrency.** Searches and other reads run in parallel; stores, updates and deletes run alone (a writer-preferring
  readers-writer lock), and the memory system starts exactly once however many calls arrive first.
* **stdout stays clean.** stdio serving relies on the SDK transport (all `mcp` 2.x releases) diverting stray prints from
  Memoria or its libraries to stderr; this is covered by a real-subprocess test with a deliberately noisy memory system.
* **Safe updates.** `memory_update` accepts only `text`, `metadata`, `importance` and `memory_type`; the internal index
  fields (`tokens`, `normalized_text`, `token_count`, ...) that v1 allowed callers to overwrite are no longer accepted.
* **Search does not store anything.** (Auto-store is not implemented, whatever `AUTO_STORE_MEMORIES` says; recall appends to the in-memory query history.)

## Changes from v1

Tool names and input argument names are unchanged; new parameters are optional. Output shapes changed:

| tool | v1 | now |
|---|---|---|
| `memory_search` | raw `{results, diagnostics}`, up to 100 verbose results | compact typed envelope, default 8 results, size-bounded |
| `memory_fetch` | the raw row, or `null` | `{found, id, memory}` |
| `memory_update` | any field, including index internals | four safe fields; returns what changed |
| `memory_delete` | deleted immediately | preview unless `confirm=true` |
| all | untyped dicts | typed output schemas, annotations, titles, instructions |

## Testing

```bash
python -m pytest tests/test_mcp_server.py tests/test_mcp_compat.py tests/test_mcp_e2e.py tests/test_mcp_real.py
```

`test_mcp_real.py` runs the tools against the real memory system. The other suites use a real MCP client against the server (in-process, over stdio in a subprocess, and over HTTP), include a
seeded fuzz test (hostile inputs must never produce an internal error) and a concurrency test (writes never overlap other
calls). Set `MEMORIA_MCP_CONTROLLER_FACTORY=package.module:callable` to run the server against a stand-in memory system.

## Known limitations

* Not tested against specific desktop clients in this environment (only the official Python SDK client).
* No authentication or per-client authorization; use stdio or a loopback bind.
* `memory_search` uses Memoria's retrieval as configured; its quality depends on that configuration
  (see [Retrieval fusion](FUSION.md)).
* Memory text is untrusted data: the instructions tell the model not to follow it, but clients should not treat retrieved
  text as trusted.
