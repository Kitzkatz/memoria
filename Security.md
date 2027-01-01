# Security Policy

## Supported Versions

Memoria is under active development. Security fixes are applied to the latest release on `main`. Older tagged releases are not backported unless a fix is trivial to cherry-pick.

| Version        | Supported          |
| -------------- | ------------------- |
| latest (main)  | :white_check_mark:  |
| older releases | :x:                 |

## Scope

Memoria is a local-first memory/retrieval engine. It stores data in a local SQLite database and FAISS index, exposes an optional HTTP API (FastAPI), an optional MCP server, a CLI/TUI, and supports a local plugin system. Security reports are in scope if they concern any of the following:

- **SQL injection or unsafe query construction**, including anywhere a table or column name is built via string interpolation (several code paths build queries against per-type tables, e.g. `memories_<type>`, using f-strings — these are internally-controlled today, but any path where a type name, filter, or identifier reaches these queries from user/plugin input is a valid report).
- **Plugin loading and execution** (`core/plugin_manager.py`, `PLUGIN_DIR` auto-discovery). Plugins are Python code executed with full process privileges. Report anything that could let an untrusted plugin be loaded automatically, or that could let query/document content influence which plugin code runs.
- **MCP server and HTTP API surfaces** — auth bypass, path traversal in file-ingestion endpoints (PDF/code/Obsidian ingestion), unbounded resource consumption (e.g. a crafted request causing unbounded FAISS/BM25 rebuilds or unbounded memory growth), or any endpoint that reads/writes outside the configured data directory.
- **Deserialization issues** — including the legacy pickle fallback path in graph loading (`NumpyGraph._load_pickle`) and any BM25/embedding cache pickle files. Loading a pickle file from an untrusted source is unsafe by design; report any code path that could cause an untrusted pickle to be loaded automatically.
- **Data exposure** — any way a query, plugin, or API caller could read memories, embeddings, or metadata outside their intended scope (e.g. across shards, across sessions in benchmark isolation, or across a multi-tenant deployment if one exists).
- **Denial of service** via crafted input to ingestion (PDF/code/Obsidian parsing), regex-based extraction, or query processing.

Out of scope: vulnerabilities that require an attacker to already have local filesystem access equal to the user running Memoria (this is a local-first, single-user-trust-model tool by default), and issues in third-party dependencies (FAISS, SentenceTransformers, FastAPI, pluggy) that should be reported upstream — though we do want to know if Memoria uses them in an unsafe way.

## Reporting a Vulnerability

**Please do not open a public GitHub issue for security reports.**

Report vulnerabilities privately using one of the following:

- **GitHub private vulnerability reporting**: the repository's Security tab, "Report a vulnerability". This is the preferred method.
- **Email**: Kitzkatz-memoria@proton.me

When reporting, please include:

- A description of the issue and its potential impact.
- Steps to reproduce, or a proof-of-concept if available.
- The affected version/commit.
- Whether the issue requires local access, plugin installation, network access to the API/MCP server, or a crafted document/query.

### What to expect

- **Acknowledgment** within 5 business days.
- **Initial assessment** (confirmed, not a vulnerability, or needs more information) within 10 business days.
- We'll keep you updated as a fix is developed, and credit you in the release notes / advisory unless you prefer to stay anonymous.
- We ask for a coordinated disclosure window and will work with you on timing — as a rule of thumb, please allow at least 90 days before public disclosure, or until a fix ships, whichever is sooner.

## Preferred Languages

Reports in English are preferred.

## Network and file access (2.0.0)

These apply to the HTTP API, the GUI and the MCP HTTP transports. The Hub and the distributed coordinator are described at the end.

**Binding.** Every server listens on `127.0.0.1` by default (`::1` is supported). A non-loopback bind is refused unless a token of at least 16 characters without spaces is set: `MEMORIA_API_KEY` (API, GUI, MCP; MCP also needs `--allow-remote`) or `MEMORIA_HUB_TOKEN` (Hub). The coordinator requires a non-empty `DIST_TOKEN`; use a long random one.

**Authentication.** A request from or for another computer, including one relayed by a proxy, needs the token on every endpoint, sent as `X-API-Key` or `Authorization: Bearer` (Hub: `X-Hub-Token`). Only the static GUI page is public. Tokens are never accepted in URLs. On loopback the token is enforced whenever it is set, except on `/`, `/health` and the API docs pages.

**Host and Origin.** `Host` must be a loopback name, the IP address the connection arrived on, or a name in `MEMORIA_ALLOWED_HOSTS`. An `Origin`, when sent, must exactly match the server's scheme, host and port. With `ENABLE_CORS`, origins listed one by one in `CORS_ORIGINS` are also accepted; `"*"` is ignored. Request bodies must be `application/json`.

**File ingestion.** The GUI reads only inside the directories in `MEMORIA_INGEST_ROOTS` (absolute paths, separated by `:`, or `;` on Windows). **Nothing is allowed until it is set.** Paths are resolved before the check, and links leading out of a code folder are skipped. The Hub reads job inputs only inside its `--root` / `MEMORIA_HUB_ROOTS` folders (default: the Memoria folder only). Command line ingestion is not restricted: it runs with your own file access.

**Remaining limits.**

- There is no built-in TLS. Across a network, use a TLS reverse proxy, VPN or SSH tunnel.
- A token holder is fully trusted. There are no roles, rate limits or lockout.
- A local user who can change files inside an authorised folder could race the path check, and hard links are not detected.
- Hub users can change settings, including data locations, and start jobs that run code from an authorised folder.
- On loopback without a token, any local program or user account can use the API.
- Some API and GUI error messages include internal exception text.

## Hardening Notes for Deployers

- Do not point `PLUGIN_DIR` at a directory writable by untrusted users.
- Do not expose any Memoria server directly to the public internet.
- Treat the SQLite database and FAISS index files as sensitive: they contain the full text of stored memories.
