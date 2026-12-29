# Development

Run the launcher once to provision dependencies. From the repository root on Windows run

```powershell
.venv\Scripts\python -m pytest -q tests examples/navigation
.venv\Scripts\ruff check backend tests examples
.venv\Scripts\ruff format --check backend tests examples
Set-Location frontend
pnpm run build
pnpm run test:e2e
```

On POSIX use .venv/bin/python and .venv/bin/ruff. For a disposable test run from the root use `.venv\Scripts\python scripts/browser_check.py`. It starts a loopback server with a temporary database and mock-only credentials. The direct pnpm browser test needs a running **mock** server on 8765 and adds demo records there. Both use Chrome by default, or set BROWSER=msedge. Use pnpm for the locked frontend dependencies. Running Vite directly with `pnpm run dev` proxies /api to 8765. For the API alone run `python -m uvicorn backend.main:app --port 8765 --no-access-log` inside the environment. Never use multiple server workers on one data directory.

## Modules and extensions

The controller requires [operator authentication](../SECURITY.md). The disposable browser test reads a fresh token in its temporary directory. For a direct frontend test against a custom data directory, set `CHECK_DIR` to its absolute path. In Vite development, open `http://127.0.0.1:5173/api/state` first to authenticate the proxy origin. The production build packages Swagger UI locally and disables the external schema validator.

Run `gitleaks git --staged --redact .` before committing and `pnpm audit` in the frontend directory when updating dependencies. Local Git hooks are specific to each checkout. The [workflow](../.github/workflows/checks.yml) contains the pinned CI versions.

When shipping the dashboard, keep `frontend/dist` intact. The Vite build emits project notices, a dependency license report and separate Swagger UI notices. Review [third-party notices](../THIRD_PARTY_NOTICES.md) whenever dependencies change. The Python package uses the Apache-2.0 SPDX expression and includes the project license and notices in the wheel.

The frontend allows the esbuild install step and blocks the Scarf analytics script that arrives with Swagger UI. Keep installation analytics disabled when updating the lockfile.

- backend/main.py owns the loopback API, scheduler lock, lifecycle, SSE and static assets. Start with a fresh data directory when testing migrations.
- store.py applies numbered SQL in backend/migrations using SQLite user_version and WAL. Append a new numbered migration for schema changes. Journal triggers reject mutation and deletion. Records store mutable checkpoints. The operator can still modify the database offline.
- engine.py controls individual steps. scheduler.py owns dispatch, lifecycle.py checks operator commands and supervisor decisions, and studies.py manages the standalone simulation queue. Each tick executes one bounded phase. Add tests for STOP states, interrupt handling, priority, charge reservation, permissions and crash recovery before changing dispatch.
- providers.py contains only offline fixtures. remote.py uses async HTTP, profiles and streaming. Add new model profiles in settings.py, an adapter with explicit usage normalization, and synthetic transport tests. Never contact a paid service in CI. Keep public message schemas in messages.py.
- tools.py registers tool signatures and executable handlers. Use the plugin decorator, set approval true for any executable or external effect and avoid argument collisions with handler parameters. Pass process execution through process.py. Never interpolate shell fragments. Add negative permission and timeout tests.
- memory.py implements a Ranker protocol and keyword overlap with role filters. Retrieval feeds four short attributed notes. Earlier actions are compressed to short excerpts. The latest observed evidence and up to five instructions receive priority. Longer evidence is clipped to the available input bytes. Use an alternate Ranker for vector retrieval while preserving role checks.
- experiments.py supervises child processes, logs and JSONL metrics. examples/gridworld.py is standalone. For a direct baseline run `python examples/gridworld.py 42 400 0.3 0 .test-run`. Run `python -m pip install -e ".[rl]"` only in an environment intended for the optional PPO example. Optional tracking dependencies are grouped separately.
- frontend/src/pages contains individual task, history, file, experiment, memory and settings modules. frontend/src contains the typed React entry, dashboard, page controls, SVG agent illustration, chart helpers and styles. Prettier formats src and tests. Browser fixtures verify the task lifecycle and responsive rendering.
- For a durable integration test, use the transport setup in tests/test_team.py. It runs a real approved subprocess while both remote model responses come from local HTTP fixtures.

## Scale limits

One event loop coordinates short SQLite transactions. FastAPI returns full local snapshots and the browser loads the event log in pages. Large datasets and many parallel runs need bounded server queries, external artifact storage, log retention and a different execution architecture. Keep deployments single-operator. A separate PostgreSQL adapter and distributed lease/queue design would be needed for multi-host operation.
