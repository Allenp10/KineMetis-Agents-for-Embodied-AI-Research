# Local API

The default origin is http://127.0.0.1:8765. See [/openapi.json](http://127.0.0.1:8765/openapi.json) for schema definitions. Authenticate every request using HTTP Basic with username `operator` and the local operator password, or use `Authorization: Bearer <operator password>`. Never place this value in URLs, logs or task inputs. The browser sends Basic credentials to the local event stream and downloads.

The API expects a loopback Host, matching Origin when present and `X-Control: 1` for every mutation. Send JSON, including an empty object for commands with no arguments. A 401 indicates missing or invalid credentials. A 403 can indicate an origin, control header or server policy restriction.

| Method and path | Result |
| --- | --- |
| GET /api/state | Tasks and latest events, provider profiles, budgets, tools, memory, experiment and resource snapshots and usage rows |
| POST /api/tasks | Create an Objective and enqueue it immediately |
| PUT /api/tasks/{id} | Replace editable fields while stopped. Changing the objective, criteria, scenario or assignee resets planning. The workspace remains in place. |
| POST /api/tasks/{id}/{command} | pause, resume, cancel, retry, instruct, approve or override |
| GET /api/events?after=0&task=ID | Up to 1,000 journal entries in ascending sequence. Task is optional. |
| GET /api/live?after=0 | SSE event stream. Resume from Last-Event-ID or after. |
| GET /api/files/{id} | Relative task file names |
| GET /api/files/{id}?name=route.txt&download=true | Preview or download a named workspace file |
| GET /api/runtime | Local Ollama model inventory, RL availability and provider key presence flags. No secret values. |
| POST /api/experiments | Queue a fixed grid or cartpole recipe. Custom commands require the approved tool flow. |
| POST /api/studies | Queue a shared config and 2–12 distinct training seeds. Read the studies array in state for summary statistics. |
| POST /api/experiments/{id}/cancel | Cancel a queued run or the running process tree |
| PUT /api/memory | Save text and scope with optional existing note ID |
| PUT /api/settings | Replace validated settings while idle. Start with the config object from state. |

PowerShell example for a mock-configured server

```powershell
$base = 'http://127.0.0.1:8765/api'
$dataDir = if ($env:DATA_DIR) { $env:DATA_DIR } else { '.data' }
$headers = @{'X-Control'='1'; 'Authorization'='Bearer ' + (Get-Content -Raw -LiteralPath (Join-Path $dataDir '.operator-token')).Trim()}
$state = Invoke-RestMethod "$base/state"
if ($state.config.worker.provider -ne 'mock' -or $state.config.supervisor.provider -ne 'mock') { throw 'Expected mock agents' }
$t = Invoke-RestMethod "$base/tasks" -Method Post -Headers $headers -ContentType application/json -Body '{"objective":"Validate the route","demo":"revision"}'
Invoke-RestMethod "$base/events?task=$($t.id)"
```

For an instruction send `{"message":"Check the source of the evaluation data"}`. For approval send `{"call":"<current call ID>"}` after verifying the pending tool, its inputs and current workspace. Stale approval IDs return HTTP 409. Retry starts a fresh plan using the same workspace. Override records a human decision to complete the task. Completion by override skips further model checks.

Each event carries an increasing integer ID, Unix timestamp in seconds, project, session, task, agent, correlation, type and message. A task may be null for global changes. Invocation start and end events share a correlation ID. The usage ledger includes role, model, provider, task, session, rates, pricing version, input, output, cached, reasoning, total tokens, timing, attempt number and an estimate flag. Event replay is read-only. Deduplicate on the project and event sequence.
