# Local API

The default origin is http://127.0.0.1:8765. See [/openapi.json](http://127.0.0.1:8765/openapi.json) for schema definitions. Authenticate every request using HTTP Basic with username `operator` and the local operator password, or use `Authorization: Bearer <operator password>`. Never place this value in URLs, logs or task inputs. The browser sends Basic credentials to the local event stream and downloads.

The API expects a loopback Host, matching Origin when present and `X-Control: 1` for every mutation. Send JSON, including an empty object for commands with no arguments. A 401 indicates missing or invalid credentials. A 403 can indicate an origin, control header or server policy restriction.

| Method and path | Result |
| --- | --- |
| GET /api/state | Tasks and latest events, provider profiles, budgets, tools, memory, experiment and resource snapshots and usage rows |
| GET /api/budget | Project, daily UTC and per-agent limits, usage and active reservations. Optional `task_id` includes task balances. |
| GET /api/budget/compute | Measured wall and GPU slot totals, task breakdowns and recent execution intervals. Optional `task_id` and `limit` (1–200). |
| GET /api/budget/audit | Recent limit changes, blocked requests and usage. `limit` selects 1–200 rows of each type. |
| PATCH /api/budget | Update selected scopes `project`, `daily`, `worker`, `supervisor`. Each accepts `tokens` or `dollars`. Null removes an optional dimension outside the project scope. |
| PATCH /api/budget/tasks/{key} | Operator update to a stopped model task. Positive `tokens` and nonnegative `dollars` are optional. No automatic resume. |
| GET /api/gateway/tasks | Recent task summaries with no model text or files. |
| GET /api/gateway/tasks/{key} | Look up one task summary including available numeric results. |
| POST /api/gateway/studies | Consume one operator `grant_id` and submit fixed offline `protocol` (`grid`, `reach` or `world_study`). A world model study also needs `study`, with the fields of `POST /api/world-model/studies`. A reused grant returns 409. See [MCP permissions](MCP_CLI.md). |
| POST /api/tasks | Create an Objective and enqueue it immediately. Optional `negotiate` enables one counterproposal per revision. |
| POST /api/research | Start a paired simulation. An empty object uses the offline defaults. Optional `negotiate` enables a bounded challenge to each comparison. See [Research protocols](RESEARCH.md). |
| GET /api/research/{key}/bundle | Recheck and download a completed study as ZIP. Incomplete or changed evidence returns 409. |
| POST /api/reach-studies | Queue the five-stage adaptive MuJoCo study. Send `{}` for defaults or specify integer `seed` (0–2147483647, default 20261230) and `budget` (216–408 reaches, default 312). Requires the `simulation.reach_study` capability. Export the completed task with the benchmark bundle endpoint. |
| POST /api/benchmarks | Submit a fixed simulation with `mode` set to `reach`, `probe` or `libero`. See [Simulation Lab](SIMULATION.md) for access and evidence checks. |
| GET /api/benchmarks/{key}/inspection | Inspect a stopped LIBERO task for a matching runner receipt and episode record. The task stays stopped. |
| GET /api/benchmarks/{key}/bundle | Download the checked report, evidence, runner and recorded simulation files. Missing or altered required artifacts return 409. |
| GET /api/benchmarks/{key}/video | Return the checked MP4 for a recorded LIBERO episode. Missing recordings return 404 and changed files return 409. |
| GET /api/policies | Retrieve up to 40 checkpoints. Filter by `mode=grid` or `mode=cartpole` and paginate with `offset`. Check `more` for another page. |
| GET /api/policies/{key} | Return the recorded checkpoint after size and SHA-256 verification. Missing entries return 404. Missing or changed files return 409. |
| POST /api/providers/{provider}/models | Look up OpenAI or DeepSeek IDs using an optional write-only key. A successful lookup with a supplied key sets a controller session credential. |
| DELETE /api/providers/{provider}/key | Clear the supplied session credential. Server environment keys remain available. |
| PUT /api/tasks/{id} | Replace editable fields while stopped. Changing the objective, criteria, scenario or assignee resets planning. The workspace remains in place. |
| POST /api/tasks/{id}/{command} | pause, resume, cancel, retry, instruct, approve, revise or override. Fixed research protocols allow pause, resume and cancel. |
| GET /api/events?after=0&task=ID | Up to 1,000 journal entries in ascending sequence. Task is optional. |
| GET /api/live?after=0 | SSE event stream. Resume from Last-Event-ID or after. |
| GET /api/files/{id} | Relative task file names. Forecasts on the kept or test recordings of a campaign are left out and cannot be opened. |
| GET /api/files/{id}?name=route.txt&download=true | Preview or download a named workspace file |
| GET /api/runtime | Local Ollama model inventory, RL availability and provider key presence flags. No secret values. |
| POST /api/experiments | Queue a fixed grid or cartpole recipe. Custom commands require the approved tool flow. |
| POST /api/studies | Queue a shared config and 2–12 distinct training seeds. Read the studies array in state for summary statistics. |
| POST /api/experiments/{id}/cancel | Cancel a queued run or the running process tree |
| GET /api/world-model | Saved world model forecasts for the World Models page, or `ready: false` if none exist, and the SHA-256 of their manifest. Add `?study=ID` for the forecasts of a finished study. Damaged exports return 409. Never starts a job. |
| GET /api/world-model/files/{name} | One file listed in that export, after checking its SHA-256. Also takes `?study=ID`. Unlisted names return 404 and changed files return 409. |
| GET /api/world-model/studies | Recordings a study can use, with their encoders, usual settings and limits, and whether studies can run here |
| POST /api/world-model/studies/preview | What a request would run: the question, both versions, the shared settings, the main measure and the estimated minutes. Takes the same fields as the next route. Starts nothing. Returns 409 with a reason if a setting is outside its limits. |
| POST /api/world-model/studies | Start one world model study. Send `data` (`table_center`, `practice` or `practice_random`). `compare` names the one setting that differs: `actions` (the default), `encoder`, `history`, `updates` or `recordings`. Except for actions, `candidate` is the new version's value, and the field with the same name is the other version's. Optional `encoder`, `history`, `updates` and `recordings` fix the shared settings. Agents choose the ones left out, within limits. Optional `seeds` holds three seeds. Real recordings also need `gpu_minutes` and `allow_gpu: true`. It then runs to a saved finding by itself. Returns 409 with a reason if the GPU time is not approved or another study or campaign is open. Supports pause, resume and cancel. Export it with `GET /api/research/{id}/bundle`. |
| GET /api/world-model/campaigns | The rules of a campaign, in words |
| POST /api/world-model/campaigns/preview | What a request would run: the question, the ideas, the number of tries, every seed, the recordings for the repeat, the estimated minutes and the smallest GPU limit. Takes the same fields as the next route. Starts nothing. Returns 409 with a reason if it cannot work. |
| POST /api/world-model/campaigns | Start one campaign. Send `data`, `tries` (1 to 20) and up to six `ideas`, which take turns. An idea takes `compare`, `candidate`, `encoder`, `history`, `updates` and `recordings` as above, and settings left out have their usual values. Or send only `study`, the ID of a finished study that looked better, to repeat it once. Optional `seed` is the first training seed. Real recordings also need `gpu_minutes` and `allow_gpu: true`. Nothing can be changed after the start, and no field names the kept recordings or the test recordings. Returns 409 with a reason if it cannot start. Pause, resume and cancel also reach the study that is running. Export it with `GET /api/research/{id}/bundle`. |
| POST /api/world-model/review | Queue an engineer and supervisor review of the saved forecasts. The controller recomputes the errors first and again before publishing. Uses scripted offline agents, so it makes no model call and needs no GPU. Returns 409 if nothing is saved or a review is already open. Export it with `GET /api/research/{id}/bundle`. |
| GET /api/memory | Page through 24 notes at a time using `offset`, `q`, `scope` and `origin=all\|task\|operator`. State includes the newest page and `memory_more`. |
| PUT /api/memory | Save `text` and `scope`. Set `id` to edit an operator note or `reference` to annotate a task summary without overwriting it. |
| PUT /api/settings | Replace validated settings while idle. Start with the config object from state. |

PowerShell example for a mock-configured server

```powershell
$base = 'http://127.0.0.1:8765/api'
$dataDir = if ($env:DATA_DIR) { $env:DATA_DIR } else { '.data' }
$headers = @{'X-Control'='1'; 'Authorization'='Bearer ' + (Get-Content -Raw -LiteralPath (Join-Path $dataDir '.operator-token')).Trim()}
$state = Invoke-RestMethod "$base/state" -Headers $headers
if ($state.config.worker.provider -ne 'mock' -or $state.config.supervisor.provider -ne 'mock') { throw 'Expected mock agents' }
$t = Invoke-RestMethod "$base/tasks" -Method Post -Headers $headers -ContentType application/json -Body '{"objective":"Validate the route","demo":"revision"}'
Invoke-RestMethod "$base/events?task=$($t.id)" -Headers $headers
```

For an instruction send `{"message":"Check the source of the evaluation data"}`. For approval send `{"call":"<current call ID>"}` after verifying the pending tool, its inputs and current workspace. Stale approval IDs return HTTP 409. Retry starts a fresh plan using the same workspace. Override records a human decision to complete the task. Completion by override skips further model checks.

Each event carries an increasing integer ID, Unix timestamp in seconds, project, session, task, agent, correlation, type and message. A task may be null for global changes. Invocation start and end events share a correlation ID. The usage ledger includes role, model, provider, task, session, rates, pricing version, input, output, cached, reasoning, total tokens, timing, attempt number and an estimate flag. Event replay is read-only. Deduplicate on the project and event sequence.
