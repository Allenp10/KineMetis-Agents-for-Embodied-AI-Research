# Operator CLI and MCP gateway

Use a running KineMetis controller. The CLI and gateway send authenticated loopback requests to its single scheduler. On a checkout that predates MCP, install the updated requirements in the project environment, rebuild the dashboard and restart the controller when it is idle. The Windows launcher below works from the project root. On Linux or macOS replace `.\kinemetis.cmd` with `.venv/bin/python -I scripts/kinemetis.py`. The Python package also declares a `kinemetis` console entry point for editable installs.

The client reads the existing operator token from the data directory. It never creates a token. The default is `.data` on port 8765. For another instance, put `--data-dir PATH --port NUMBER` before the subcommand. Choose the same trusted directory and loopback port as your controller. The client honors an exported DATA_DIR. It does not load the project .env.

## Inspect or set limits

All commands return JSON. For the internal worker role the CLI accepts either `engineer` or `worker`. To inspect current spending without changing it, use

```powershell
.\kinemetis.cmd budget status
.\kinemetis.cmd budget audit --limit 20
```

These example commands change limits in the selected project. They do not start work or authorize paid calls.

```powershell
.\kinemetis.cmd budget set --project-usd 20 --project-tokens 1000000 --daily-usd 5 --daily-tokens 200000
.\kinemetis.cmd budget agent engineer --usd 12 --tokens 600000
.\kinemetis.cmd budget agent supervisor --usd 8 --tokens 400000
```

Use `budget agent engineer --clear` or `budget set --clear-daily` to remove both optional caps for that scope. An omitted dimension is unchanged. Zero dollars blocks positive estimated charges. Zero agent tokens blocks model calls for that role. Each cap is independent. An agent cap applies across all tasks and model changes in this project. It does not reserve money exclusively for that agent.

For a task use `budget status --task TASK_ID`. For a paused, budget-blocked or human-waiting model task, use `budget task TASK_ID --usd 2 --tokens 50000`. Changing limits never resumes work. Inspect the blocked step and explicitly resume through Tasks. A blocked or interrupted action still requires its usual review. Simulation rollout limits stay fixed.

**Usage & costs** shows used, reserved, limit and remaining amounts. Blank optional limits inherit the other constraints. A request must fit the task, project, UTC day and agent limits. The controller counts in-flight reservations, checks each model retry and warns at 80%. A daily cap uses recorded usage since midnight UTC. Open reservations still count across midnight. Normal charges use completion time and recovered reservations use their recorded timestamp. Decreasing a limit cannot recall a request already sent. The ledger uses configured prices and estimates. Compare it to provider invoices. A provider may report usage above the estimate.

## Compute accounting

Use **Usage & costs → Compute usage** or `budget compute` for project totals. Filter by task with `budget compute --task TASK_ID`. The optional `--limit` sets the number of recent intervals shown. Totals cover all measured intervals in the selected scope.

- Wall time sums active scheduler steps, including model and tool waits, and experiment execution. It excludes idle time between steps, operator waits and queued time. Concurrent tasks contribute separately.
- GPU hours measure occupancy of KineMetis's managed LIBERO GPU 0 slot, including preparation, evaluation and cleanup. Readiness probes, CPU studies, external model services and arbitrary commands receive no GPU attribution. Device samples show all GPU 0 activity during the slot. Missing samples mean utilization is unknown.
- A restart closes interrupted intervals at the last saved duration. The interval after the last checkpoint can be missing. Prior tasks have no retroactive measurements. These counters are for accounting. They do not terminate jobs or allocate money.

## Run a study

```powershell
.\kinemetis.cmd research run --protocol grid
.\kinemetis.cmd research run --negotiate --panel --rates 0.7 --replicate
.\kinemetis.cmd research run --protocol reach --seed 20261230 --rollouts 312
```

Use `research status TASK_ID` with the returned ID. These examples run offline. The reach protocol requires the CPU simulation environment. The grid protocol accepts `--configured` to use the saved model pair, plus an optional token ceiling with `--tokens`. A positive USD allowance also requires both `--budget-usd` and explicit `--allow-paid`. Hosted access, pricing and key checks still apply.

## Run a world model study

One command starts a whole study. KineMetis plans it, trains two versions of a model for three seeds, scores them, rechecks every error with separate code, has the scripted agents review the result and saves the finding. Nothing else needs to be typed.

```powershell
.\kinemetis.cmd research run --protocol world_study --data practice
```

Practice data is made up, needs no GPU and takes about five minutes. Use `practice_random` for a case that should find no clear winner. Real recordings need a GPU limit and its approval:

```powershell
.\kinemetis.cmd research run --protocol world_study --data table_center --gpu-minutes 230 --allow-gpu
```

By default the study compares real with shuffled actions. Use `--compare` and `--candidate` for another question. This one asks whether DINOv2 beats V-JEPA 2:

```powershell
.\kinemetis.cmd research run --protocol world_study --data table_center --compare encoder --candidate dinov2 --gpu-minutes 240 --allow-gpu
```

| Option | Meaning |
| --- | --- |
| `--compare` | The one setting that differs: `actions`, `encoder`, `history`, `updates` or `recordings` |
| `--candidate` | What the new version uses, for example `dinov2` or `5` |
| `--encoder`, `--history`, `--updates`, `--recordings` | Fix a setting. For the compared setting, this is what the other version uses. |
| `--seeds 0 1 2` | Three training seeds |

The agents choose the settings that you leave out, within limits that the controller enforces. They may always shorten the training to fit the GPU limit. They cannot change anything you fixed. At the limit the study pauses and keeps its checkpoint. Only one study can be open at a time.

`research status TASK_ID` shows the current job, its progress, the GPU time used and, at the end, the scores and the finding in one sentence. Pause, resume and cancel are on the World Models page. The study needs the [Linux environment](../worldmodel/README.md#run-a-study).

## Run a campaign

If you try often enough, something will look better by luck. So a single study can only say that a version *looks better*. A campaign can say that it is *confirmed*. It makes a fixed number of tries, repeats the best one with new seeds on recordings that no search may use, and only if that holds opens the test recordings of that set, once.

```powershell
.\kinemetis.cmd research run --protocol world_campaign --data practice --tries 3
```

This one takes up to about 25 minutes. A campaign takes the options of a study except `--seeds`, and three of its own:

| Option | Meaning |
| --- | --- |
| `--tries 3` | Number of full studies, 1 to 20. Every one counts, also if it fails. |
| `--confirm TASK_ID` | Skip the search and repeat this finished study, which must have looked better. Each study can be repeated once. |
| `--seed 0` | First training seed. Every try uses three seeds of its own. By default it starts after the last seed used on these recordings. |

The command line tries one idea. The World Models page can take up to six, in turn. The number of tries, the ideas, the seeds and the GPU limit cannot be changed after the start, and the agents take no part in the decision. No option selects the kept recordings or opens the test recordings.

A campaign on real recordings needs a second prepared task. There is none yet, so for now it refuses `table_center`.

## Connect MCP

Generate a local configuration for your MCP host or inspect available tools with the bundled client.

```powershell
.\kinemetis.cmd mcp config
.\kinemetis.cmd mcp list
.\kinemetis.cmd mcp call budget_status
.\kinemetis.cmd mcp call list_tasks
```

The first command prints a JSON `mcpServers` entry containing absolute paths and no credentials. Merge that entry into a compatible trusted host. The host launches `mcp serve` over stdio. No public listener is added. The bundled client launches only this project's gateway. For a different role add `--role engineer` to the MCP subcommand.

| Tool | Access | Returned information |
| --- | --- | --- |
| `compute_status` | Both roles | Active wall time, GPU slot time and recent intervals |
| `budget_status` | Both roles | Project, day and role balances |
| `list_tasks` | Both roles | Latest 25 IDs, states, costs and available study metrics. World model studies and campaigns also show their progress and finding |
| `task_status` | Both roles | One task by `task_id`, with the same fields. CLI uses `--task-id` |
| `run_study` | Explicit engineer grant | One study or campaign, no tool arguments |

Both roles start read-only. To preauthorize **one** fixed offline study, generate an engineer configuration with a unique grant label. Choose `grid`, `reach`, `world_study` or `world_campaign`. The following example prints configuration only.

```powershell
.\kinemetis.cmd mcp config --role engineer --allow-study grid --grant-id lab-grid-001
```

A world model study needs its recordings, and real recordings also need the GPU limit and its approval. It takes the same options as above, except the seeds. So does a campaign. The assistant cannot change any of them.

```powershell
.\kinemetis.cmd mcp config --role engineer --allow-study world_study --data practice --grant-id lab-world-001
```

The host can now invoke `run_study` with an empty object. A grant label is a nonsecret identifier. Authority comes from trusted launch options and local operator access. Grant labels are unique across all protocols within a project. The scheduler consumes the grant before dispatch. Reuse fails even after restart. If a world model study or campaign cannot start, for example because another one is open, the grant is not used up. If KineMetis is not running, every tool says so and nothing starts. If a submission is interrupted, inspect task history before issuing another grant.

The gateway never exposes budget changes, tool approvals, shell commands, arbitrary files, model configuration, raw reports, paid calls or physical controls. The internal worker and supervisor retain their typed plan, action and review protocol. An MCP host with separate shell access to the operator account could independently use the operator CLI. Only grant those privileges to a trusted operator. Keep credentials out of MCP configuration.

See the [official Python SDK](https://github.com/modelcontextprotocol/python-sdk) and [MCP tools specification](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) for client integration.
