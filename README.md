# KineMetis — Agents for Embodied AI Research

[![License is Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-7454d6.svg)](LICENSE)

KineMetis is a local dashboard for running and reviewing robotics simulations with two AI agents. A **supervisor** plans the work and checks the results. A **worker** writes code, runs tools and reports back. You can inspect each step, approve actions and compare training runs.

**Try it without an API key or robot.** The demo uses scripted agents. Your computer runs the route checks, trains the GridWorld policy and saves the results.

[Quick start](#quick-start) · [Dashboard guide](#dashboard-guide) · [First task](#repair-a-grid-route) · [Compare experiments](#compare-training-runs) · [Documentation](#documentation)

![KineMetis Mission control showing the supervisor and worker, a live GridWorld training task, token usage and system resources](docs/images/mission-control.png)

*Mission control in mock mode. The worker is training a GridWorld policy after two navigation tasks. The token counts are simulated and the model cost is zero.*

## Dashboard guide

| What you want to do | Where to go |
| --- | --- |
| Run a complete research round | Open **Research Center** and choose **Run one round**. The default uses scripted agents and real CPU training. |
| Screen several candidates | Expand **Automate follow-up rounds and specialist reviews** to add rates, reviews and a fresh-seed comparison. |
| Run a world model study | Open **World Models** and choose **New study**. Pick what to compare: real or shuffled actions, two encoders, or two values of another setting. KineMetis trains, scores and rechecks six small models by itself, has the scripted agents review the result and saves the finding. **Practice** recordings need no GPU. See [what it needs](worldmodel/README.md#run-a-study). |
| Check that a result is not luck | On the same page, choose **New campaign**. KineMetis makes a fixed number of tries, repeats the best one on recordings that no search may use, and opens their test recordings once if it holds. For now this runs on **Practice** recordings. See [how it works](docs/USER_GUIDE.md#world-model-campaigns). |
| Explore a V-JEPA 2 world model | On the same page, compare predicted and real bowl paths, then choose **Start review** to have the scripted engineer and supervisor debate the saved result. Trained models and forecasts are not included in this repository. |
| Run an adaptive experiment | In [Simulation Lab](docs/SIMULATION.md#adaptive-reach-study), choose **Run adaptive study**. KineMetis tunes a simulated arm, tests the change on two fresh target sets and exports an offline replication kit. |
| Compare controllers in MuJoCo | Use [Simulation Lab](docs/SIMULATION.md) for a two-link reach test, trajectory replay and the optional LIBERO workflow. |
| Inspect saved models | Open **Model Registry** for a run's provenance, scores and hash-checked checkpoint downloads. |
| See who is working | In **Overview**, select the supervisor or worker to see its current task and latest activity. |
| Find a task that needs you | Open the **Approvals** bell or the **Needs input** column in **Tasks**. Inspect the proposed action before approving it once. |
| Organize related tasks | Switch between the **Kanban board** and **Task tree**. Set priorities and dependencies when creating a task. |
| Understand a revision | Read **Conversations** or filter **History** by task and agent. Replay shows recorded events without running tools again. |
| Inspect the output | Open **Code & artifacts** to review file changes, read the final report or download individual files. |
| Compare policies | In **Experiments**, overlay reward, loss or evaluation curves and download a checkpoint. |
| Connect MCP or use the CLI | See [Operator CLI and MCP gateway](docs/MCP_CLI.md) for per-agent caps, the budget audit, offline study commands and read-only MCP setup. |
| Review a disagreement | Enable negotiation in [Research Center](docs/RESEARCH.md) for a measured seed challenge or allow a counterproposal in the task form for an engineering revision. |
| Check compute time | Open **Usage & costs → Compute usage**, or run `budget compute` through the [CLI](docs/MCP_CLI.md#compute-accounting). |
| Track spending | Open **Usage & costs** to check the remaining budget and group requests by agent, model or task. |

## Quick start

Install Python 3.11+ (3.12 recommended), Node.js 22.12+ (24 recommended) and either pnpm 11 or npm. The first launch downloads dependencies and builds the dashboard. Subsequent mock runs can work offline.

```sh
git clone https://github.com/Allenp10/KineMetis-Agents-for-Embodied-AI-Research.git
cd KineMetis-Agents-for-Embodied-AI-Research
```

**Windows PowerShell**

```powershell
.\scripts\start.ps1
```

**Linux, macOS or WSL2**

```sh
bash scripts/start.sh
```

### Sign in locally

1. Keep the terminal open. On first startup the controller creates a random password in `.data/.operator-token` inside this checkout. If you set `DATA_DIR`, look there instead.
2. Open [Mission control](http://127.0.0.1:8765). In the browser prompt enter **operator** as the username and paste the contents of that file as the password. On Windows you can open the file with `notepad .data\.operator-token`. Keep it private.
3. Look for **Mock mode** and **Connected**. Press Ctrl+C in the server terminal to stop the app.

The password protects the dashboard, API, event stream, downloads and docs. Keep the server on loopback. See [Security](SECURITY.md) for rotation, upgrade notes and reporting.

<details>
<summary>Restart, change ports or rebuild</summary>

- **Windows** — After setup, double-click **Launch KineMetis.cmd** to open the dashboard. The PowerShell launcher accepts `-Port 8877` to change ports and `-Rebuild` after dependency or dashboard changes.
- **Linux and macOS** — Run `PORT=8877 bash scripts/start.sh` to change ports or `bash scripts/start.sh --rebuild` after changes.
- **WSL2** — Use a separate checkout and virtual environment inside Linux. The Windows virtual environment cannot run Linux binaries.

</details>

<details>
<summary>Run with Docker Compose instead</summary>

From the repository root, run

```sh
docker compose up --build
```

The generated password lives inside the named volume. In a private terminal, run `docker compose exec control cat /data/.operator-token` and sign into [Mission control](http://127.0.0.1:8765) as **operator**. Compose binds to loopback and runs as a non-root user. The controller and approved processes share the container. Compose does not mount the Docker socket. For per-command containers, use a native controller and see the [operator guide](docs/USER_GUIDE.md#permissions-and-incidents).

</details>

## Run a research round

Open **Research Center** and choose **Run one round**. Leave **Use models from Settings** unchecked for a fully offline comparison, even when your saved agent pair uses hosted models. The default trains two GridWorld policies per seed on seeds 11, 22 and 33. It compares learning rates 0.1 and 0.3 over 100 episodes each.

Follow the stage indicator, inspect the paired scores, scrub the trajectory and export the Markdown report and JSON evidence. Choose **Prepare fresh seeds** for a linked follow-up. To automate several comparisons, specify up to three extra rates and request confirmation before launching. For your own objective use **New experiment** and select a required experiment and optional minimum score. See [Research protocols](docs/RESEARCH.md).

On an existing installation restart the controller after upgrading, then refresh the dashboard. For hosted model discovery on Windows start with `.\scripts\start.ps1 -AllowHosted` and use **Settings → API connections**. Review [model access and billing](docs/PROVIDERS.md) before enabling it.

## Repair a grid route

Try this first to see how a supervisor catches a mistake and asks the worker to fix it.

1. Choose **New task**. Enter `Repair an incomplete grid route` under **Objective** and select **Navigation with a review revision** under **Offline scenario**.
2. Check **Require approval for the offline route validator**. Leave the other defaults in place and choose **Create task**.
3. Review the `validate` action and select **Approve once**. The worker's first route, `RRRDD`, stops one square short. The supervisor requests a correction.
4. Review the second validator request and select **Approve once** again. When the task finishes, choose **Files** and open `route.txt`. You should see `RRRDDD` — three moves right and three down to reach the goal.
5. Select **Report & changes** to inspect the edit, or open **History** to replay the two attempts.

In mock mode, **Offline scenario** determines what runs. The objective is a label for your task. To give the agents an open-ended coding task, [configure models](#optional-models-and-training) first.

## Compare training runs

Open **Experiments**, choose **GridWorld · Q-learning** and enter `11, 22, 33` under **Training seeds**. Select **Start study** to train three policies locally without model calls. You can compare up to 12 distinct seeds. With a single seed, the button reads **Start training**.

![GridWorld study with three completed seeds and overlaid reward curves for seeds 11 and 22](docs/images/gridworld.png)

*All three policies reached the goal in this example. The reward curves for seeds 11 and 22 differ early in training, yet both policies earned a final evaluation score of 11.*

Select a seed to inspect its run. Change the comparison run and metric to explore how training differed. Choose **Best checkpoint** to download the policy or **Reproduce** to start another run with the same settings and the currently installed code.

To watch the agents train and review a policy together, choose **New task** and select **GridWorld Q-learning** under **Offline scenario**.

## Optional models and training

- **Local models** — Start Ollama with `.\scripts\start-ollama.ps1` on Windows, or use `.\scripts\start.ps1 -WithOllama` to launch both services. In **Settings**, select **Ollama pair**, check the installed models and choose **Save configuration**. The preset prefers Qwen 3.5 4B for the worker and 9B for the supervisor.
- **Local recovery** — The [Ollama preset](docs/PROVIDERS.md#ollama-recovery) requests 8,192 context tokens and keeps the full task instructions on retries. For a file-only assignment, list the required filenames under `Deliverables:` with one bullet per file. **Retry from plan** can reuse confirmed, unchanged files. Check **Files** before retrying an interrupted operation.
- **Hosted models** — The [provider guide](docs/PROVIDERS.md) covers OpenAI, DeepSeek and compatible endpoints. Review credentials, pricing, workspace contents and execution permissions before enabling live calls. Providers may receive task data and charge for requests.
- **CartPole** — On Windows with Python 3.12, run `.\scripts\setup-rl.ps1` after base installation. In **Experiments**, select **CartPole-v1 · PPO**. See the [baseline and checkpoint comparison](docs/CARTPOLE.md).

## Running safely

KineMetis is designed for one trusted local operator. **Custom commands and hosted model requests are off by default.** The built-in simulations work without either permission. To run custom code, see the [Docker runner and execution controls](docs/USER_GUIDE.md#permissions-and-incidents). For hosted requests, review the [data-sharing settings](docs/PROVIDERS.md). No physical robot driver is enabled.

## Documentation

- [Operator guide](docs/USER_GUIDE.md) · [Provider setup](docs/PROVIDERS.md)
- [REST and event API](docs/API.md) · [Interactive API reference while running](http://127.0.0.1:8765/docs)
- [Developer guide](docs/DEVELOPER_GUIDE.md) · [Architecture](ARCHITECTURE.md) · [Implementation plan](IMPLEMENTATION_PLAN.md)
- [Verification results and known limitations](PROGRESS.md)

## Contributing

Start with the [contributing guide](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md). For security issues, use the [private reporting instructions](SECURITY.md#report-a-security-issue).

## License

KineMetis is available under the [Apache License 2.0](LICENSE). You can use, modify and distribute it, including in commercial products, subject to the license terms. See [NOTICE](NOTICE) for attribution and [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies.
