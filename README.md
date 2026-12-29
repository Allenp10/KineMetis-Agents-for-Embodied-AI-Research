# KineMetis — Agents for Embodied AI Research

KineMetis coordinates a supervisor and a worker to write code, run robot simulations, and review experimental results. The default installation uses two scripted mock agents. Tools, subprocesses, SQLite, navigation checks, Q-learning, metrics and downloads run locally. No model key is needed for the demo.

## Launch

After setup, double-click **Launch KineMetis.cmd** on Windows to open [Mission control](http://127.0.0.1:8765). It starts the controller if needed. For a fresh checkout, run

```powershell
.\scripts\start.ps1
```

Open [Mission control](http://127.0.0.1:8765). The same server hosts [API documentation](http://127.0.0.1:8765/docs) and the event stream. Stop with Ctrl+C. Use `-Port 8877` to change the port and `-Rebuild` after dependency or dashboard changes.

On Linux, macOS or WSL2, run `bash scripts/start.sh`. Use `bash scripts/start.sh --rebuild` after changes. Create a separate checkout and virtual environment inside WSL2. The Windows virtual environment cannot run Linux binaries.

The launchers use Python 3.11+ (3.12 recommended), Node 22.12+ (24 recommended) and pnpm 11 or npm. The first build downloads dependencies. With the installed virtual environment, marker and built assets, normal startup works offline. The Windows launcher also detects a bundled Python runtime if the default interpreter is too old.

Docker alternative, from a machine with Docker Compose

```sh
docker compose up --build
```

Compose binds host loopback, stores the database and workspaces in a named volume and runs as a non-root user. The controller and its approved processes share this container. It does not mount the Docker socket. For per-command containers use a native controller and the runner instructions in [the operator guide](docs/USER_GUIDE.md).

## Local models and training

- **Settings** detects the local Ollama service. Use **Ollama pair** then **Save configuration** to opt in. The profile prefers the installed Qwen 3.5 4B worker and 9B supervisor and uses concurrency one. Run `.\scripts\start-ollama.ps1` to start the service after a reboot, or use `.\scripts\start.ps1 -WithOllama` to launch both services. The default fixture agents stay active until you save a different profile.
- **Experiments** offers GridWorld and CartPole-v1 PPO. Enter one training seed or a comma-separated set of up to twelve seeds. Queueing, comparison and checkpoint downloads work without a model. On Windows with Python 3.12 run `.\scripts\setup-rl.ps1` after base installation to provision the optional RL environment.
- [Training results](docs/CARTPOLE.md) cover the baseline and held-out checkpoint comparison.

## First run

1. Choose **New task**, enter “Repair an incomplete grid route”, select **Navigation with a review revision**, and turn on the validator approval checkbox. Leave additional criteria blank.
2. Choose **Create task**. Inspect the pending action and approve the validator. The first route misses the destination. The supervisor requests a revision. Approve the corrected run. Open **History** or **Conversations** to inspect both outcomes.
3. Open **Code & artifacts** for the route, diff and Markdown report. Use **Usage & costs** for request-level estimates. Mock usage costs zero.
4. Start a task with **GridWorld Q-learning** for supervised training, or use **Experiments → Start training** for a standalone run without model calls. Compare seeds and download checkpoint JSON.

Only the selected fixture executes in mock mode. Arbitrary engineering objectives require configured live or local models. [Provider setup](docs/PROVIDERS.md) covers Astra, DeepSeek, Ollama and compatible endpoints. Check credentials, pricing, workspace contents and execution permissions first.

## Operating boundary

For one trusted local operator. Keep this service on loopback. The host command runner has the user's OS privileges. Arbitrary commands need explicit approval and can access files, network and devices. Use a dedicated environment with no hardware access or sensitive data for untrusted code. No physical robot driver is enabled.

- [Architecture](ARCHITECTURE.md) and [implementation plan](IMPLEMENTATION_PLAN.md)
- [Operator guide](docs/USER_GUIDE.md) and [REST and event API](docs/API.md)
- [Developer guide](docs/DEVELOPER_GUIDE.md) and [status, verification and limitations](PROGRESS.md)
