# Progress
- [x] Inspect workspace, runtimes and provider documentation
- [x] Offline vertical slice
- [x] Providers and accounting
- [x] Engineering workspace
- [x] Experiments
- [x] Dashboard, reliability and documentation

## Verified locally on Windows

- Apache 2.0 release checks verified the Python wheel's license expression and three notice files. The production dashboard included 80 dependency license entries, the project license and notices, and Swagger UI's separate upstream notices. All seven mock browser tasks passed with this build.

- Python 3.12 environment, locked frontend install, TypeScript and Vite production build. Ruff checks and formatting are clean. 38 pytest cases passed, including exact file selection and download handling. Starlette reports a TestClient/httpx deprecation warning.
- A clean frozen-lockfile install, build and pnpm audit passed after blocking the optional Scarf install script flagged by the first hosted run.
- Security pass verified authentication and rotation, request origin checks, command restrictions, approval after restart, blocked provider profiles, key destination checks and redaction. The local controller rejected unauthenticated requests and preserved the saved task count after restart. Mock providers remain active and custom commands are disabled.
- Verified the local Swagger UI and authenticated event stream with the disposable Chrome test. Gitleaks detected a synthetic operator credential, actionlint accepted the CI workflow, pnpm audit found no known advisories and PyPI metadata reported no active advisories for the 41 checked pins. These results are a snapshot.
- Disposable Chrome end-to-end run completed seven tasks, including human approval, revision, training, a queued three-seed study, history replay and file inspection. Inspected desktop, mobile and study renderings.
- Verified the README examples in a separate mock workspace. The two validator approvals covered `RRRDD` and its correction to `RRRDDD`. GridWorld seeds 11, 22 and 33 each reached the goal with a final evaluation of 11. Inspected both README screenshots and checked the local links.
- Local FastAPI dashboard and API served on 127.0.0.1:8765. SQLite history survived restarts. The .env file is ignored and the active pair remains mock.
- The Ollama service on 127.0.0.1:11434 listed qwen3.5:4b and qwen3.5:9b through both inventory endpoints. Dashboard preset selection verified without a generation request.
- PyTorch 2.16.0 CPU, Gymnasium 1.4.0 and Stable-Baselines3 2.9.2 installed in .venv-rl. A six-round PPO baseline completed. Its validation winner scored 494.52 on fresh seeds. See docs/CARTPOLE.md.

## Scope and future work

- Docker runner arguments and failure handling were tested with a simulated launch. Live container isolation remains unverified. GitHub secret scanning, push protection, private vulnerability reporting and Dependabot alerts are enabled. See the [public workflow results](https://github.com/Allenp10/KineMetis-Agents-for-Embodied-AI-Research/actions/workflows/checks.yml) and [security policy](SECURITY.md).

- OpenAI, DeepSeek, compatible chat, Ollama and vLLM transport code has synthetic HTTP coverage only. No paid API calls, real LLM generation, hardware commands, external research calls or system installs were performed. Provider access and live output quality remain unverified.
- The service is designed for a trusted single operator. Host commands require careful review. Docker and Compose are supplied but could not be run here because the Docker CLI is absent on Windows and in Ubuntu. Linux and macOS launchers remain unverified.
- The optional GPU training, ROS 2, MuJoCo, Isaac Sim/Lab, LeRobot, Hugging Face, tracking services, vector retrieval and distributed databases are not integrated. Custom training and evaluation jobs can use the JSONL adapter. Codex was evaluated as a potential nested executor only.
- Use scripts/browser_check.py for isolated UI verification and rerun pytest, Ruff and the frontend build after changes. Next engineering priorities include storage pagination, production sandboxing and provider-specific contract verification subject to operator authorization.
