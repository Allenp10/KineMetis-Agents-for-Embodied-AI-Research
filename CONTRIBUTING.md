# Contributing to KineMetis

You can help by reproducing a navigation problem, improving a dashboard label, adding a deterministic simulation or fixing a bug. Small changes with a clear way to verify them are especially useful.

## Before you start

- Read the [code of conduct](CODE_OF_CONDUCT.md) and [project conventions](AGENTS.md).
- For a bug, [open an issue](https://github.com/Allenp10/KineMetis-Agents-for-Embodied-AI-Research/issues/new) with the OS, Python and Node versions, steps, expected result and observed result. Use a disposable mock project and remove private data.
- For a new provider, tool or execution permission, describe the proposed behavior and its safety implications before implementing it.
- Report security problems through [SECURITY.md](SECURITY.md). Keep exploit details and credentials out of issues and pull requests.

## Make a change

1. Fork the repository, clone your fork and create a branch from `main`.
2. Follow the [quick start](README.md#quick-start). Keep both agents in mock mode. The normal test suite needs no paid service, hardware or personal data.
3. Add or update a test that demonstrates the behavior. Use typed Pydantic messages, numbered SQLite migrations and TypeScript. Keep the scheduler as the sole writer. Persist intent before side effects and require a fresh operator decision for uncertain operations.
4. Update the relevant guide if you change setup, controls or permissions. If dependencies change, update the lockfile and [third-party notices](THIRD_PARTY_NOTICES.md).

## Verify locally

Activate the project environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. From the repository root run

```sh
python -m pytest -q
ruff check backend tests examples scripts
ruff format --check backend tests examples scripts
cd frontend
pnpm install --frozen-lockfile
pnpm run build
cd ..
python scripts/browser_check.py
```

The last command uses Chrome and a temporary mock workspace. See the [developer guide](docs/DEVELOPER_GUIDE.md) for alternative setups. Inspect the staged diff, run `gitleaks git --staged --redact .` and check screenshots separately. Keep passwords, local databases, model files and private transcripts out of Git.

## Submit a pull request

Target `main`. Explain the problem, what changed, the checks you ran and anything you could not verify. For visible changes, include a screenshot from a mock workspace. Describe any new data leaving the machine or additional permissions the change requires.

Only submit material you have permission to contribute. Unless you explicitly state otherwise, contributions intentionally submitted for inclusion are licensed under the [Apache License 2.0](LICENSE), as described in section 5. Preserve applicable third-party credits.
