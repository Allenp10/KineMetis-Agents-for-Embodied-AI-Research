# KineMetis security policy

KineMetis runs simulations for one trusted operator on a local machine. Only the latest commit on `main` receives fixes. Keep the dashboard bound to `127.0.0.1`. Do not forward the port, expose it through a tunnel or use it as a shared service. Local HTTP authentication does not encrypt traffic.

## Report a security issue

Use **Security → Report a vulnerability** on GitHub when available. If the button is missing, ask the maintainer for a private channel without including details of the issue. Never post credentials, raw logs, workspaces, database files or private research in a public issue. In a private report include the commit, platform, affected feature, impact and a minimal reproduction using synthetic data.

## Operator access

- On first startup, the controller creates `.operator-token` under `DATA_DIR`, which defaults to `.data`. Enter the username `operator` and the file contents in the browser prompt. For scripts, see the [API guide](docs/API.md).
- Restrict the project, data directory, environment file and backups to your OS account. New token files use mode 0600 on POSIX. On Windows, check the parent folder's access permissions. Local programs running as you can read these files. Use a private browser session on shared machines and close it after use.
- To rotate the password, stop the controller, remove only the `.operator-token` file, then restart. A fresh password is generated. Close old browser sessions before signing in again. Preserve the SQLite database and workspaces. For Compose, manage the file in the named volume.
- To upgrade an existing installation, finish or pause work, stop the previous controller and rebuild with `.\scripts\start.ps1 -Rebuild` or `bash scripts/start.sh --rebuild`. Older controllers keep their original permissions until stopped. Review saved profiles, especially before allowing host commands or provider traffic. After restart, operations awaiting approval require a fresh decision. Investigate uncertain operations before retrying.

## Execution and data boundaries

| Feature | Default and operator controls |
| --- | --- |
| Navigation and training | Built-in simulation recipes run locally. No robot driver is included. |
| Custom commands | Disabled. Prefer the [isolated Docker runner](docs/USER_GUIDE.md#permissions-and-incidents). Host mode requires a server setting plus dashboard selection. Each custom command requires approval. |
| Hosted models | OpenAI and DeepSeek require an explicit server opt-in. Compatible providers require an exact trusted URL. Review [what is sent](docs/PROVIDERS.md) before enabling a profile. |
| Research requests | Empty host allowlist by default. Requests need approval. |
| Stored data | Task files, memory, metrics and history can contain private data. The application does not encrypt them at rest. Review exports and screenshots before sharing. |

Treat imported code, model output and linked documents as untrusted. Host commands can access the operator's files, network, credentials and devices. Keep hardware disconnected and credentials out of untrusted environments. A container still has write access to its task folder. Never approve code you have not reviewed.

## Before publishing

1. Check staged paths and the complete Git history. Run `gitleaks git --staged --redact .` and `gitleaks git --redact --log-opts="--all" .`. Inspect images and binary files separately. Ignore rules do not remove previously committed files.
2. If a credential was exposed, revoke or rotate it immediately and address any copies in history, artifacts, logs and backups before publication.
3. Check Dependabot alerts. After changing visibility, verify secret scanning, push protection and private vulnerability reporting in GitHub settings. Verify the first **Tests and security** run. CodeQL is configured through the workflow.

The workflow runs automatically on public pushes to `main`, pull requests and the weekly schedule. In a private repository, a manual dispatch runs the tests and Gitleaks. CodeQL is restricted to public runs. CI uses mock providers and requires no model credentials.
