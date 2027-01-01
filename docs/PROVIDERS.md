# Model setup and evidence

The API is billed separately from a ChatGPT subscription. See the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart). Model documentation establishes the listed identifiers and interfaces. It cannot establish this account's access. No paid calls were used to develop or test this repository.

1. Finish or pause running tasks. Stop the controller. When ready to permit hosted requests, launch on Windows with `.\scripts\start.ps1 -AllowHosted` or set `KINEMETIS_ALLOW_HOSTED=1` on the server and restart. A saved hosted profile may already be selected. Keep the service on loopback.
2. In **Settings → API connections**, enter an OpenAI key and select **Load OpenAI models**. Search for `gpt-6.3-astra` in the engineer picker. Repeat with **Load DeepSeek models** and select a supervisor such as `deepseek-v4-pro` if available. Each lookup sends the key only to the corresponding fixed [OpenAI](https://developers.openai.com/api/reference/resources/models/methods/list/) or [DeepSeek](https://api-docs.deepseek.com/api/list-models) catalog. A listed ID can still be incompatible with the required API. Choose a text generation model that supports the role's transport and JSON mode.

   UI keys stay in controller memory until forgotten or restarted. Model lists are kept in the current Settings view. To reload a list with the existing key, leave the field blank. You may instead set OPENAI_API_KEY and DEEPSEEK_API_KEY in the process environment or private `.env` file. Forgetting a session key restores the environment fallback if present. Never put keys in prompts, JSON settings, task inputs, URLs or pricing tables.

   **Astra + DeepSeek preset** fills suggested IDs without checking access. Confirm prices and project limits, then **Save configuration**. Normal new or resumed agent tasks can now send data and incur charges. A paired research round requires its own **Use models from Settings** selection and spending limit.
3. To revert, stop or pause active work, wait for experiments to finish and save **Mock pair**. Persisted dashboard settings take precedence over the initial configs/default.json, prompts and WORKER_/SUPERVISOR_ environment overrides.

| Provider | Model and base | Transport |
| --- | --- | --- |
| openai | [gpt-6.3-astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra), https://api.openai.com/v1 | Bearer, Responses, store false, output text deltas, optional reasoning effort |
| deepseek | [deepseek-v4-pro or deepseek-flash](https://api-docs.deepseek.com/), https://api.deepseek.com | Bearer, [streaming chat completions](https://api-docs.deepseek.com/api/create-chat-completion), JSON output |
| compatible | Exact model and URL including API prefix supplied by operator | Chat completions, optional COMPATIBLE_API_KEY |
| ollama | Installed model name, http://localhost:11434 (the former /v1 suffix is accepted) | [Native streaming chat](https://docs.ollama.com/api/chat), JSON schema, usage counts |
| vllm | Served model name, http://localhost:8001/v1 by default here | [OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) |
| mock | offline | Scripted navigation, revision and training fixtures |

**Data sharing.** Requests can contain the objective, instructions, plan, reviews, workspace excerpts, tool outputs, dependency reports and recalled memory. Review imported data first. Redaction can miss secrets. A local model server can forward requests elsewhere, so verify its own network settings.

**Local providers.** Ollama and vLLM use loopback URLs only. For a custom URL with an API key, set the matching `KINEMETIS_OLLAMA_URL` or `KINEMETIS_VLLM_URL` on the server. Use installed model IDs and adjust json_mode for the endpoint. Native Ollama collects usage from the final stream record. Local providers assume zero cost unless a price row exists.

## Ollama recovery

**Settings → Ollama pair** selects one concurrent task, 8,192 context tokens, 3,072 output tokens, three worker retries and two supervisor retries. Each retry consumes budget. Saved profiles keep their settings until you change them. Existing Ollama URLs ending in `/v1` use the same service's `/api/chat` route. A proxy must expose that route. The controller requests model release after each response to limit memory overlap. Reloading takes time.

The controller sends `num_ctx` and `num_predict` with each request and disables input truncation and context shifting. In **Settings**, refresh during generation to compare the configured window with the local service's [reported allocation](https://docs.ollama.com/api/ps). Test larger windows on your hardware before setting the optional `max_context` ceiling in Advanced JSON. By default the ceiling equals `context`. When input space runs out the controller can double the window up to that ceiling. If a full prompt is rejected at the ceiling, the controller stops that attempt.

Recovery keeps the original system prompt, objective, acceptance criteria, operator instructions, plan and review. Workspace previews and memory are bounded evidence. A structured Qwen 3.5 worker uses `think=false` to reserve output space for actions. The controller rejects interrupted streams, including valid-looking JSON without a successful stop. It can request a fresh reply or collect a long file in validated sections within the same retry allowance. Only a complete proposal reaches the normal tool and approval checks.

For an initially empty file-only workspace with commands off, provide a blank-line-terminated bullet list of simple filenames under `Deliverables:`, `Required files:` or `Create the following deliverables:`. On retry the controller checks the workspace and matches each saved file to its confirmed write before targeting the next missing file. A separate local supervisor can request a revision after exhausted corrections or escalate to the operator. Missing or blank requested files prevent automatic approval. Inspect uncertain operations before retrying. File presence alone does not verify correctness or execution.

## Other providers and accounting

**Compatible endpoints.** Set `KINEMETIS_COMPATIBLE_URL` to one trusted base URL including the API prefix, restart, and use that URL in Settings. This is a separate permission from `KINEMETIS_ALLOW_HOSTED`. Non-loopback addresses require HTTPS. Use a dedicated COMPATIBLE_API_KEY and configure billing rates before use.

Capability profiles are explicit by provider. The [Responses streaming adapter](https://developers.openai.com/api/docs/guides/streaming-responses) and chat adapters accept public output and usage, ignore private reasoning fields and publish progress counts during a stream. The complete parsed message appears after validation. Structured actions are schema-directed JSON, with [OpenAI JSON mode](https://developers.openai.com/api/docs/guides/structured-outputs) or [DeepSeek JSON output](https://api-docs.deepseek.com/guides/json_mode) where enabled. The application controls dispatch. There is no provider-side autonomous command execution.

Temperature is sent to compatible and local chat endpoints when supplied. Effort is optional on OpenAI, DeepSeek and compatible profiles. Verify supported values for your selected model. Change output, context, timeout, retries and rpm separately per role. Conservatively cap local context below the provider limit. The initial Astra and DeepSeek price rows are estimates based on [OpenAI standard short-context rates](https://developers.openai.com/api/docs/models/gpt-6.3-astra) and [DeepSeek peak rates](https://api-docs.deepseek.com/quick_start/pricing). Rates are USD per million uncached input, cached input and output tokens. Change pricing_version with every rate change. Ledger rows retain the rates used. Cache writes, promotions, latency tiers, tool fees, local electricity and changing tariffs can cause invoice differences.

The controller reserves an upper estimate for prompt bytes plus overhead and maximum output before each live request. Missing usage is charged at the reservation. Failed attempts may therefore overstate consumption. Cached and reasoning subsets are displayed separately and never added twice. Retry events use exponential backoff, numeric Retry-After and a per-role rate gate. The 80% advisory and enforced caps use effective project and task totals, including concurrent reservations. Use provider-side limits as an additional safeguard.
