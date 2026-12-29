# Model setup and evidence

The API is billed separately from a ChatGPT subscription. See the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart). Model documentation establishes the listed identifiers and interfaces. It cannot establish this account's access. No paid calls were used to develop or test this repository.

1. If `.env` does not exist, copy `.env.example` to `.env`. Set `KINEMETIS_ALLOW_HOSTED=1` only when ready to permit OpenAI and DeepSeek requests. Supply OPENAI_API_KEY and DEEPSEEK_API_KEY in the process environment or this file. Never put credentials in prompts, URLs, task inputs or pricing tables. Restart the service to reload secrets. A saved hosted profile may already be selected after restart.
2. Open **Settings** and load the **Astra + DeepSeek preset**. Review both models and the advanced JSON. Set project and task limits and confirm the rates before enabling live calls. Save only when ready. New or resumed tasks can now send data to those providers.
3. To revert, stop or pause active work, wait for experiments to finish and save **Mock pair**. Persisted dashboard settings take precedence over the initial configs/default.json, prompts and WORKER_/SUPERVISOR_ environment overrides.

| Provider | Model and base | Transport |
| --- | --- | --- |
| openai | [gpt-6.3-astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra), https://api.openai.com/v1 | Bearer, Responses, store false, output text deltas, optional reasoning effort |
| deepseek | [deepseek-v4-pro or deepseek-flash](https://api-docs.deepseek.com/), https://api.deepseek.com | Bearer, [streaming chat completions](https://api-docs.deepseek.com/api/create-chat-completion), JSON output |
| compatible | Exact model and URL including API prefix supplied by operator | Chat completions, optional COMPATIBLE_API_KEY |
| ollama | Installed model name, http://localhost:11434/v1 | [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility) |
| vllm | Served model name, http://localhost:8001/v1 by default here | [OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) |
| mock | offline | Scripted navigation, revision and training fixtures |

**Data sharing.** Requests can contain the objective, instructions, plan, reviews, workspace excerpts, tool outputs, dependency reports and recalled memory. Review imported data first. Redaction can miss secrets. A local model server can forward requests elsewhere, so verify its own network settings.

**Local providers.** Ollama and vLLM use loopback URLs only. For a custom URL with an API key, set the matching `KINEMETIS_OLLAMA_URL` or `KINEMETIS_VLLM_URL` on the server. Use installed model IDs and adjust stream_usage and json_mode for the endpoint. Responses must be valid JSON. Local providers assume zero cost unless a price row exists.

**Compatible endpoints.** Set `KINEMETIS_COMPATIBLE_URL` to one trusted base URL including the API prefix, restart, and use that URL in Settings. This is a separate permission from `KINEMETIS_ALLOW_HOSTED`. Non-loopback addresses require HTTPS. Use a dedicated COMPATIBLE_API_KEY and configure billing rates before use.

Capability profiles are explicit by provider. There is no account discovery. The [Responses streaming adapter](https://developers.openai.com/api/docs/guides/streaming-responses) and chat adapters accept public output and usage, ignore private reasoning fields and publish progress counts during a stream. The complete parsed message appears after validation. Structured actions are schema-directed JSON, with [OpenAI JSON mode](https://developers.openai.com/api/docs/guides/structured-outputs) or [DeepSeek JSON output](https://api-docs.deepseek.com/guides/json_mode) where enabled. The application controls dispatch. There is no provider-side autonomous command execution.

Temperature is sent to compatible and local chat endpoints when supplied. Effort is optional on OpenAI, DeepSeek and compatible profiles. Verify supported values for your selected model. Change output, context, timeout, retries and rpm separately per role. Conservatively cap local context below the provider limit. The initial Astra and DeepSeek price rows are estimates based on [OpenAI standard short-context rates](https://developers.openai.com/api/docs/models/gpt-6.3-astra) and [DeepSeek peak rates](https://api-docs.deepseek.com/quick_start/pricing). Rates are USD per million uncached input, cached input and output tokens. Change pricing_version with every rate change. Ledger rows retain the rates used. Cache writes, promotions, latency tiers, tool fees, local electricity and changing tariffs can cause invoice differences.

The controller reserves an upper estimate for prompt bytes plus overhead and maximum output before each live request. Missing usage is charged at the reservation. Failed attempts may therefore overstate consumption. Cached and reasoning subsets are displayed separately and never added twice. Retry events use exponential backoff, numeric Retry-After and a per-role rate gate. The 80% advisory and enforced caps use effective project and task totals, including concurrent reservations. Use provider-side limits as an additional safeguard.
