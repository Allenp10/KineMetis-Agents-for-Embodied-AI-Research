# Repository inspection and launch gates

Phase 0 inspected the working tree based on `d8cac30aefac421681e23cd2eca052194710308c`. Significant existing changes and new modules are outside that commit. A checkout of HEAD alone cannot reproduce this inspection. Preserve those changes. Freeze a source snapshot and content hashes after approval, before collecting results.

## What can be reused

| Area | Observation and consequence for the experiment |
|---|---|
| [Engine](../../backend/engine.py), [lifecycle](../../backend/lifecycle.py), [messages](../../backend/messages.py) | Planning and review currently route to supervisor, actions to worker. Typed plans, actions, review criteria and durable tool IDs are useful. A profile swap would still give the single-agent control extra stages. Implement explicit experimental stage routing and freeze first and final submissions independently. Disable recovery paths that add reviewer calls. |
| [Research](../../backend/research.py), [negotiation](../../backend/negotiation.py), [research guide](../RESEARCH.md) | Research Center schedules a fixed paired GridWorld trainer. Offline roles are scripted. Configured roles advise, and optional panels and negotiation add calls. Reuse the practices of source hash checks, intent journals and independent verification. This workflow does not test autonomous implementation. |
| [Verification](../../backend/verification.py), [evidence](../../backend/evidence.py) | GridWorld has independent replay. Generic evaluation can rely on process-reported numbers. File presence and exit codes are insufficient for either proposed endpoint. Introduce independent fixture oracles, strict review parsing and blinded labels. Keep trusted output comparison outside participant code. |
| [Scheduler](../../backend/scheduler.py), [tools](../../backend/tools.py), [storage](../../backend/store.py) | Retain the single scheduler writer, persisted intent, tool gates and interrupted-call reconciliation. Use a separate study data root, typed immutable assignment/snapshot records and a numbered SQLite migration for any new durable schema. No changes to the operator database. A read-only analysis process consumes sealed exports. |
| [Memory](../../backend/memory.py), [request builder](../../backend/remote.py) | Ordinary engineering requests can include project recall and workspace previews. Suppress memory, unrelated paths, earlier experiments, accumulated hints and fallback recovery. Inject only the signed-off task packet and the current run's allowed public context. |
| [Ollama](../../backend/ollama.py), [accounting](../../backend/accounting.py), [compute](../../backend/compute.py) | Reuse prompt/eval counts, missing-usage flags, role accounting and monotonic spans. The native adapter disables thinking specifically for structured Qwen actions, releases the model per response and lacks a uniform inference-seed field. Add uniform sampling, thinking and per-call seed settings to the experiment adapter. Byte-based reservations can block equal-token arms differently. Calibrate a tokenizer-aware stage limit while preserving controller safety budgets. The managed LIBERO GPU ledger does not measure local LLM device time. |

## Prior evidence used in design

- The [project log](../../PROGRESS.md) records a first WSL evaluation with only launch evidence and no saved result. Quarantine unresolved calls and require persisted completion evidence.
- Earlier local Qwen checks hit an output limit and an ambiguous criterion missed a check. The read-only journal summary also contained two invalid-JSON retries. Keep precise acceptance criteria, record truncation and malformed replies, and prevent unequal repair calls. The historical 4B sample is useful only for the [resource forecast](resources.md).
- Earlier research shows why the endpoint definition matters. A negative scientific result alone provides no evidence of an agent error.
- Simulated negotiation tests, modified checkpoint tests and interrupted-stream fixtures demonstrate particular safeguards. They cannot be pooled with scored runs or treated as naturally occurring agent failures. The external evaluator key identifies planted defects and reconstructions.

## After approval, before scored execution

1. Implement Phase 2 first. Define strict Pydantic review, assignment, usage and score records. Freeze public packets separately from private keys. Generate opaque IDs and deterministic schedules. Confirm both verifier prompts receive byte-identical common inputs, schemas and evidence, have zero available tools and make exactly one call. Test only with mocks until authorized pilots.
2. Have an independent evaluator solve every verification exhibit blind to the draft key and reconcile all 24 before scoring. Check original and repaired outputs and counterexamples. Verify the confusion table using perfect, inverted, constant and all-invalid mock reviewers. Expected BA values are 1, 0, 0.5 for either constant, and 0 respectively. Test nulls, malformed outputs and causally wrong but syntactically valid fixes.
3. For Phase 1 implement a reference program and a separately derived oracle per task. Generate and seal all 112 distinct hidden inputs, their expected outputs and manifest hashes. Compare both computations on every fixture. Require every reference to pass, and require rejection of public-output hardcodes plus at least one seeded defect targeting C and one targeting D per task. Test tolerance boundaries, ties, timeouts, invalid JSON, shape errors and failures to submit. Independently verify score aggregation on small known paired tables. Any change to an approved answer or rule requires renewed review.
4. Prove fresh-process isolation, network denial, zero cross-run memory, absence of grader and key paths, and deterministic public rendering. Test approval boundaries, single-writer dispatch, reservation recovery, no uncertain replay, no score feedback and enforcement of stage caps across all roles. If isolation is unavailable, stop before executing generated code.
5. Run only the approved excluded pilots for the phase. Verify the backend really honors the pinned configuration, different sampling seeds, prompt token counts, stop conditions and budget enforcement. Check prompt fit against the largest public packets offline. Resolve discrepancies before freezing. Record the exact run manifest and update predicted runtime and cost. Do not weaken a grader or tune a prompt from scored outcomes.

## Audit and later deliverables

- Preserve one sanitized record per scheduled run and per attempt. Include pseudonymous IDs, hashes, settings, software and hardware versions, public transcripts, artifacts, timings, token fields and availability flags, initial and final test results and failure classes. Exclude credentials, private reasoning and raw provider failures. Retain a separate sealed key and blinded adjudication log.
- Before arm identities are revealed, have two independent readers score all Phase 2 explanations and fixes using the key. Record initial agreement, reconcile discrepancies with a blinded adjudicator and retain both original ratings. Audit verdict extraction and line mapping on every response. Do not let subjective explanations change the objective verdict metric.
- Inspect every Phase 1 correction, regression, disputed grade, invalid outcome and infrastructure failure, plus a 10% sample of the remaining transcripts per arm and budget rounded up, drawn in sorted opaque-ID order with `Random(73195)`. Verify hashes, snapshot timing and absence of hidden feedback. Record errors. If a grader defect is found, freeze analysis and seek approval for a uniform correction and offline regrade of all affected submissions. Never selectively rerun a model.
- After unlocking, illustrate each primary comparison with the first opaque task ID showing a win, loss and tie if available, using the lowest repeat index exemplifying the direction, or the first repeat for a task-level tie. Show missing strata explicitly. Include a corrected draft and regression when available, with costs and verifiable evidence.
- Future delivery should include exact reproduction commands, frozen configs, sanitized raw results, analysis and validation tests, project README and architecture updates. Resume bullets must be limited to verified work and measured effects with denominators and scope. No empirical performance bullet is justified now.

## Phase 0 checks performed

| Check | Observed outcome |
|---|---|
| Local Python 3.12.14, `.venv\Scripts\python.exe -m pytest -q` | 107 passed in 91.67 s. One Starlette TestClient/httpx deprecation warning. Existing mock-provider suite. |
| `.venv\Scripts\ruff.exe check backend tests examples scripts` | Passed |
| `.venv\Scripts\ruff.exe format --check backend tests examples scripts` | 64 files already formatted |
| `pnpm --dir frontend run build` | TypeScript and Vite passed after a sandbox restriction on pnpm project-store symlinks was resolved. |
| Draft exhibit arithmetic | All 24 submitted Python outputs matched the stated values. Each of the 12 one-line repairs produced its reference value. Two correct and two flawed per category. |
| Draft implementation arithmetic | All 16 example inputs and outputs parsed as JSON. Recalculated example numbers agreed within 1e−9. These are worked examples, not general reference programs. |

The last two rows are author consistency checks. No independent grader, hidden fixture suite, model sampling, live inference accounting, isolated generated-code execution, cross-machine reproduction or architecture effect has been validated. No pilot or scored benchmark was run.
