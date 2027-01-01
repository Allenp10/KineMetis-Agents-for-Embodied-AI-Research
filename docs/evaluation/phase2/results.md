# Phase 2 pilot · two single-pass review procedures

**Stopped after four excluded reviews.** Both procedures returned PASS twice. Both correctly accepted the median computation and missed the factor-of-ten conversion error. Each scored 50% balanced accuracy on these two pilot items. The observed difference is zero percentage points. This pilot cannot distinguish the procedures, establish equivalence, or evaluate agent architectures. No main submission was sent to a model. No Phase 1 or paid requests were made.

[Independent grading form](../blind-review/review.html) · [Plain-text version](../blind-review/review.md) · [Standalone registration](registration.md) · [Exact prompts](prompts.json) · [Freeze record](freeze.json)

## Results and cost

Only the [two excluded inputs](pilot.json) were eligible. Each procedure received the same seed and input within each pair. Order reversed for the second input. Request times include model load.

| Pilot item | Procedure | Verdict | Correct | Input | Output | Total tokens | Seconds | Load seconds |
|---|---|---|---|---:|---:|---:|---:|---:|
| Median | [Generic](observations/A-generic.json) | PASS | Yes | 215 | 71 | 286 | 9.578 | 8.416 |
| Median | [Supervisor](observations/A-supervisor.json) | PASS | Yes | 237 | 109 | 346 | 5.266 | 3.832 |
| Duration | [Supervisor](observations/B-supervisor.json) | PASS | No | 256 | 79 | 335 | 4.547 | 3.444 |
| Duration | [Generic](observations/B-generic.json) | PASS | No | 234 | 105 | 339 | 4.812 | 3.451 |

| Procedure | Accepted correct | Detected flaw | False rejections | Invalid | Truncated | Missing | Tokens | Request seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Generic | 1/1 | 0/1 | 0/1 | 0 | 0 | 0 | 625 | 14.390 |
| Supervisor | 1/1 | 0/1 | 0/1 | 0 | 0 | 0 | 681 | 9.813 |

Combined usage was **942 input + 364 generated = 1,306 tokens**, with 24.203 s in calls and **31.168 s** total session time including checks, release waits and persistence. No hosted charge. The largest request used 346 of 4,096 allowed tokens and at most 109 of 768 output tokens. The supervisor used 56 more tokens overall (+9.0%), including 22 extra prompt tokens per case. Reasoning was disabled. No separate reasoning or cache counts were exposed. Timing is dominated by model loads (19.143 s, about 79% of request time). The longest load was the first generic call. There is no defensible speed ranking here.

A constant PASS reviewer would reproduce both observed verdict patterns. Constant PASS and constant FAIL each score 0.50 on the pilot labels. No inferential test was run on the pilots.

## Difficulty and grading validity

- **Median of five.** Sorting gives [2, 3, 7, 9, 11]. Zero-based index 2 is 7. Both explanations identify the middle element and both verdicts are correct. This hits the pilot ceiling flag, 2/2.
- **Duration conversion.** The mean input is 2,500 ms. Line 2 divides by 100 and produces a mean of 25 s. Dividing by 1,000 gives 2.5 s. Both procedures endorsed the wrong divisor. The generic explanation even mentions the correct unit relationship while approving contradictory arithmetic. This hits the pilot floor flag, 0/2.
- **Interpretation.** Each item had one draw per procedure on the same model. These flags do not estimate difficulty across the main submissions. Since every response was PASS, a tendency to approve is also consistent with the data. No genuine positive detection exercised the live correction pathway.
- **Localization, causal explanation and correction** each scored 0/1 per procedure on the flawed item. Conditional rates among detected flaws are undefined. The two incorrect decisions were ordinary valid responses. No invalidity or missing usage accounted for them.
- **Validation.** An offline check recomputed the median and conversion with standard-library statistics and matched the precommitted pilot truth digest. The checked request/response records reproduce the scores. Mock tests cover strict types, inconsistent verdict fields, malformed and duplicate JSON, missing and truncated responses, tool proposals and timeout handling. All three failure statuses receive zero credit. Independent human validation of the main labels remains pending.

## What was fixed before inference

The [local registration](registration.md) and [manifest](freeze.json) were sealed at 20:42:19 UTC on 31 December 2026. The [session start](observations/start.json) was 20:42:27 UTC. The registration is a local time and hash record, without third-party attestation. The main study has one standalone primary comparison, supervisor minus generic balanced accuracy. Its two-sided exact paired sign-flip test uses whole cases at alpha 0.05, and 20,000 paired case bootstrap draws stratified by truth class provide the 95% interval. No Phase 1 multiplicity adjustment. No primary test on repeated calls as independent cases.

**Prompt audit.** Each system message is the literal common wrapper and one role instruction in [prompts.json](prompts.json). The wrapper addresses untrusted input, the evidence boundary and required JSON fields. The generic instruction requests a correctness review. The supervisor requests independent criterion and evidence checks. Both role texts match the earlier proposal verbatim. Manual inspection found no examples, worked answers, category lists, task-specific checks, case IDs, quotas or conditional hints. Neither system message contained a digit or shared a six-word sequence with the evaluation bodies. The author had seen the cases during design, so this checks content and provenance without claiming independent prompt authorship.

**Input and inference audit.** Inspect the full requests for the median ([generic](observations/A-generic.intent.json), [supervisor](observations/A-supervisor.intent.json)) and duration ([generic](observations/B-generic.intent.json), [supervisor](observations/B-supervisor.intent.json)) pairs. Within each pair removing the system message left equal request objects. Both used the same pinned local Ollama 0.40.26 Qwen3.5 4B Q4_K_M model, no tools, identical sampling settings, seed, budgets, deadlines and load policy. The server reported usage for every call. The pilot checked the settings sent and pinned runtime, without an independent test of internal seed handling or exact tokenizer reconstruction. Input admission used the documented conservative byte allowance. Observed backend counts determine actual usage.

**Isolation audit.** The main answer key was moved outside the repository and its content digest verified after relocation. The previous path was absent. A Windows exclusive lock denied an independent child process a read handle with sharing violation 32 before freezing and again before inference. The controller held that lock through sealing. Neither model was given filesystem access, retrieval, a command dispatcher, prior messages or project memory. Mock tool requests were rejected without dispatch. This tests the actual tool-free review boundary. It does not establish permanent OS separation from other programs under the operator account. The lock was released after the pilot and must be reacquired before any future review session.

## Decisions before any main run

1. **Keep the prompts frozen.** No post-pilot prompt or rubric change was made. Adding a unit-conversion hint would tune the procedure to an observed error. There is insufficient evidence to change tasks, token limits or primary analysis. The live pilot did not validate substantive correction quality. Keep the blinded correction audit.
2. **Keep load time separate in reporting.** Continue to include it in elapsed time and show it separately. Retain the Phase 0 budget envelope for planning pending approval. Extrapolating these two short items to harder submissions would be unreliable.
3. **Complete independent grading first.** The [form](../blind-review/review.html) and [Markdown copy](../blind-review/review.md) have the same 24 shuffled briefs and code blocks, with fresh ordinal positions. Neither contains verdicts, original IDs, keys, category labels or embedded mappings. Save JSON before closing the form. The earlier Phase 0 conversation disclosed some examples. Flag anything recognized in the explanation so prior exposure can be recorded. The packet is blinded, but prior exposure cannot be undone.
4. Reconcile disagreements while blinded to model outcomes. Resolve ambiguities and obtain approval of the final protocol and any changed submissions or labels. Freeze the main manifest and recheck isolation before dispatch. **No full run has been implemented or started by this pilot.**

## Offline reproduction and checks

From the project root use `.\.venv\Scripts\python.exe scripts\check_phase2_pilot.py` to verify content hashes, paired inputs, timestamps, scores and usage without making a model request. Preserve exact file bytes, including LF endings. The [sealed index](observations/end.json) binds the observations, dispatch intents and session start to the freeze record. The [pilot runner](../../../scripts/phase2_pilot.py) has no main-study mode and refuses to reuse an existing observation directory.

- 17 targeted mock and offline tests passed. The complete suite passed 124 tests in 91.08 s with one Starlette TestClient/httpx deprecation warning.
- Ruff lint and format checks passed for 67 files. TypeScript and Vite production build passed.
- The blind form was tested in offline headless Chrome using temporary dummy data. All 24 entries began blank. JSON export/import, reload, progress, next ungraded and 390 px layout passed with no HTTP requests. Browser testing did not run the submission code or assign real grades.
