# KineMetis · local architecture

One trusted operator, one project per data directory, one FastAPI process with asynchronous task runners. Serve the React build on the same loopback origin. SQLite WAL stores transactional task checkpoints, immutable events, usage, memory and experiments. Numbered SQL migrations run at startup. The event sequence is the SSE cursor. Replaying it never calls a tool.

## Control and evidence
The scheduler orders eligible tasks by priority, checks dependencies and resumes the saved phase. The controller alone selects transitions. Models submit validated plans, one action at a time and structured reviews. A pending action has a durable ID. Check permission and budget before dispatch. Reconcile interrupted operations with a human before repeating. Re-read changed files and recorded process outcomes independently for review. Treat all content as untrusted.

## Standalone experiments
The simulation queue stores recipes as QUEUED records, tied to their own task folders. The scheduler commits a dispatch intent before starting a process. After a crash only untouched queued records are eligible for automatic dispatch. A started or ambiguous job is marked interrupted. The study ID groups independent runs for comparison. No agent loop or tokens are required. The fixed CartPole adapter uses the dedicated CPU Python environment and accepts only controller-built arguments.

## Research rounds

One task checkpoint carries the paired protocol, ordered run IDs, public agent messages and measured results. The same scheduler dispatches one fixed GridWorld process at a time for each round. Each launch gets a durable intent. The verifier reads the recorded checkpoints before analysis and again before local publication. The controller owns the score and compares all pairs, including poor returns. Missing evidence prevents publication. A finite list of additional rates and a single optional confirmation can extend the protocol. The same budget covers all phases. A specialist review cannot expand the approved list. Export revalidates archived stages and reads only the fixed artifacts in each recorded run. Optional hosted keys are held only by the controller instance and are separate from settings, task state and event records. See [research protocols](docs/RESEARCH.md).

## Operator CLI and MCP

The operator CLI and MCP gateway share a loopback HTTP client. Only the controller reads and writes the scheduler database. MCP exposes a strict subset of operator actions via stdio. The launch options select the role and, optionally, an engineer grant for one fixed offline protocol. Migration 005 records consumed grants before task creation. An interrupted dispatch leaves its grant consumed. Neither the MCP client nor the server retries a failed submission.

The budget manager checks task, project, UTC day and role totals for every model attempt, including pending allocations. The two accounting roles are worker (engineer) and supervisor. Saved limits share the existing settings record. A revision prevents older settings forms from overwriting newer limits. The ledger uses the recorded role to include historical calls and interrupted reservations across restarts. See [operator commands](docs/MCP_CLI.md).

## Negotiation and compute accounting

Research negotiation is a typed challenge, response and resolution sequence on verified GridWorld evidence. The engineer may answer twice. The supervisor's acceptance is advisory until the controller verifies the seed and aggregate outcome. A journal digest binds the recorded exchange to its comparison, analysis and measurements. The controller verifies that binding at publication and archive export, including all screening stages. Negotiation cannot add experiments or change the selection rule.

Engineering tasks may opt into negotiation during REVISION_REQUESTED. The engineer accepts, counters or escalates. A counterproposal triggers one supervisor ruling. Each exchange is recorded with the revision and most recent evidence references. The accepted direction enters the agent prompt. Tool permission checks, independent evaluation and final review remain in effect.

Migration 006 adds a per-task execution ledger. The scheduler opens a span before each active dispatch or experiment, checkpoints elapsed monotonic time during long jobs and closes it on return, error or cancellation. The experiment execution span is separate from the dispatch that queued it. A LIBERO span starts after the GPU approval and capacity gates. It measures the managed slot until the benchmark returns. A restart marks open spans interrupted at the most recent persisted duration. The ledger never schedules work. See [compute accounting](docs/MCP_CLI.md#compute-accounting).

## Simulation and policy evidence

The scheduler dispatches `reach_study` tasks to `arm_study.tick`. The task stores its seed, budget, target allocation, decisions and evidence hashes in the existing SQLite task record. The scheduler commits each batch intent before launching the fixed local runner. The pure Python `arm_protocol` module ranks candidates, checks forward kinematics and evaluates the frozen comparison. The evaluator reconstructs choices in order from the recorded batches before publication and again during export. The export includes the same module as a standalone command. A stopped or ambiguous study has no automatic retry. A failed statistical rule is a completed study with a recommendation to retain the baseline.

Migration 003 creates the append-only policy index. Checkpoints remain in task directories. Downloads use the recorded size and hash. CartPole retains the best validation weights in memory for a paired held-out check and never deserializes a user archive in the server. The browser can also request a fixed MuJoCo benchmark, a Linux environment check or one explicitly confirmed LIBERO simulation. These operations take no model-supplied arguments. LIBERO uses a GPU capacity check, a session-bound approval and an exclusive Linux lock. An interrupted benchmark stops for human review. See [Simulation Lab](docs/SIMULATION.md).

## Memory and recovery

Migration 004 indexes memory by time. The dashboard loads the latest 24 notes and queries older pages separately. The operator may annotate a task summary with a linked note. Editing the annotation cannot change the source summary. Model prompts for ordinary tasks use relevant role-visible notes as untrusted context. Fixed protocols exclude them.

Simulation progress comes from an allowlist of milestones. The Linux runner emits a completion record only after a successful evaluation process and an evidence file. The controller checks the recorded seed, task index and digest against the expected task and the episode counters. Inspection is read-only and cannot promote interrupted jobs. Archive export only includes the fixed artifact list and validates checksums before sending bytes.

## Integration choices
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) offers checkpointing and interrupts. [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) offers tools, tracing and handoffs. A small explicit controller here keeps permission decisions, charging and checkpoints in the same transaction and allows deterministic offline tests. [Codex SDK](https://developers.openai.com/codex/sdk) and [codex exec](https://developers.openai.com/codex/noninteractive) support programmatic engineering, including read-only threads and CLI JSON events. A nested autonomous executor would need its own permissions, reconciliation and metering. Keep it out of the trusted execution path.

## Boundary
Use segregated task directories, deny unsafe paths, filtered subprocess environments and operator approval for arbitrary code. Local processes inherit OS privileges. Use containers or a dedicated machine for untrusted workloads. No physical control adapter. See docs for deployment limits.
