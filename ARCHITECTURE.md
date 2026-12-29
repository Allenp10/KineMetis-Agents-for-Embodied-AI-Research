# KineMetis · local architecture

One trusted operator, one project per data directory, one FastAPI process with asynchronous task runners. Serve the React build on the same loopback origin. SQLite WAL stores transactional task checkpoints, immutable events, usage, memory and experiments. Numbered SQL migrations run at startup. The event sequence is the SSE cursor. Replaying it never calls a tool.

## Control and evidence
The scheduler orders eligible tasks by priority, checks dependencies and resumes the saved phase. The controller alone selects transitions. Models submit validated plans, one action at a time and structured reviews. A pending action has a durable ID. Check permission and budget before dispatch. Reconcile interrupted operations with a human before repeating. Re-read changed files and recorded process outcomes independently for review. Treat all content as untrusted.

## Standalone experiments
The simulation queue stores recipes as QUEUED records, tied to their own task folders. The scheduler commits a dispatch intent before starting a process. After a crash only untouched queued records are eligible for automatic dispatch. A started or ambiguous job is marked interrupted. The study ID groups independent runs for comparison. No agent loop or tokens are required. The fixed CartPole adapter uses the dedicated CPU Python environment and accepts only controller-built arguments.

## Integration choices
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) offers checkpointing and interrupts. [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) offers tools, tracing and handoffs. A small explicit controller here keeps permission decisions, charging and checkpoints in the same transaction and allows deterministic offline tests. [Codex SDK](https://developers.openai.com/codex/sdk) and [codex exec](https://developers.openai.com/codex/noninteractive) support programmatic engineering, including read-only threads and CLI JSON events. A nested autonomous executor would need its own permissions, reconciliation and metering. Keep it out of the trusted execution path.

## Boundary
Use segregated task directories, deny unsafe paths, filtered subprocess environments and operator approval for arbitrary code. Local processes inherit OS privileges. Use containers or a dedicated machine for untrusted workloads. No physical control adapter. See docs for deployment limits.
