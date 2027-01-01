# Delivery checkpoints
1. Run the offline planning → file → command → revision → approval flow through the API, event stream and dashboard.
2. Integrate configurable streaming providers and exercise usage, budgets, invalid output, retries and timeouts with fixtures.
3. Extend the tool registry with engineering, Git, research and memory. Test permissions and workspace boundaries.
4. Run independent seeded simulation jobs with checkpoints, metrics and reproduction. Test cancellation.
5. Finish the dashboard, inspect rendered pages, verify recovery and document launch, API, deployment and limits.

## Research controller roadmap

P0 covers the centralized budget manager, role limits, CLI and permissioned MCP tools. See [operator controls](docs/MCP_CLI.md).

P1 implements [evidence negotiation](docs/RESEARCH.md#evidence-negotiation), engineering counterproposals and [GPU and wall-clock accounting](docs/MCP_CLI.md#compute-accounting). Budget-aware research planning and automatic budget allocation are excluded.

Update PROGRESS.md at milestones. No paid calls during development.
