# Research rounds

## Evidence negotiation

The dashboard enables **Negotiate the evidence before publishing** for new comparisons. The CLI and API opt in with `--negotiate` or `"negotiate": true`. Existing studies keep their own protocol.

1. A supervisor challenges the analysis using a measured seed. The controller looks up the actual paired difference. The offline reviewer selects the seed farthest from the mean.
2. The engineer must cite that seed and state the measured overall direction. The engineer can defend the interpretation, amend it or escalate.
3. The supervisor may accept, request a revision or escalate. One revision is allowed. An invalid seed, contradictory accepted direction, escalation or a second unresolved challenge stops publication for human review.

Each comparison and confirmation has its own exchange. The original analysis remains available alongside the response and ruling. Before publication and export the controller replays the checkpoints and verifies the accepted exchange against the journal. It checks structured claims and evidence references. An operator should still read the interpretation for unsupported prose.

To reproduce the three-comparison offline exercise, run the following from the project root against the updated controller.

```powershell
.\kinemetis.cmd research run --negotiate --panel --rates 0.7 --replicate
```

This screens 0.3 and 0.7 against 0.1 on seeds 11, 22 and 33 and confirms the strongest candidate on seeds 34, 35 and 36. Each arm retrains in each comparison.

## First run

1. Open **Research Center**. Leave the model checkbox clear and choose **Run one round**. This works with custom commands and hosted access disabled. The default runs six local CPU training processes sequentially. Each process produces fresh policies.
2. Follow **Plan → Design → Train → Verify → Analyze → Challenge → Respond → Resolve → Review → Publish**. Publish means the report is recorded locally. Open **Task details** for task controls and the report. **History** records the process and evidence. **Experiments** shows each run.
3. Inspect **Verified comparison**, use the policy replay slider, then export the Markdown report and **Evidence JSON**. Download the selected policy or inspect all files under **Code & artifacts**. Source copies and Q tables are in the task's runs directory.
4. Use **Prepare fresh seeds** to set up a linked replication or **Repeat this pair** to reuse the current pair with the installed code. Compare trainer and verifier hashes and Python versions when interpreting differences. A manually prepared follow-up needs a fresh launch.

## Bounded follow-up rounds

Expand **Automate follow-up rounds and specialist reviews**. A study can include up to four candidate rates and one confirmation. For example, this request screens three candidates, then tests the highest scoring candidate on seeds 34, 35 and 36.

```json
{"candidate":0.3,"rates":[0.6,0.8],"seeds":[11,22,33],"replicate":true,"panel":true}
```

The scheduler trains both arms from scratch on every comparison, including the baseline. A supervisor can prioritize a remaining rate from the submitted list. Ties select the first tested candidate. Even the highest score may be below the baseline. Confirmation tests the selected pair once on disjoint seeds. Its score is reported separately to avoid combining selection and confirmation evidence. Without confirmation the final comparison is the last screened pair. Earlier results stay in the evidence export. The paired return chart shows the mean change and each seed's result. A linked follow-up copies the parent's measured result, compares protocol and runtime, and flags overlapping training seeds. This comparison uses the stored parent summary. Export the parent separately to recheck its source files.

Enabling the panel adds a statistical audit by the supervisor and a critical review by the engineer. These are two additional assignments for the same pair. They use scripted responses offline. With models enabled, the panel brings the base count to six responses per comparison. Negotiation adds up to five more responses before configured retries. One set of token and dollar limits covers the entire study. A supervisor escalation or a failed evidence check stops the sequence. Earlier checkpoints are checked again before publication.

## What the scores mean

Use **Verify & export ZIP** for a portable copy of a completed study. It includes the report, structured evidence, per-run metrics, trainer copies, Q tables and SHA-256 checksums. The controller replays all comparisons at export and refuses changed evidence. The checksum list detects accidental changes after export. It has no digital signature.

The fixed protocol changes only the learning rate. Training starts at cell 0 on the same 6×6 map for both arms. Each arm uses the same list of one to six distinct training seeds. A greedy rollout earns 20 on reaching the goal and loses one per other move, with a 60-move timeout.

- **Final** is return from cell 0 using the last checkpoint. **Best** is the larger of the two saved checkpoints' returns from cell 0. Ties select the earlier checkpoint.
- **Alternate** averages the final policy's return over the 30 legal nonterminal starts other than cell 0. These positions may have been visited during training. **Goals** counts successful starts.
- **Mean change** averages the paired candidate minus baseline differences across training seeds. SD is the population standard deviation of these differences. One seed cannot establish variability. Ties and declines are valid findings. The comparison describes one map and does not establish performance on new maps or robots.

The verifier checks process exit, configuration, trainer copy, both recorded hashes and Q-table dimensions. It recomputes validation return and success independently, then evaluates the alternative starts. It rechecks the evidence before recording the report. The task pauses for human inspection if a run is incomplete or inconsistent. Inspect uncertain operations before starting a new round. A cancelled or interrupted process is never automatically rerun. Pause takes effect between phases and an already launched simulation may finish.

## Project memory

Open **Memory** and search by task ID or terms from a result. Filter by source and scope, then choose **View source task** to inspect the underlying experiment. Task summaries are read-only in Memory. **Add linked note** saves your interpretation separately. Open-ended agent tasks can receive up to four relevant notes visible to their role. Fixed research rounds exclude project memory from the model request and use the approved study evidence. Simulation benchmarks run without language models.

## Optional models

Follow [provider setup](PROVIDERS.md). Select **Use models from Settings** and review the budget and disclosure. The supervisor states a hypothesis, the engineer describes the protocol, the engineer analyzes recorded measurements and the supervisor checks the analysis. The base flow uses four structured responses. Negotiation adds up to five per comparison, plus any configured retries. These roles only advise on the fixed round. The scheduler owns execution, measurements and the final decision. A supervisor escalation leaves the evidence available for inspection.

An authenticated `POST /api/research` with `{}` uses offline defaults. Example body for a shorter offline round:

```json
{"baseline":0.1,"candidate":0.3,"episodes":100,"seeds":[11,22],"configured":false}
```

A configured round uses `configured=true`, `budget` in tokens and `dollars` as the estimated spend limit. Use `parent` for an earlier verified round's task ID.

## Agent-led experiments and existing projects

For an open-ended objective, choose **New experiment**. Pick the initial workspace and a required experiment. The mock pair only runs its GridWorld fixture. A custom experiment needs configured models and an approved runner with dependencies already available. An approved training or evaluation program must emit one JSON object per line with numeric `step` and final `evaluation`. The dashboard verifies the task, run mode, successful exit, numeric metric and optional minimum against the stored record. Only GridWorld also has independent policy replay. Always review the implementation and dataset before interpreting custom scores.

The ordinary task API accepts an optional field such as `"evaluation":{"mode":"evaluate","minimum":475}`. Supported modes are `grid`, `evaluate` and `train`. A missing measurement or a failed threshold prevents automatic acceptance and completion by override. Each revision needs evidence from that revision.

For an existing SmolVLA preparation task, **Continue supervisor revision** keeps the plan and feedback when a supervisor has requested a human decision on a revision. Keep any existing no-paid-API constraint in force. [Simulation Lab](SIMULATION.md) provides a separate fixed LIBERO evaluation. The benchmark has its own evidence and cannot mark an earlier task complete. A failed episode may legitimately score zero.
