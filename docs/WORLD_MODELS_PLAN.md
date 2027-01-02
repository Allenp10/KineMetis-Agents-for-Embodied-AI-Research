# KineMetis world models pivot: review, plan and Codex goal

Parts 1 to 6 were written on 31 December 2026, after reading this repository and checking the upstream papers, model pages and licences linked below. No model had been downloaded and no V-JEPA 2 or LIBERO run had been made, so what they say about the state of the project is out of date. [PROGRESS.md](../PROGRESS.md) records what has happened since. Anything marked *estimate* is arithmetic, not a measurement.

**How to use this file.** Part 0 is the current goal, status and order of work. Parts 2 to 4 are the detailed specification. Part 5 is the original Codex goal, kept as history. An earlier draft, [WORLD_MODELS_CODEX_GOAL.md](WORLD_MODELS_CODEX_GOAL.md), is unchanged. Where the two disagree, follow this file. Part 6 lists the differences.

**Design brief (your point 7).** Keep the existing multi-agent infrastructure, but change what it researches. Part 2 applies this.

---

## 0. Goal, status and gaps (2 January 2027)

**Read this first. Where it disagrees with a later part, this part wins.** Part 5 is the original Codex goal and is now history.

### The goal

> **You give KineMetis one question about world models and a GPU limit in the evening. By morning it has run the studies itself and left a checked report, even if the answer is "no improvement".**

A report counts as checked only if code outside the agents' control computed the scores, separate code recomputed them, and any claimed win held on data that was not used to find it.

**Not part of this goal:** the online demo, the six-page navigation, closed-loop planning (M3), full tasks (M4), real robots, and agents that change scoring, data splits or the test set. The first four can come later. The last never should.

### Where it stands

| Research step | GridWorld | World models |
|---|---|---|
| Choose a question | Person | Person |
| Design | Agents may reorder a fixed list of learning rates | Shared. A person picks what to compare and may fix any setting. The agents debate the plan before training and may choose the settings left open, within limits in `datasets.py` that code enforces. The scripted agents only shorten the training. |
| Train and score | Automatic | Automatic. It resumes from its checkpoint after an interruption. |
| Recheck | Automatic | Automatic, twice. `verify.py` recomputes every score from the saved forecasts. Then the app recomputes the errors and the decision with its own code, before the debate and again before publishing. |
| Debate and finding | Automatic, scripted replies by default | Automatic, always with the debate. Scripted replies only. |
| Tell luck from a discovery | The chosen rate can be tested again on fresh seeds | Campaigns: a fixed number of tries, one repeat on kept recordings, and test recordings that code opens once. Made-up data only so far, because LIBERO has no second prepared task. |
| Choose the next study | Missing. The suggestion is text that nothing reads. | In a campaign, the controller works through the ideas that a person listed. Nothing comes up with new ones. |

### Should the orchestration change?

**Keep the core: one controller, one database writer, two agent roles, and code that owns the scores.** More agents would not fix what is missing. Change these five things:

1. **The engineer proposes and the supervisor challenges, before any GPU time is spent.** Today the supervisor writes the hypothesis and also gives the final approval, so it reviews its own question. The challenge comes only after training. **Done for world models.**
2. **Agent choices must drive the run.** Today the hypothesis and the engineering plan are saved as text. The runner never reads them. Agents affect a GridWorld round only by choosing which approved rate goes next, or by stopping it. **Done for world models:** the encoder, past frames, training length and amount of data in an agreed plan are the ones that run.
3. **One study contract.** General tasks, GridWorld rounds, the world-model review, the arm study, benchmarks and the seed queue each have their own path through the controller. A new study type should supply five things: allowed settings, jobs to run, a verifier, an outcome and a report. World models use it first. GridWorld follows once it works. The others stay as they are. **Done for world models**, in `study.py` and `world_study.py`.
4. **A campaign above the study.** It holds the question, the limits, the list of every attempt and the stop rules. It is controller code, not a third agent. **Done for world models**, in `campaign.py` and `rules.py`.
5. **Recovery without a person, where that is safe.** Today an interrupted run always waits for a human. A training job may resume by itself only from a saved checkpoint whose hash and settings match. Everything else keeps the current rule. **Done for world models**, at most three times per job.

### MCP server and CLI

Checked on 1 January 2027 on Linux, with a live controller and scripted agents. The problems listed below were found in that check.

| | Works when exercised | Used today |
|---|---|---|
| **CLI** | Yes. Budget, study and status commands ran, and a debated GridWorld study completed. | By hand only. Nothing in the app calls it. |
| **MCP server** | Yes. Claude Code connected to it. The bundled client ran a study, and reusing its one-time grant was refused. | No. Nothing in the repository uses it, and the agents do not go through MCP. On the operator's computer it is not in Codex's main settings, and the main project history (28 to 31 December) has no MCP study. |

Problems found:

- **A GridWorld study started over MCP skips the debate.** So does the CLI, unless `--negotiate` is given. The dashboard turns it on by default. World-model studies always have it, however they start. GridWorld is open.
- **Neither could start a world-model study.** Fixed. Both can start one, or a campaign, and follow its jobs, GPU time and progress. Reviewing the saved result again still takes the dashboard.
- **MCP returned scores but no explanation.** Fixed for world models: both now return the finding in one sentence, the outcome, the 95% range and whether the data is made up. That sentence is written by the controller. Agent statements stay out.
- **A stopped controller gave a vague message.** Fixed in both.

The agents should stay off MCP. They run inside the controller, where permissions and budgets are checked. MCP is for outside assistants that watch or start a campaign.

### The five steps, and what counts as done

| Step | Done when |
|---|---|
| **1. A world-model study the app runs itself.** Finishes M1. | One request takes a study from proposal to saved finding with no other command. Killing the job halfway resumes it from its checkpoint. A changed file or a wrong number blocks the finding. It works from the dashboard, CLI and MCP, with the debate always on. Proved first with a small synthetic dataset, then by reproducing the existing three-seed result. |
| **2. Real choices for the agents.** Most of M2. | Encoder, history, training length and amount of data are settings with limits that code enforces. Changing one in a proposal changes the run. DINOv2 and V-JEPA 2 are compared over three seeds with the same rules. |
| **3. Protection against lucky results.** | Every attempt is recorded, including failures. A planted useless idea, tried many times, is not reported as a win. A win must repeat on recordings that the search never used. Only code can open the test set, once per campaign. |
| **4. The overnight loop.** | One campaign of at least three studies runs with no input after the start, stays within its GPU and money limits, survives one forced restart and writes a report that includes what failed. |
| **5. Agents that write model code.** | New code runs isolated, with no access to scoring, splits or test data. It must pass the leakage tests before it gets GPU time. |

Each step starts only when the one before it is done.

### Step 1 status (1 January 2027)

**Done.** It was proved on made-up data first, with real training and a real controller. Then one request reproduced the three-seed result on the GPU in 137 minutes, and all four parts of the rule below held. The six models came out exactly the same as the originals, down to the last digit. Details are in [PROGRESS.md](../PROGRESS.md).

That shows the app can be trusted to run this study. It is the same calculation again, so it adds no new evidence about world models.

**The rule, fixed before the run.** It used seeds 0, 1 and 2 and 2,000 updates, the same as the original, with the same random draws. Step 1 is done if all of these hold:

1. One request leads to a saved finding. An interruption is fine if the study handles it by its own rules.
2. The outcome is the same: the real-action model wins in every seed and the 95% range of the lead excludes zero.
3. Each of the six bowl errors at 10 steps is within 1.0 mm of the original (11.03, 11.27 and 10.81 mm with real actions, 15.02, 16.32 and 15.40 mm with shuffled ones).
4. The average lead is within 0.5 mm of the original 4.55 mm.

If 3 or 4 had failed, the result would have been reported as it was and the cause found before step 2.

### Step 2 status (2 January 2027)

**Done. There is no clear winner between DINOv2 and V-JEPA 2.** Once DINOv2's features were ready, one request ran the whole study in 1 hour 53 minutes. At 25 steps the model using DINOv2 is wrong by 12.5 mm and the one using V-JEPA 2 by 13.0 mm. DINOv2 has the lower error in one seed of three, and the 95% range of its lead is -0.8 to 1.8 mm. Details are in [PROGRESS.md](../PROGRESS.md).

- **What it answers.** On this task, for prediction, the choice between these two encoders matters no more than the luck of a training run. It rules out a large difference. A lead of about 1 mm could have been missed.
- **What it leaves open.** Other tasks, changes of camera, lighting and objects, and planning. V-JEPA 2 saw one picture at a time, not video.
- **Settings.** A study compares two versions of a model that differ in one setting: actions, encoder, past frames, training length or amount of data. The controller checks every value against its limits, and refuses a plan that goes outside them or changes something you fixed.
- **Agents.** Whatever you leave open is theirs to choose, and the finished models have those settings. The scripted agents still only shorten the training. A live model that uses the other choices belongs to step 4.

**The rules for the encoder comparison, fixed before any DINOv2 score existed:**

1. **Question.** Does a world model predict the moving bowl better with DINOv2 than with V-JEPA 2? DINOv2 is the candidate. Both are ViT-L models, and both see the same pictures, scaled to their own input size.
2. **Same treatment.** Real actions, three past frames, 2,000 updates, all 34 training recordings and seeds 0, 1 and 2. Starting weights and training moments are the same. If the GPU limit forces shorter training, both get shorter.
3. **Main measure.** Bowl error 25 steps ahead while the bowl moves, per axis, on the eight validation recordings. Errors at 1, 5 and 10 steps are reported but do not decide.
4. **Decision.** One encoder is better only if it has the lower error in all three seeds and the 95% range of its average lead excludes zero. The rule is the same in both directions. Otherwise the answer is "no clear winner".
5. **Position reader.** Each encoder gets its own, made in the same way before any world model is trained: three small networks, averaged, that learn from the same training recordings and the same 2,040 extra simulator pictures. The design was chosen with V-JEPA 2 and training recordings only. It is not changed after DINOv2 is scored.
6. **What a win would mean.** The errors cover predicting features and reading positions from them together, because each encoder needs its own reader. Each reader's own error is reported next to the result, and the finding says whether the gap between the two readers is enough to explain the whole lead. If it is, the result is not evidence of better prediction.

**By these rules:** neither encoder is better. Nothing was changed after DINOv2 was scored. At 25 steps the two readers are nearly equal, at 8.2 and 8.3 mm, so they neither made nor hid a lead.

### Step 3: protection against lucky results

**The protections work on made-up data (2 January 2027). Real recordings come next, after your review.** The aim is that KineMetis cannot report luck as a discovery. It can now run a whole campaign from one request. Details are in [PROGRESS.md](../PROGRESS.md).

**The rules of a campaign, fixed on 2 January 2027 before any campaign ran.** A campaign asks one question and tries one or more ideas on the same recordings.

1. **A try** is one full study: two versions, with three training runs each. Every try uses seeds that no other try uses. It *looks better* only if the new version has the lower error in all three runs and the 95% range of its average lead, resampling whole recordings, is above zero. Single studies already use this rule.
2. **Every try counts.** The number of tries is fixed at the start. Failed, stopped and cancelled tries stay in the list and in the report. They are not replaced.
3. **One repeat.** After the last try, the one with the highest lower end of that range goes on. It runs again with the same settings and three new seeds, on a second set of recordings that no search may use. It must look better again by rule 1. If no try looked better, the campaign ends without a repeat.
4. **The sealed test set, once.** Only if the repeat holds does the controller open the test recordings of the second set. The six models from the repeat are scored on them, and must look better again by rule 1. No agent, page or command can open them, and the database refuses a second opening for the same campaign.
5. **Luck in training.** With the lead averaged over the second set's validation and test recordings, its 95% range across the three training runs must be above zero.
6. **A win is confirmed only if 3, 4 and 5 all hold.** Otherwise the report says "not confirmed" and names the check that failed. There is no second repeat. If the repeat ends without a result, the win stays unconfirmed.
7. **Stopping early.** The GPU limit covers the whole campaign, and time for the repeat is set aside first. If another try no longer fits, the search ends. Three tries in a row without a result pause the campaign.

A single study can only say that something *looks better*. "Confirmed" is a word for campaigns.

**What these rules are worth.** *Simulated*, with eight recordings and the spread between seeds and recordings seen in the encoder comparison:

| | A try looks better | The campaign confirms it |
|---|---|---|
| Useless idea, 1 try | 5% | Under 0.1% |
| Useless idea, 20 tries | 42% | 0.1% |
| Useless idea, 20 tries, if training were mostly luck | 93% | 2.4% |
| True lead of 1 mm, 1 try | 39% | 4% |
| True lead of 2 mm, 1 try | 84% | 50% |
| True lead of 3 mm, 1 try | 99% | 92% |

So a confirmed win can be trusted, but a real lead of 1 mm will usually be missed. More recordings or more seeds would find more of them.

**The protections count as done when four things hold on made-up data.** These were fixed together with the rules:

| What had to hold | Result |
|---|---|
| 1. A useless idea is tried several times in the real app, with seeds picked so that at least one try looks better by luck. It is not reported as a win. | **Held.** The second of three tries looked better by 4.7 mm (95% range 3.2 to 6.4). The repeat found -0.3 mm (-2.9 to 2.6), so the answer was "Not confirmed" and the test recordings stayed closed. |
| 2. At least 1,000 campaigns of 20 tries are put together from small models that were really trained on a useless idea. At most 2.5% of them confirm it. | **Held.** 2,000 campaigns from 1,800 trained models confirmed it in 0.1% of cases, and in 0.25% with the other version as the new one. In 39% and 61% of them, the search had found a lucky try. |
| 3. An idea that does help is confirmed, and the test set is opened exactly once. | **Held.** It led by 19.2 mm in the search, 24.3 mm in the repeat and 27.5 mm on the test recordings. The permanent record shows one opening. |
| 4. No page, command, MCP call or agent can use the second set or open the test set. | **Held for everything KineMetis offers.** Tests try the page, the command line, MCP, the file browser and an agent's plan, and all are refused. A person who edits the database or runs the research code by hand can still get around it. |

**One rule became stricter while building.** Training is exactly repeatable, so running a lucky study again with the same seeds and repeating the copy would have given the same luck a second chance. A campaign now refuses to start if one of its tries shares its settings and any seed with a try that was already repeated.

**What is left of step 3.** All figures are *estimates* from steps 1 and 2, and everything here waits for your review.

| Part | Time | Needs |
|---|---|---|
| Write the step that opens LIBERO test recordings, and test it on made-up data and on training recordings | About 1 hour | No GPU and no downloads |
| Download two more LIBERO bowl tasks, one for searching and one kept for confirming | A few minutes | 1.0 to 1.5 GB, free, Apache 2.0 licence |
| Prepare both for V-JEPA 2 and DINOv2 | About 1 hour, up to 4 if the GPU runs hot | GPU, 13 GB of disk |
| Confirm a known win, real against shuffled actions, on a new task | About 2 hours | GPU |
| Optional: repeat the encoder comparison on both new tasks. With three times the recordings, a 1 mm lead would be found about seven times in ten instead of one in three, if the tasks behave alike. | About 4 hours | GPU |

**The first campaign on real recordings, fixed on 2 January 2027 before either new task was downloaded.** You approved this part the same day, except for the optional line.

- **For searching:** `plate_ramekin`, the task "pick up the black bowl between the plate and the ramekin and place it on the plate". Any study may use it, like the first task.
- **Kept for confirming:** `next_to_plate`, the task "pick up the black bowl next to the plate and place it on the plate". It is the second set of both other tasks. Only the repeat of a campaign may use it. Its eight test recordings stay sealed until such a repeat holds.
- **The campaign** repeats study `1940d353ac4a`, in which real actions beat shuffled ones on the first task. The repeat has the same settings, new seeds 3, 4 and 5, and a limit of 260 GPU minutes.
- **What counts:** rules 3 to 6 above, unchanged. If the lead does not hold on the new task, the answer is "not confirmed", and it is reported in the same way.
- **What could change this:** both tasks must pass the same robot data checks as the first one. A task that fails them is replaced by another LIBERO bowl task, before any world model sees it.

### Known gaps

| Gap | Why it matters | Fix in |
|---|---|---|
| Weights, features and forecasts exist only on one laptop | Losing the drive loses the evidence. Each study's models can be rebuilt exactly in about two hours, but only from the prepared pictures and features. | Now, once you choose a second place |
| **The bowl reader still limits small differences.** Even on the true future image it is wrong by 8.2 to 8.3 mm, down from 10.0. The world models are wrong by 12.5 to 13.0 mm at 25 steps, so a better encoder has about 4.5 mm to gain. | A lead of a millimetre or two can come from the reader. At 1 step, and for the arm, nearly all of it did. | Partly fixed. More tasks and cameras would help next. |
| LIBERO has no second set of recordings yet, and no code opens LIBERO test recordings | Campaigns refuse real recordings until both exist | Step 3, next part |
| Kept recordings wear out | Every campaign that repeats something on a second set makes that set a little less fresh. The form and the report count earlier uses, but nothing limits them. | More tasks, over time |
| The dashboard sends about 22 KB for every finished study, each time it refreshes | 262 KB after a campaign of eight tries. Hundreds of studies would make the page slow. | Before step 4 |
| Eight validation recordings of one task | Enough for the large effect of the actions. The encoder comparison would find a 2 mm lead about four times in five, but a 1 mm lead only about one time in three. *Estimates.* | Step 3 |
| The recheck allows 1.5 mm of rounding between the GPU and the processor. The encoder comparison reached 0.94. | A false alarm would block a good study, and could waste a night | Before step 4 |
| GitHub lists two known vulnerabilities in the research code's packages: `transformers` 5.22.2 (high, fixed in 5.25.0) and Pillow 13.0.0 (moderate, no fix yet) | Not urgent, because KineMetis uses neither affected feature. A newer `transformers` could change features slightly, so they must be compared before and after. | Step 3 |
| Scripted agents cannot think of anything | The loop would run, but not do research | Step 4 |
| The laptop gets hot, and cooling pauses take time. The same kind of study took 2 hours 18 minutes one day and 1 hour 53 minutes the next. | Three or four studies of that size in a night | Step 4 limits |
| An agent model and training cannot share the 8 GB GPU | They must take turns, or the agents use a hosted model | Step 4 |

Closed in step 1: GitHub's checks now lint and test the research code and run three practice studies. `verify.py` recomputes every reported error, including arm, still-bowl and feature errors. The robot data check passes or fails, and a study on real recordings refuses to start training without a pass.

### Decisions for you

| Decision | Recommendation | Needed by |
|---|---|---|
| A second place for the trained models and forecasts, 0.3 GB. The prepared pictures and features are another 6 GB. | An external drive or your own cloud storage. They are not on GitHub. | Now |
| Download more LIBERO tasks (0.5 to 0.8 GB each, about 7 GB once prepared for both encoders) | Yes, at least two more, one kept only for confirming wins | Now |
| Approve each GPU run, or each campaign | Each campaign, with a fixed limit. Until you decide, every GPU run still needs your approval. | Step 4 |
| Laptop or rented cloud GPU | The laptop for step 3. Its memory is enough, and a study takes about two hours. Look again before step 4, when a night needs many studies. | Step 4 |
| Hosted or local model for the agents | Test both on one finished study with a planted error, then choose | Step 4 |

---

## 1. Is the pivot viable?

**Yes, with a narrower first experiment.** The visual demo, the V-JEPA 2 encoder and the prediction-error study should fit this machine. Full-task planning on LIBERO with a small world model probably won't work at first, so it should not be the first headline result.

### What the literature already says about your question

You asked how the quality of visual representations affects planning and generalization. Two recent papers give opposite answers:

| Study | How the encoder was used | Result |
|---|---|---|
| [JEPA-WMs, Meta FAIR](https://arxiv.org/abs/2512.24497) | Frozen encoder, learned dynamics, **planning** | DINO encoders had "a clear advantage" over V-JEPA and V-JEPA 2, all at ViT-L size |
| [V-JEPA Policy](https://arxiv.org/abs/2609.37250) | Frozen encoder, **learned policy** | V-JEPA 2 ViT-L beat DINOv2 ViT-L: 96.9% vs 94.9% on LIBERO, 74.2% vs 67.0% on LIBERO-Plus |

The first did not test LIBERO. The second did not test planning. That leaves a specific gap that suits this project:

> **Which frozen encoder, V-JEPA 2 or DINOv2, gives more accurate and more robust world-model prediction and planning under LIBERO-Plus shifts?**

I recommend this as the first research question. It does not assume that V-JEPA 2's policy-learning advantage carries over. Either answer is informative. It needs DINOv2 as a comparison arm, because V-JEPA 2 alone cannot show whether representation quality matters.

### The main risks

1. **Planning may score zero everywhere.** In [SAGE](https://arxiv.org/abs/2607.17973), a plain latent world-model planner scored **0%** on full LIBERO episodes. Reaching 48.7% and 58.0% took learned subgoals, a learned action prior and 8,000 training trajectories per scene. LIBERO normally supplies about 50 demonstrations per task. If every arm scores zero, the generalization gap is also zero and says nothing. Start with short-horizon goals and use a floor check before spending compute.
2. **The GPU path has never finished a run.** [PROGRESS.md](../PROGRESS.md) records that the only live LIBERO evaluation stopped without a result. Get one existing SmolVLA episode through first. Otherwise, new model bugs and old environment bugs will look the same.
3. **Small studies can't separate the arms.** With 36 episodes per condition and 30% success, the 95% interval is about ±15 points. Detecting 30% vs 45% needs roughly 160 episodes per arm per condition (*estimate*, 80% power, independent episodes).
4. **Disk is tight.** The C: drive had about 62 GB free and was 94% full.

### What fits on this machine

RTX 3070 Ti Laptop with 8 GB (about 6 GB free when checked), 16 GB RAM, Ubuntu on WSL2.

| Item | Size | Note |
|---|---:|---|
| [V-JEPA 2 ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) weights | 1.3 GB | Download `model.safetensors` only. The repository also holds a 5.1 GB original checkpoint. |
| [DINOv2 ViT-L](https://huggingface.co/facebook/dinov2-large) weights | 1.2 GB | Comparison arm |
| LIBERO demonstrations | 0.6 GB for one task, 6.2 GB for Spatial | |
| [LIBERO-Plus assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main) | 6.4 GB zipped | Needs more room to extract |
| Cached features, 256 tokens per frame | 3.1 GB per task, 33 GB for Spatial | *Estimate*, per encoder, one camera, 16-bit |
| Cached features, pooled to 64 tokens | 0.8 GB per task, 8.3 GB for Spatial | *Estimate*. Use this by default. |

Training the encoder is out of scope here. So is the official V-JEPA 2-AC model, which uses the 1B-parameter ViT-g encoder and was trained on a different robot setup.

### Honest view of the current app

**Keep**

- The evidence discipline is the strongest part: intent is saved before launch, files are hashed, results are recomputed independently, and uncertain runs are never replayed. Few research dashboards have this.
- The code is healthy. All 123 tests, Ruff lint, the TypeScript check and the production build passed during this review.
- The adaptive reach study reported a result that failed its own decision rule. Keep that attitude.

**Change**

- **Most of the work is uncommitted.** 43 modified files and 69 new ones exist only in the working folder, including the whole Simulation Lab. Commit before any redesign.
- **The app is broad but scientifically thin.** It has 13 sidebar pages, negotiation, review panels, budgets and an MCP server. Most of that supports experiments on a 6×6 GridWorld or a two-link arm.
- **Supervisor approval is not verification.** In your own pilot, both review procedures approved a factor-of-ten unit error. Keep the supervisor, but have code recompute the numbers before it reviews them.
- **New experiment types are hard to add.** Job types are fixed strings checked in several places ([benchmarks.py:36](../backend/benchmarks.py#L36), [engine.py:142](../backend/engine.py#L142), [evidence.py:62](../backend/evidence.py#L62)). The model registry accepts only GridWorld and CartPole ([registry.py:11](../backend/registry.py#L11)) and refuses files over 32 MB ([registry.py:69](../backend/registry.py#L69)).
- **Live state won't scale to rollouts.** `/api/state` returns every task and experiment, and the browser can refetch it every 400 ms. Trajectories need their own endpoints.

---

## 2. New structure

**Keep the agents and change their subject.** The engineer and supervisor stop tuning GridWorld and start running world-model studies.

```mermaid
flowchart TD
    A[Human researcher] --> B[KineMetis research orchestrator]
    B --> C[Engineer agent]
    B --> D[Supervisor agent]
    C --> E[Simulator and trajectory collection]
    E --> F[World model training]
    F --> G[Latent-space planner]
    G --> H[Closed-loop evaluation]
    F -->|prediction-only studies| V[Independent recomputation by code]
    H --> V
    V --> I[Statistical analysis]
    D --> I
    I --> J[Verified research findings]
    J -->|proposes next study| A
```

This is your diagram with three additions:

1. **Independent recomputation** sits before the analysis, so the supervisor reviews checked numbers.
2. **A prediction-only path** skips the planner. M1 and M2 need it.
3. **Findings return to you** as a proposed next study. You approve it before anything runs.

### Most of this already exists

A research round already runs Plan → Design → Train → Verify → Analyze → Challenge → Respond → Resolve → Review → Publish.

| Part of the diagram | Existing code | Change needed |
|---|---|---|
| Orchestrator | [scheduler.py](../backend/scheduler.py), [research.py](../backend/research.py) | Let a round choose its study type. Today it is fixed to GridWorld learning rates. |
| Engineer agent | The `worker` role | New instructions: propose the study setup, explain failures, write the analysis |
| Supervisor agent | The `supervisor` role | New instructions: check splits, leakage, controls and overclaiming |
| Debate between them | [negotiation.py](../backend/negotiation.py) | Little change. It needs seeds, paired differences and an outcome, not GridWorld itself. |
| Collection, training, planner, evaluation | None | New. This is the main work. |
| Recomputation | [verification.py](../backend/verification.py) | Keep the pattern and write a world-model version |
| Findings | [evidence.py](../backend/evidence.py) | Support the new file types |

### Who decides what

| | Engineer agent | Supervisor agent | Code | You |
|---|---|---|---|---|
| Study design | Proposes | Challenges | Checks allowed ranges | Approve |
| GPU runs and downloads | Requests | – | Launches fixed jobs | Approve |
| Metrics and success | – | – | **Decides** | – |
| Interpretation | Writes | Challenges, accepts or escalates | Rejects claims that contradict the data | Settle escalations |

**One hardware limit.** Local agent models and world-model jobs can't share the 8 GB GPU. Unload the agent model before each GPU stage and reload it for analysis, or use hosted models with your approval. Scripted offline agents stay the default.

### Navigation: 13 pages to 6

| New page | Contains |
|---|---|
| **World Models** (home) | The V-JEPA 2 lab from Part 3, plus the current study's progress through the diagram |
| **Research** | Agent-run studies, debate, seeds and queue. Absorbs Research Center, Simulation Lab and Experiments. |
| **Library** | Datasets, encoders, dynamics models, planners, checkpoints |
| **Findings** | Verified comparisons, robustness charts, exports |
| **Agents** | Engineer and supervisor activity, tasks, conversations, memory, code |
| **System** | Usage, history, settings |

Existing features move. Nothing is deleted in the first milestone.

### Code layout

```text
backend/            existing controller, still the only scheduler and database writer
  research.py       same round and agent roles, now with a selectable study type
  jobs.py           one registry of job types: config model, command, GPU need,
                    timeout, verifier, output files. Replaces the scattered mode checks.
  artifacts.py      typed records with content hash, parents, config and status
  migrations/007.sql
worldmodel/         research code, runs in the Linux GPU environment, never imports backend
  data.py           demonstrations, splits, state recovery
  encoders.py       V-JEPA 2, DINOv2
  dynamics.py       action-conditioned predictor
  readout.py        latent to object position, for scoring only
  planner.py        sampling-based planning
  perturb.py        LIBERO-Plus and custom shifts
  verify.py         recomputes metrics from raw arrays, shares no code with training
frontend/src/pages/world/
```

Artifact types: dataset, encoder, dynamics model, readout, planner, rollout, benchmark, finding. Every finding links back to exact versions of the others.

### Rules for the integration

- LIBERO-Plus [replaces the standard LIBERO package](https://huggingface.co/docs/lerobot/libero_plus), so it needs its own environment. Leave `.libero` alone.
- Large arrays stay on disk. The database stores only paths, hashes and summaries.
- V-JEPA 2 is [MIT licensed](https://github.com/facebookresearch/vjepa2/blob/main/LICENSE). Meta's [jepa-wms code](https://github.com/facebookresearch/jepa-wms/blob/main/LICENSE) is **non-commercial (CC BY-NC 4.0)**. Learn from the paper, but do not copy that code into this Apache 2.0 project.

---

## 3. The V-JEPA 2 lab

**The moment to build for:** you pause a robot just before it grasps a bowl, drag the horizon slider, and watch the predicted bowl path separate from what really happened.

| Panel | What it does |
|---|---|
| Viewer | Real rollout video with a playhead. Measured path is solid, predicted path is dashed. |
| Controls | Start frame, prediction horizon, encoder, action sequence, perturbation type and strength |
| Comparison | Pin one setup, change one thing, see both error curves |
| What the model sees | Patch-feature map of the current frame, and how it shifts under a perturbation |
| Evidence | Checkpoint, data split, seed, hashes, and whether the numbers were independently checked |

Display rules:

- V-JEPA 2 predicts features, not pictures. Never present generated images as its output.
- If a user edits the actions, show only the prediction. The recorded future no longer applies until that action sequence is simulated.
- Moving a slider reads saved results or prepares a run. It never starts a GPU job.
- The lab and the online demo use training and validation data only. Test data stays sealed, so it never appears here.
- Synthetic test data is always labelled.

**Online version.** Export a static site with precomputed forecasts, so visitors can use the sliders without a GPU, an account or access to your controller. Free static hosting should be enough. Publishing it is your decision. Live inference for visitors would need paid GPU hosting and can wait.

---

## 4. Research plan

### Method, fixed across encoders

- **Encoding.** Encode each timestep separately. V-JEPA 2 expects video, so duplicate the frame into a 2-frame clip. DINOv2 takes the single frame. The JEPA-WMs authors found this worked best for video encoders. It also prevents future frames leaking into the input.
- **Features.** Keep spatial patch tokens, pooled to 8×8. Do not average the whole frame into one vector, because that discards the object locations planning depends on.
- **Image resolution.** Check the stored size of the demonstration frames. If it is below the encoder's input size, re-render from saved simulator states instead of upscaling.
- **Dynamics.** A small transformer over tokens and actions, trained to predict the next features. Give it the last three observed timesteps, because one still frame cannot show speed. Include a multi-step rollout loss. Use the same size, data, seeds and update count for every encoder.
- **Readout.** A small separate model converts features to gripper and object positions. It is used for scoring, never for planning.
- **Token grid check.** 8×8 is a storage compromise, not a tested choice. On one task, compare readout error at 8×8 and 16×16 on validation data. If 8×8 is clearly worse, use 16×16 and fewer tasks.

### Data protocol

- **Splits.** Split by whole demonstration before cutting clips: 70% train, 15% validation, 15% test. Keep everything derived from one demonstration in one split.
- **Sealed test set.** Choose models, settings and thresholds on validation data. Fit normalisation on training data only. Open the test set once per locked study, and log it. M1 never opens it, so M1 numbers are labelled *development results*.
- **Small numbers.** About 50 demonstrations per task leaves only 7 or 8 for testing. M2 therefore needs at least three tasks.
- **Robot data contract.** Before training, record and check camera orientation, frame order, coordinate frame, controller mode, action scaling, rotation convention, gripper sign and control rate. Replay one recorded demonstration in the simulator and confirm it still reaches a similar state. Stop on any mismatch. Seven action numbers in both datasets does not prove they mean the same thing.
- **Shifted data.** Replay the same saved simulator states in the LIBERO-Plus version of the scene and render them again. This gives identical motion under a different camera or light. Train on clean data only.
- **Matched pairs.** A clean and shifted pair must share the task, starting state and seed, and differ only in the named factor. Compare simulator states to prove it. If they can't be matched, report an unpaired comparison. Never pair runs because their names look similar.

### Metrics

| Metric | Definition | Watch out for |
|---|---|---|
| **State prediction RMSE** | Position error in mm, per object and per horizon, in one fixed frame: `1000 × sqrt(Σ‖predicted − actual‖² / 3N)` with positions in metres | Also report the readout's error on the current frame. Otherwise a weak readout looks like weak dynamics. |
| **Task success rate** | Successes ÷ verified completed episodes | Report crashed or unverifiable runs separately. |
| **Generalization gap** | Clean success − shifted success, in points | Always show both rates. An arm that always fails has a gap of zero. |

**Score the bowl while it moves.** The bowl sits still until it is grasped, so "nothing moves" looks excellent on most frames. Report bowl error separately for *moving* windows, where the real bowl travels more than 5 mm during the forecast, and *still* windows. Apply the same windows to every method and show how many there are. Use the real future only to sort windows for scoring, never as model input.

**Horizons.** Report 1, 5, 10 and 25 steps, with the time in seconds from the verified control rate. At the 20 Hz usual for LIBERO, 25 steps is 1.25 seconds. It also matches the planning distance in M3.

**Main measure, fixed before opening test data:**

| Study | Main measure | Supporting measures |
|---|---|---|
| M1 and M2 | Bowl RMSE at 10 steps, moving windows | Other horizons, gripper, still windows, readout error |
| M3 | Difference between encoders in goal-reaching success under shift | Clean success, gap, prediction RMSE, compute cost |

**Success and uncertainty**

- Report *goal-reaching success* (short horizon) and *official LIBERO task success* as separate numbers. A goal is reached when the gripper and bowl are both within a fixed distance of their goal positions. Set that distance on validation data. Show goals that require moving the bowl separately.
- A timeout is a failure. A crash or unverifiable run is unresolved. Show how the result changes if unresolved runs count as failures.
- Use at least three training seeds. Show each task first, then the average across tasks.
- Compute intervals by resampling whole demonstrations or episodes within each task. Video frames and overlapping windows are not independent samples.

### Milestones

Stop for your review after each one.

**M0. Stabilise.** Commit current work on a branch. Complete one existing SmolVLA LIBERO episode and record time and peak memory.
*Done when:* one episode has a verified result, whether success or failure.

**M1. V-JEPA 2 predictive replay.** One LIBERO Spatial task, one camera, V-JEPA 2 only. Build the World Models page and the static export. Run it as an agent round comparing the model trained on real actions with one trained on shuffled actions, over three seeds. That gives the engineer and supervisor a real paired result to debate.
*Done when:* the robot data contract passes, and real validation forecasts at 1, 5, 10 and 25 steps are shown beside two baselines (object stays still, and actions shuffled), with independently recomputed errors and a completed agent review. Losing to a baseline is a valid result.

**M2. Encoder comparison, prediction only.** Add DINOv2, at least three tasks, then LIBERO-Plus camera and lighting shifts in matched pairs. No planning, so it is cheap. Lock the settings, then open the test set once.
*Done when:* error curves for both encoders, clean and shifted, over three seeds. [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2), released March 2026 with better dense features, is a good optional third arm.

**M3. Short-horizon planning.** Develop on validation demonstrations, then lock and run on test ones. Start from a state inside a demonstration. The goal image is a frame about 25 steps later. The planner sees only that image, never the recorded actions, simulator state or success signal. Sample action sequences near those in the training data, score them by feature distance, execute, replan.
*Planner control:* run the same proposed actions and replanning schedule without the world model, picking a candidate at random. Proposals resemble demonstrations, so they may succeed on their own. Only the improvement over this control can be credited to the world model.
*Floor check first:* on clean validation episodes, at least one encoder must reach 20% success and beat that control. If not, stop and diagnose.
*Under a camera shift,* render the goal from the same shifted camera. A goal from the original camera would test viewpoint matching, not planning. Report that as a separate condition if wanted.
*Done when:* success and gap are reported for both encoders, with an episode count chosen from the measured pilot rate.

**M4. Full tasks and wider robustness.** Full episodes with subgoals, then the remaining shifts.

### Your eight robustness factors

LIBERO-Plus covers about half of these. The rest are custom simulator changes and must be labelled that way.

| Factor | Source | When |
|---|---|---|
| Camera viewpoint | LIBERO-Plus | M2 |
| Background and lighting | LIBERO-Plus | M2 |
| Initial positions | LIBERO-Plus | M3 |
| Planning horizon | Planner setting, not an environment shift | M3 |
| Robot configuration | LIBERO-Plus for starting pose. A different robot is a separate project. | M4 |
| Object shape and size | Custom | M4 |
| Mass and friction | Custom. A single image cannot reveal these, so the model needs interaction history. | M4 |
| Task complexity | Compare tasks by number of subgoals. This is not a paired shift. | M4 |

LIBERO-Plus also varies language and sensor noise. Skip language, because this planner never reads instructions. A full LIBERO-Plus run is 10,030 episodes, so always describe results here as a named subset.

---

## 5. Goal to paste into Codex

This is under 4,000 characters, the goal limit reported in third-party Codex guides. I could not confirm it in the official documentation.

```text
Keep KineMetis's multi-agent infrastructure, but change what it researches: embodied world models instead of GridWorld. First read AGENTS.md and the specification, docs/WORLD_MODELS_PLAN.md Parts 2 to 4. It overrides docs/WORLD_MODELS_CODEX_GOAL.md.

RESEARCH QUESTION
Which frozen encoder, V-JEPA 2 or DINOv2, gives more accurate and robust world-model prediction and planning under LIBERO-Plus shifts?

SCOPE OF THIS GOAL: M0 and M1 only. Stop for my review after each.

M0. Stabilise
- Propose a commit plan for the uncommitted work. Commit to a new branch only after I approve.
- With my GPU approval, run one existing SmolVLA LIBERO Spatial episode to a verified result, success or failure. Record time and peak memory. Fix any breakage before building anything new.

M1. V-JEPA 2 predictive replay
- Make World Models the home page and cut navigation to the plan's six pages. Move existing features, delete none.
- Add the job registry and artifact records. Keep one scheduler, one database writer and existing evidence readable.
- Add a world-model study type to the research round, reusing the agent roles, negotiation and approvals. Keep GridWorld rounds working and scripted agents the default.
- Put research code in worldmodel/, separate from backend/.
- Use one task: pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate. Find it by name, never by index.
- Pass the robot data contract in Part 4 before training. Recover bowl position from simulator state, or report it unavailable.
- Split by whole demonstration before making clips. Keep the test split sealed throughout M1, including in the lab and demo.
- Encode with frozen facebook/vjepa2-vitl-fpc64-256, one timestep at a time as a duplicated 2-frame clip. Keep spatial tokens pooled to 8x8. Cache to disk.
- Train a small action-conditioned transformer on them, plus a position readout used only for scoring.
- Report validation RMSE in mm at 1, 5, 10 and 25 steps for gripper and bowl, with moving and still bowl windows separate. Main measure: bowl, 10 steps, moving. Include readout error and two baselines: nothing moves, and a model trained on shuffled actions. Use three seeds.
- Before supervisor review, recompute every displayed metric from raw arrays in code that shares nothing with training.
- Build the lab page and static demo from Part 3. Do not publish the demo.

RULES
- Ask before any download, GPU run, paid service, publishing or deletion. State size and expected time. C: has about 62 GB free. Download only model.safetensors, not the 5.1 GB original checkpoint.
- Label synthetic or mock numbers. Never show them as real results.
- Never present generated images as V-JEPA 2 output. It predicts features.
- If actions are edited, do not compare the forecast with the original recorded future.
- Sliders never launch runs. Never replay an uncertain run automatically.
- The engineer proposes and interprets. The supervisor challenges. Code alone computes metrics, success and verification. I approve designs and GPU runs.
- Never run a local agent model and a world-model job on the GPU together.
- Do not copy code from facebookresearch/jepa-wms (non-commercial licence).
- Leave .libero, saved studies and docs/evaluation unchanged. Do not run the reviewer study.
- Simulation only.

DONE WHEN
- I can pause a real validation rollout, change the horizon and see the forecast and its checked error change.
- One study has gone from engineer proposal through training, recomputation and supervisor challenge to a finding.
- Tests cover split and test-set leakage, future-frame leakage, action alignment, units, a known RMSE answer and tampered files.
- pytest, Ruff and the frontend build pass, with real output recorded in PROGRESS.md.
- You report measured memory, speed and disk use, one clear model weakness, and the cost of M2.

A model that loses to a baseline is a valid result. Report it plainly.
```

---

## 6. What changed from the earlier draft

Taken from the earlier draft: the sealed test set, robot data checks, matched-pair rules, main measures fixed in advance, the planner control without a world model, and handling of unresolved runs. These are the substantive differences that remain:

| Earlier draft | This plan | Why |
|---|---|---|
| Compare two layers inside V-JEPA 2 | Compare V-JEPA 2 with DINOv2 | Published results conflict on exactly this comparison. A layer comparison can't address it. |
| Average features into one vector, small MLP | Keep an 8×8 grid, small transformer | Averaging discards object locations. |
| Find a clip length by profiling | Duplicate each frame into a 2-frame clip | Best published option for planning, and it cannot leak the future. |
| Full-task planning as the second milestone, 144 to 216 episodes | Prediction comparison, then short-horizon planning with a floor check | A plain latent planner scored 0% on full LIBERO tasks. |
| Bowl error pooled over all frames, up to 10 steps | Moving and still windows scored separately, up to 25 steps | A still bowl makes "nothing moves" look accurate. |
| Same original goal image for clean and shifted runs | Goal rendered under the same shift | Otherwise camera results measure viewpoint matching. |
| Agents optional, kept in a secondary area | Engineer and supervisor run the studies | This is your point 7. |
| Starts with new features | Starts by committing work and finishing one live episode | Neither has been done. |
| About 27 KB pasted as the goal | Short goal pointing to a file | Likely too long for the goal field. |
