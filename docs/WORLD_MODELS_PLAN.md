# KineMetis world models pivot: review, plan and Codex goal

Written 31 December 2026, after reading this repository and checking the upstream papers, model pages and licences linked below. No model was downloaded, and no V-JEPA 2 or LIBERO run was made. Anything marked *estimate* is arithmetic, not a measurement.

**How to use this file.** Part 5 is the text to paste into Codex. It points Codex back to Parts 2 to 4, which are the specification. An earlier draft, [WORLD_MODELS_CODEX_GOAL.md](WORLD_MODELS_CODEX_GOAL.md), is unchanged. Where the two disagree, follow this file. Part 6 lists the differences.

**Design brief (your point 7).** Keep the existing multi-agent infrastructure, but change what it researches. Part 2 applies this.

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
- **New experiment types are hard to add.** Job types are fixed strings checked in several places ([benchmarks.py:36](../backend/benchmarks.py:36), [engine.py:141](../backend/engine.py:141), [evidence.py:53](../backend/evidence.py:53)). The model registry accepts only GridWorld and CartPole ([registry.py:11](../backend/registry.py:11)) and refuses files over 32 MB ([registry.py:69](../backend/registry.py:69)).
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
