# KineMetis World Models Lab

**Decision brief and copy-ready Codex goal** · Embodied learning · Self-supervised predictive learning

> How does the quality of learned visual representations affect the planning performance and generalization of action-conditioned world models?

## Feasibility decision

**Proceed in stages.** The first useful demonstration is a browser replay where a researcher pauses a real LIBERO trajectory, changes the forecast horizon and sees how far a V-JEPA 2–based prediction lands from the measured bowl and gripper positions. Then let the researcher compare two candidate actions from the same observation. A successful demo makes the model's mistakes as visible as its successes.

Three design choices determine whether the research is credible.

1. **Separate vision, dynamics and control.** [Meta's V-JEPA 2 release](https://github.com/facebookresearch/vjepa2) provides a 300M-parameter ViT-L/16 visual encoder at 256 resolution. Its released V-JEPA 2-AC checkpoint uses ViT-g, and the [paper](https://arxiv.org/abs/2506.09985) describes action conditioning on DROID robot trajectories. Start with the frozen ViT-L encoder and a small predictor trained on LIBERO actions. Call this **V-JEPA 2 encoder + KineMetis dynamics**. The official AC checkpoint would require a separate compatibility study. A visual encoder alone cannot select robot actions or directly produce physical state RMSE.
2. **Start on LIBERO and test shifts on LIBERO-Plus.** [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) supplies manipulation environments and demonstrations. [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) supplies 10,030 task instances across seven perturbation dimensions. Its official evaluation specifies one trial per variant. An image-goal planner evaluated on a selected subset answers a narrower question than the published language-conditioned VLA benchmark. Keep the scores separate.
3. **Use the existing controller as research infrastructure.** The current [Simulation Lab](SIMULATION.md) already schedules a fixed SmolVLA evaluation on LIBERO Spatial. It does not yet demonstrate a working V-JEPA 2 planner or a LIBERO-Plus integration. Keep agents optional for explaining evidence. Put code, simulator outcomes and independent checks in charge of measurements.

I interpret the earlier “point 7” as the lesson from the review pilot. Two reviewers can agree and still miss a basic error. A result should be independently reproducible from the underlying traces before the dashboard calls it verified.

**Hardware judgment.** On the existing 8 GB laptop GPU, first profile frozen inference with short causal clips, batch size one and cached features. A 300M-parameter encoder at two bytes per parameter needs roughly 0.6 GB for weights alone. Activations, video tokens, rendering, runtime buffers and training can cost much more. No V-JEPA 2 throughput or memory measurement has been made here. Do not promise real-time planning, full-model training or a complete suite run.

---

# Copy from here into Codex

## Goal

Redesign KineMetis as a browser-based research application specializing in embodied learning. Make **World Models** the primary research dashboard and **self-supervised predictive learning** the first research direction. Build on the existing repository. Preserve existing experiments, their evidence, the operator controls and the paused reviewer study. Do not run or modify that study.

The first research question is **How does the quality of learned visual representations affect the planning performance and generalization of action-conditioned world models?**

Use **V-JEPA 2** first. Develop and validate on **LIBERO Spatial**. Use **LIBERO-Plus** as the target robustness benchmark. Deliver an interactive demonstration followed by a controlled experiment. The roadmap below describes the intended platform. **Implement Milestone 1 first and stop at its review gate.** Keep the later milestones in the design and interface contracts. Do not launch a full study, download large assets, publish a service, spend money or control physical hardware without explicit approval.

Use the existing 8 GB GPU as the initial design constraint and measure actual availability at runtime. The first model should be labeled **V-JEPA 2 encoder + KineMetis dynamics**. [Meta's released V-JEPA 2-AC](https://github.com/facebookresearch/vjepa2) uses a different encoder scale and was [post-trained on DROID](https://arxiv.org/abs/2506.09985). Treat direct checkpoint transfer as a separate follow-up requiring verification of observation, action, timing and normalization compatibility.

## The first user experience

I open World Models in my browser, choose a task and checkpoint, and see a robot attempting the task. I pause before contact with an object. I can inspect what the model has actually observed, the upcoming actions, its forecast at several horizons and what happened in the simulator. I can change one parameter and compare the new prediction against a pinned baseline from the same starting observation. I can identify the dataset, split, checkpoint, seed and software version behind any number.

Start with the [LIBERO Spatial task](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/libero_suite_task_map.py) `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate`. Resolve it by canonical name, verify the installed version and record the actual ID. Do not assume a fixed numeric index or an identical LIBERO-Plus ID.

### Dashboard layout

| Area | Required behavior |
|---|---|
| Experiment header | Show mode, environment build, task, split, run ID, checkpoint, seed, hardware, verification status and elapsed time. Separate exploratory runs from locked evaluation. |
| Main viewer | Synchronized observed RGB video, goal image, predicted and measured trajectories. Show a playhead separating observed history from future evidence. Include play, pause, single-step, speed, time and reset. |
| Parameter panel | Select representation layer, forecast horizon, action sequence and start frame. Later add planning horizon, action candidates, replanning interval, seed and validated perturbations. Show units, bounds, defaults and estimated compute. |
| Comparison panel | Pin a baseline. Plot end-effector and object position error by horizon. Show aligned trajectories, per-axis residuals, contact or grasp events where recorded, and the exact configuration difference. |
| Results | Show measured success counts, rates, generalization gap, uncertainty and costs only when appropriate. Link every point to its episode and raw evidence. |
| Evidence drawer | Show checkpoint and dataset digests, action/state schema, versioned configuration, verification log, exclusions, artifacts and reproduction command. |

Use a consistent visual convention. Draw measured trajectories as solid lines, predictions as dashed lines and the forecast origin as a vertical marker. Label axes in seconds and millimetres. Include accessible text and legends. Only draw 3D-to-image overlays when camera calibration is verified. Otherwise show aligned XYZ charts. Do not depict generated future RGB frames unless a separate decoder exists and the frames are explicitly labeled synthetic.

The online application should work first as the existing authenticated, local web app. Keep model weights and compute on the Python worker. Browser controls request typed operations and receive progress through the existing event stream. Prepare a separate online demo mode that can serve an approved, sanitized replay bundle from a web host. Let visitors change the horizon, scrub across time and compare precomputed forecasts without a GPU, controller credentials or write access. Clearly label cached results. Document the hosting procedure. Public deployment and remote GPU access are separate decisions.

## Restructure the application around research artifacts

Keep one controller and one scheduler writer. Reuse FastAPI, SQLite migrations, Pydantic, React and TypeScript. Inspect `backend/benchmarks.py`, `backend/scheduler.py`, `backend/registry.py`, `backend/evidence.py`, `examples/simulation/libero_runner.py` and `frontend/src/pages/Simulation.tsx` before deciding which modules to extend. The current SmolVLA path is a reference for launch and evidence handling. Keep its environment and checkpoints intact.

```mermaid
flowchart LR
    A[World Models dashboard] --> B[Typed API and scheduler]
    B --> C[LIBERO and LIBERO-Plus adapters]
    C --> D[Trajectories and split manifests]
    D --> E[Frozen V-JEPA 2 encoder]
    E --> F[Cached causal embeddings]
    F --> G[Learned action-conditioned dynamics]
    G --> H[State readout for evaluation]
    G --> I[Goal-conditioned planner]
    I -->|Selected simulation actions| C
    C --> J[Measured state and success traces]
    H --> K[Independent verifier]
    J --> K
    K --> L[Verified results and comparisons]
    L --> A
```

Make these the primary navigable resources, with stable IDs and immutable versions.

- **Datasets** hold embodied interactions, demonstrations, resets, actions, observations, simulator state, timestamps, provenance and split manifests.
- **Models** hold visual encoders, learned dynamics, evaluation readouts, training recipes, checkpoints and lineage.
- **Planners** hold action proposals, costs, horizons, constraints, sampling settings and replanning rules.
- **Rollouts** hold observed video, predicted and actual trajectories, selected and rejected candidates, terminal signals, seeds and resource measurements.
- **Benchmarks** hold environment versions, official task IDs, perturbation definitions, pairings, evaluation protocols and locked manifests.
- **Findings** hold independently recomputed metrics, uncertainty, exceptions, linked evidence and reproducible reports. Retain neutral and negative findings.

Keep existing general-purpose agent tools accessible in a secondary area. Agents may propose hypotheses or summarize results. They cannot assign success, change splits, alter budgets, approve a run or mark evidence verified.

### Interfaces and isolation

Define small typed interfaces with implementable methods for environment reset/step/render/success, trajectory read/write, encoder, dynamics rollout, state readout, planner, evaluator and artifact verification. Implement only the adapters needed for the current milestone. Add no speculative service layer.

Use independent pinned environments for base LIBERO and LIBERO-Plus where their packages conflict. Run each through a fixed adapter with a versioned action and observation contract. Record camera orientation, frame order, coordinate system, controller mode, action scaling, rotation convention, gripper sign, control frequency, frame stride and episode horizon. Reject silent mismatches. A seven-element action vector alone is insufficient evidence of compatibility.

Use immutable run configurations and parent IDs. Persist intent before every external side effect. Enforce one active GPU job and explicit operator approval, even for simulation. A slider change previews cached evidence or prepares a request. It never starts a GPU job or replaces a recorded result. Mark interrupted or ambiguous launches unresolved and never replay them automatically.

## Milestone 1 · real predictive replay in the browser

Build one complete, small experiment before the planning system.

1. **Readiness.** Inventory the existing WSL/Linux environment, model and dataset caches, storage, CUDA and available memory. Verify a usable LIBERO demonstration, task definition and state fields. Check licenses and pin upstream revisions. Report missing assets, sizes, expected time and proposed commands before downloads. Do not assume the existing SmolVLA cache includes demonstrations or V-JEPA weights.
2. **Data.** Import complete demonstration episodes for the named task. Preserve observations, actions and measured states with timestamps. Inspect the [LIBERO dataset conversion code](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/scripts/create_dataset.py) and [environment wrapper](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/env_wrapper.py). Where object pose is absent, recover it through validated simulator state restoration with the correct model and object identity. If recovery is impossible, report object RMSE unavailable and stop short of claiming object prediction.
3. **Splits.** Partition whole episodes and related reset families before creating overlapping clips. Use an initial deterministic 70/15/15 train/validation/test allocation by group when feasible. Record actual counts. Keep every derivative of one source rollout in one partition. If independent groups are insufficient, mark the exercise exploratory. Keep the test set sealed. The interactive UI uses development and validation data only.
4. **Encoder.** Use the frozen original V-JEPA 2 ViT-L/16 checkpoint, initially `facebook/vjepa2-vitl-fpc64-256`, after verifying the pinned revision and processor. Follow [Meta's checkpoint instructions](https://github.com/facebookresearch/vjepa2). Determine a valid short clip length and stride by profiling. At forecast origin t, every encoder input must end at or before t. Encoding a full video and slicing its tokens afterward can leak future information. Test this explicitly. Cache features keyed by source, timestamps, preprocessing, model and layer.
5. **Dynamics.** Fit a small regularized action-conditioned predictor over frozen features. Start with a compact residual MLP using pooled embeddings and the aligned action. Predict the next frozen visual embedding with a self-supervised latent prediction loss. Use training episodes only. Keep the representation, dynamics and diagnostic readout checkpoints separate. If using proprioception, fix its availability across arms and predict any future values needed recursively. Never supply measured future states.
6. **State measurement.** Fit a separate regularized linear readout from training embeddings to simulator-frame XYZ of the gripper and target bowl. This is a supervised diagnostic. Keep it outside the self-supervised loss and planning cost. Measure current-state readout error separately to expose decoder limitations. Save a persistence baseline that holds the initial decoded positions fixed. Add an action-ignored dynamics baseline with matched capacity.
7. **Replay.** On an unseen validation episode, use the recorded future action sequence, roll the learned dynamics forward without observed future embeddings and decode forecasts. Report 1, 5 and 10 control-step errors where valid. Show the equivalent time in seconds. If encoder sampling differs from control frequency, align the action chunks and horizon labels explicitly. Compare every method on the same valid forecast origins.
8. **Interaction.** First support varying start frame, horizon and available checkpoint, with causal recalculation or instant cached playback. Expose a representation inspector that shows the selected clip, sampled frames and embedding changes over time. A change to frame stride or encoder layer must select a compatible fitted predictor and readout or mark the configuration unavailable. Then allow previewing a bounded alternative action sequence. Display a forecast only for an unexecuted alternative. Show measured ground truth for it only after an approved simulation from the same restored starting state. Never score an edited action against the original action's recorded future.
9. **Verification.** A separate module must recompute RMSE from raw arrays and check time alignment, hashes, shapes, frame transforms, split membership and eligibility counts. It must reject altered predictions and wrong action bindings. Distinguish a verified metric from an independently replicated experiment.

**Acceptance gate.** Demonstrate one real LIBERO clip with a genuine frozen V-JEPA 2 representation, a fitted action-conditioned predictor, measured positions, at least two usable horizons, aligned baselines and independently recomputed errors. Include the matched input, checkpoints, logs, feature-cache size, peak memory, encoding throughput, training time, forecast latency and replay instructions. Changing the horizon must visibly change the requested forecast or produce an explicit unavailable state. A failed model may perform worse than persistence and still be a valid research result.

If a real dependency is blocked, deliver the runnable parts, an explicitly labeled synthetic integration test and a precise blocker report. Never substitute synthetic metrics in a real dashboard. Keep task success and generalization gap unavailable until closed-loop evidence exists. **Stop for review after this milestone.**

## Milestone 2 · first controlled planning experiment

After approval, investigate whether a more state-informative visual representation improves action-conditioned prediction and downstream planning under a visual shift.

### Experimental design

- **Representation intervention.** Compare the midpoint and final transformer block of the same frozen V-JEPA 2 ViT-L encoder. Record exact layer indices, pooling, normalization and feature dimensions. Use the same footage and temporal context. The two representations need separate, equally trained dynamics and readouts. Never assume the final block is superior.
- **Operational definition of representation quality.** Compare validation current-state probe RMSE for the bowl and gripper using the same probe capacity and fitting rule. Predeclare the bowl as the main representation diagnostic. If the probes are indistinguishable, describe the comparison as a layer ablation. A two-layer experiment cannot establish a universal causal relationship between representation quality and planning.
- **Controls.** Match data, optimizer, updates, validation selection, training seeds, action proposals, planning compute, reset states, goal source and simulator limits. Report feature-extraction and planning costs separately. Use persistence and action-ignored controls for prediction. In planning include a fixed proposal-only baseline that bypasses learned candidate ranking. Check whether changing actions meaningfully changes predicted outcomes.
- **Task goal.** Use a frozen goal image or short goal clip from a separate successful demonstration, selected before evaluation. Hold the same canonical visual goal fixed across a clean/shifted pair. Never use the evaluated trajectory's future frames, privileged state or simulator reward to choose actions. Record that this is visual-goal control. A successful demonstration is not evidence of autonomous planning.
- **Planner.** Start with receding-horizon model predictive control. Propose bounded sequences from a common train-only action library plus fixed perturbations. Roll out each through learned dynamics. Rank using normalized predicted-to-goal embedding distance and a fixed action regularizer. Execute the first action chunk in simulation, observe again and replan. Log candidate IDs, costs, selected actions and actual outcomes. Tune only on validation and lock all settings before testing.
- **Feasibility checks.** Verify a known-good demonstration can satisfy the task success predicate under the pinned environment. Check state restoration, control timing and action conventions. Assess planner floor effects on development episodes. If all arms fail, debug on development data and document the failure before committing held-out compute.

### Initial study size, subject to approval

Start with one development task. For a small paired study, propose three mapped LIBERO Spatial tasks, two representation arms, three independent training seeds and four matched clean/camera-shift pairs per task. This gives **144 planned controller episodes** for the two learned arms. A proposal-only planner under all the same blocks would add 72, for **216 episodes total**. Keep training, pilot checks and offline prediction windows outside those counts.

Verify that the selected variants allow genuinely matched clean resets. If necessary reconstruct the clean condition in the same pinned runtime and validate equality of all non-camera factors. If matching fails, report an unmatched domain comparison separately. Never invent a pair from similar names. Freeze a manifest mapping base tasks, variant IDs, initial states and seeds. Follow the [official LIBERO-Plus protocol](https://github.com/sylvestf/LIBERO-plus) for its own evaluation track. Repeated training seeds, matched controls and custom planners belong to a separately labeled KineMetis study.

Estimate VRAM, disk, elapsed time and GPU-hours from a measured dry run before requesting approval. The 216-episode design is exploratory. Three tasks do not support broad claims about generalization.

## Metrics and analysis contract

### Prediction quality · state prediction RMSE

Use simulator ground truth for scoring, with positions in one fixed reference frame. For a body b, horizon h and valid forecast origins i, compute

```text
RMSE_b(h) = 1000 × sqrt( sum_i ||predicted_xyz(i,h,b) − actual_xyz(i,h,b)||² / (3 × N_h) )
```

Here XYZ is in metres and the result is per-coordinate RMSE in millimetres. Report bowl and end effector separately. Use bowl RMSE at five control steps as the proposed primary prediction diagnostic. Give the number of eligible origins, episode counts and the full error-versus-horizon curve. Distinguish error on recorded actions from error on executed planner actions. Never pool positions with rotations, binary states or latent distances. Do not count overlapping windows as independent trials.

### Decision making · task success rate

Use the environment's task-specific success predicate within a fixed step budget. Record the first success step and the terminal cause. Count a completed timeout without success as failure. A crashed or unverifiable run is unresolved. Report successes / verified completed episodes, attempted counts, unresolved counts and a conservative all-attempts sensitivity analysis. Independently re-evaluate the predicate from saved states where possible. Otherwise label the weaker check precisely.

### Robustness · generalization gap

```text
Success rate (%) = 100 × successful episodes / verified completed episodes
Gap (percentage points) = clean success rate (%) − shifted success rate (%)
Representation contrast = final-layer shifted success (%) − midpoint-layer shifted success (%)
```

Use the same eligible paired blocks for each gap. Positive gap means degradation. Report clean and shifted rates alongside it. A controller that always fails has zero gap. Report every arm's gap and the difference of gaps. A lower gap alone does not establish better performance.

Before evaluation, freeze the shifted success contrast as the primary planning comparison, with clean success, gap, forecast RMSE, seed variability and resource use as supporting outcomes. Report per-task effects first and equal-weighted task averages. Preserve pairs across methods, seeds and shifts. With three tasks, emphasize counts, task-level contrasts and uncertainty limitations. For a larger approved suite, predefine paired task-level bootstrap intervals. Avoid treating video frames or repeated seeds as independent tasks. Record positive, negative and inconclusive findings.

## Milestone 3 · robustness and generalization roadmap

Implement a perturbation registry with source, units, severity, valid range, random seed, parent task and the actual realized parameter. Change one factor at a time before using combined shifts. Validate reachability, collision-free starts, camera coverage and success predicates. Show unsupported controls disabled with an explanation.

| Requested factor | How to implement and label it |
|---|---|
| Initial positions | Use official target displacement and robot initial-pose variants where mapped. Log the actual starting transforms. |
| Object shapes and sizes | Use custom geometry and scale sweeps unless the exact factor exists in the pinned benchmark. Check collision geometry, mass and graspability. |
| Mass and friction | Custom simulator physics sweeps. Vary one property at a time and verify effective mass, inertia and contact parameters. |
| Camera viewpoints | First official shift. Choose one camera factor and severity, then expand to angle, position and field of view. |
| Background and lighting | Separate official texture and illumination variants. Preserve the underlying task. |
| Robot configurations | Official initial poses first. Different embodiments, grippers or controllers require custom adapters and action-space calibration. |
| Task complexity | Stratify base tasks by a predeclared measure such as required subgoals. Report a cross-task comparison separately from paired visual perturbations. |
| Planning horizons | Planner ablation, separate from prediction horizon and simulator timeout. Log candidates and compute. Report fixed-compute and fixed-candidate comparisons separately. |

The other official LIBERO-Plus dimensions include language and sensor noise. Do not claim language robustness for a planner that never receives language. Separate benchmark-native results, custom simulator experiments and planner ablations in every chart and export. Publish exact coverage and exclusions.

## Engineering and delivery requirements

- Follow `AGENTS.md`. Use Python 3.11+, strict Pydantic messages, numbered SQLite migrations and TypeScript. Keep the single writer, explicit permissions, durable intents, offline defaults and simulation boundary. No physical control.
- Preserve the existing simulation adapters and checkpoint registry. Register artifacts by content hash, source revision, dependencies, data split, model configuration, parent run, seed and verification status. Never trust arbitrary uploaded model code.
- Fit normalizers and projections on training data only. Select checkpoints on validation only. Hide held-out outcomes from exploratory views until the locked study is complete. Keep aborted studies and failed trials visible.
- Provide mock and deterministic tests for split leakage, future-frame leakage, action alignment, wrong time units, coordinate transforms, known analytic RMSE, success denominators, signed gaps, matched seeds, tampered evidence, missing results and interruption handling. Include an offline browser test covering playback, controls, baseline pinning and unavailable states.
- Run pytest, Ruff and the frontend build. Report actual commands, results, unverified paths, hardware observations and any deviation from this plan.
- Deliver a working dashboard, a small reproducible experiment configuration, data and model manifests, raw and verified outputs, a short findings report, an architecture diagram, README instructions and a resource estimate for the next milestone. Link to original sources for dependencies and record redistributability before packaging any weights or datasets.
- At the first review gate, give me a local URL or launch command, one reproducible forecast example, one observed limitation, the measured resource budget and the decision required to proceed. Do not infer approval for later milestones.

**End of Codex goal.**
