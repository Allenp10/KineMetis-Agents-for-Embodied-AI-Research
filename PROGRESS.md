# Progress
- [x] Inspect workspace, runtimes and provider documentation
- [x] Offline vertical slice
- [x] Providers and accounting
- [x] Engineering workspace
- [x] Experiments
- [x] Dashboard, reliability and documentation

## Verified locally on Windows

### World models step 3, part 1: telling luck from a discovery (2 January 2027)

**KineMetis can now search for something better without reporting luck as a discovery.** A campaign makes a fixed number of tries, repeats the best one on recordings that no search may use, and opens the test recordings of that set once if it holds. This is proved on made-up data. Nothing in this part used real recordings, the GPU, a download or a paid service, and the LIBERO test recordings are still sealed.

The [rules](docs/WORLD_MODELS_PLAN.md#step-3-protection-against-lucky-results) were written down and pushed (`d74fb58`) before any campaign ran.

**What is new**

- **Campaigns.** One request from the page, the command line or MCP fixes the ideas, the number of tries, every seed and the GPU limit. The controller then runs the studies one at a time, keeps every try in the list and applies `backend/rules.py`. No agent takes part in that decision.
- **Kept recordings.** Each practice set has a second one, made from other random numbers. No request can name it. A study can only use it with a line in a permanent table, which allows one repeat per campaign.
- **Test recordings that open once.** Only code opens them, only for a repeat that held, and the database refuses a second time. A separate check makes sure that they are scored with exactly the models and position readers of the repeat.
- **Nothing to tune to.** The page shows no pictures, paths or features of kept and test recordings. An exported campaign holds their scores and true positions, so that others can check them.
- **Careful words.** A single study that looks better now says that it has not been repeated on new recordings, so it is not confirmed. It can be repeated once.
- **Restarts.** What a campaign has done is read from its studies, so closing the app loses no try and runs none twice.

**How often a useless idea is confirmed.** `scripts/false_wins.py` trains small models on an idea that cannot help: recorded actions instead of shuffled ones, where the recorded actions are random numbers too. It then puts campaigns together and applies the same rules. Each version takes its turn as the new one.

| | Recorded actions as the new version | Shuffled actions as the new version |
|---|---|---|
| One try looks better | 3.1% | 5.8% |
| A campaign of 20 tries has at least one lucky try | 39% | 61% |
| Lost at the repeat, at the test recordings, or over luck in training | 754, 23 and 2 | 1,144, 78 and 2 |
| **Campaigns that confirm it** | **2 of 2,000, or 0.1%** | **5 of 2,000, or 0.25%** |
| Repeats without a search that would have confirmed it | 1 of 180 | 2 of 180 |

- **What this means.** Searching alone would have announced a discovery in 39 to 61% of these campaigns. With the repeat and the test recordings, 0.1 to 0.25% still do. The limit set beforehand was 2.5%.
- **How precise it is.** The campaigns draw on the same 1,800 models and 96 sets of recordings, so they are not 2,000 separate experiments. The 180 repeats are separate. Going by them, up to about 1% and 2% of campaigns could confirm it (95% limit).
- **Almost useless, not perfectly.** Over all sets, shuffled actions did 0.10 mm better (standard error 0.04), on errors of about 43 mm. That is why each version takes its turn as the new one. A few wins of the shuffled version may be real.

**Proof in the real app.** `scripts/world_study_check.py` with a real controller, real Linux jobs and real training of tiny networks on made-up recordings:

| Case | Result |
|---|---|
| **A useless idea, three tries.** Recorded actions against shuffled ones, where the recorded ones are random | **Not confirmed.** Try 2 looked better by 4.7 mm (95% range 3.2 to 6.4), and tries 1 and 3 did not. The repeat of try 2 found -0.3 mm (-2.9 to 2.6). The test recordings were not opened. |
| **An idea that helps, one try.** The same, where the recorded actions do drive the motion | **Confirmed.** Lead of 19.2 mm in the search, 24.3 mm in the repeat and 27.5 mm on the test recordings. Across the three training runs, 19.7 to 32.1 mm. The repeat and the test recordings were opened once each. |
| The six cases from steps 1 and 2 | Same results as before. The study whose training and controller were killed still ends with exactly the same weights. |

All eight ran in one go, in 20 minutes. The settings of the useless case were picked so that a try would look better by luck. That took some searching, because luck of this kind is rare on these recordings. With one past frame and all 24 training recordings, no three seeds in a row from 0 to 187 gave it. With 4 training recordings, seeds 10 to 12 did, mostly because one run led by 12.7 mm. The search only used recordings that a campaign may search. What the repeat would find was not known beforehand.

**Found and fixed while checking**

- **A loophole in the rules.** Training is exactly repeatable. Running a lucky study again with the same seeds and repeating the copy would have given the same luck a second chance. A campaign now refuses to start if one of its tries shares its settings and any seed with a try that was already repeated.
- **A way to look at kept recordings.** The general file browser could open the folder of a repeat, and with it the forecasts on kept recordings. It now leaves them out.
- **Luck shared between sets.** The first version of the measurement used the same seeds for every set of recordings, so their luck was not independent. Every set now has seeds of its own.
- **PyTorch opened the GPU for work on the processor.** Every practice job took a little GPU memory, and many at once failed. Practice jobs can no longer see the GPU.

**Checks**

- **Tests.** All 261 Windows tests and 78 Linux tests pass, and so do Ruff, the type check and the frontend build. GitHub's checks now also run both campaigns and a short version of the measurement.
- **The page.** The full browser check starts a campaign with two ideas whose lucky try fails its repeat, and repeats a finished study that is then confirmed. I read every new view on a screenshot.

**What it does not show**

- **Real recordings.** Campaigns refuse LIBERO for now. It has no second prepared task, and the code that opens LIBERO test recordings is not written.
- **That small improvements are found.** The rules are strict. In the simulation in the plan, a true lead of 1 mm is confirmed in 4% of campaigns with one try, and a lead of 3 mm in 92%.
- **The exact rate on real data.** How often luck passes depends on how much of it is in the training runs and how much in the recordings. That was measured with tiny models and five recordings per set, not with LIBERO.
- **Protection from the owner of this computer.** Someone who edits the database, runs the research code by hand or approves a command that does can get around the rules. They guard against mistakes, agents and outside assistants.
- **Ideas of its own.** A person lists the ideas. Choosing the next one belongs to step 4.

### World models M2, part 2: DINOv2 against V-JEPA 2 (2 January 2027)

**There is no clear winner. On this task, a world model predicts the moving bowl about equally well with either encoder.** That finishes step 2 of the plan. The rules were fixed and pushed before DINOv2 was downloaded. The operator approved the download and the GPU time.

| Bowl error while it moves | DINOv2 | V-JEPA 2 | DINOv2's lead (95% range) | Position readers alone | Bowl stays still |
|---|---|---|---|---|---|
| 1 step | 7.2 mm | 8.9 mm | 1.7 mm (0.7 to 2.5) | 7.1 and 8.6 mm | 5.8 mm |
| 5 steps | 9.1 mm | 9.6 mm | 0.5 mm (-1.1 to 1.9) | 7.8 and 8.2 mm | 23.2 mm |
| 10 steps | 10.5 mm | 11.0 mm | 0.4 mm (-1.6 to 2.2) | 8.2 and 8.3 mm | 41.9 mm |
| **25 steps, which decides** | **12.5 mm** | **13.0 mm** | **0.5 mm (-0.8 to 1.8)** | 8.2 and 8.3 mm | 84.5 mm |

| Seed, 25 steps | DINOv2 | V-JEPA 2 | DINOv2's lead |
|---|---|---|---|
| 0 | 11.72 mm | 13.62 mm | 1.91 mm |
| 1 | 13.44 mm | 13.18 mm | -0.26 mm |
| 2 | 12.36 mm | 12.20 mm | -0.16 mm |

To count as better, an encoder needed the lower error in all three seeds and a range that excludes zero. DINOv2 had the lower error in one seed, and its range includes zero.

**What this means**

- **The training run matters as much as the encoder.** Seeds of the same encoder differ by up to 1.7 mm. The two encoders differ by 0.5 mm.
- **It rules out a large difference, not a small one.** Going by the spread seen here, the rule would find a true lead of 2 mm about four times in five, and one of 1 mm about one time in three. That is a rough estimate. The range above is over recordings. Over the three training runs it is wider, -2.5 to 3.5 mm.
- **The model uses the robot's actions with DINOv2 too.** Given actions from other moments, its error rises from 12.5 to 51.8 mm.
- **The position readers explain the side results.** At 1 step DINOv2 leads by 1.7 mm, and its reader alone is better by 1.5. It also places the arm 1.6 to 2.2 mm better from 1 to 10 steps, and its reader's lead of about 2.2 mm covers all of that. V-JEPA 2 is 1.0 to 1.2 mm better on a bowl at rest, but that range includes zero and its reader explains at least half. None of these was the main measure.
- **Both had almost stopped improving.** The last 250 updates lowered the error on validation features by less than half a percent.

**Checks**

- **The numbers.** The study's own recheck and the app's recheck found no mismatch. A third script, written before any DINOv2 score existed, applied the rules with its own code and got the same errors and the same answer.
- **The V-JEPA 2 models are exactly those of the first study,** number for number, although the code around training has changed since.
- **The evidence.** All 17 files of study `ebcf066964e7` match the hashes in the app's export, and the code in the export is the code in this repository.
- **DINOv2.** The weights match the published hash. A fresh encoding of a sample from all 42 recordings and 34 extra sets matched the saved features. Every GPU stage of the study ran on made-up data first.
- **Rounding.** Between the GPU and the processor, sampled forecasts differ by at most 0.7% in features and 0.94 mm in positions. The recheck allows 3% and 1.5 mm. The rehearsal had suggested 0.62 mm, so there is less room than expected.
- **Tests.** No code changed in this part. All 219 Windows tests, 70 Linux tests, Ruff, the frontend build and the full browser check pass.

| | Estimate | Measured |
|---|---|---|
| Download | 1.2 GB, a few minutes | 1.2 GB, 33 seconds |
| DINOv2 features | About 50 minutes | 8 minutes |
| The study, started with one command | 2.5 to 3 hours | 1 hour 53 minutes, with no interruptions |
| Disk | About 4 GB | 4.0 GB |
| Hottest GPU reading | | 87 °C |

**What it does not show**

- **Other tasks, cameras or changes to the scene.** It covers one task, one camera and eight validation recordings. The test recordings are still sealed.
- **Planning.** Only prediction was measured. No robot carried anything out.
- **V-JEPA 2 on video.** It is a video model, but here it sees one picture at a time, like DINOv2. Its grasp of motion was not tested.
- **DINOv2 at its best.** Network size, training length and the position reader were chosen with V-JEPA 2. Nothing was tuned for DINOv2.
- **An independent opinion.** The agents were scripted. No AI model or other person has judged the result.

### World models M2, part 1: a study can compare any two settings (1 January 2027)

**A study can now compare two encoders, two histories, two training lengths or two amounts of data, and the settings the agents agree on are the ones that run.** That is everything in step 2 of the plan except the comparison itself. Whole studies are proved on made-up data. On the real recordings, everything after training was rehearsed without the GPU. DINOv2 has not been downloaded, and nothing in this part used the GPU or a paid service.

- **One comparison, many questions.** Two versions of a model differ in exactly one setting. Everything else is the same, including training moments and, where the setting allows it, starting weights. Real against shuffled actions is now one case of this. With the usual settings, the world models come out exactly the same as before, down to the last digit.
- **Limits in code.** Encoder from a list, 1 to 5 past frames, 100 to 4,000 updates and 4 to 34 training recordings. The controller checks the request and every agent proposal. A plan outside the limits, or one that changes what the operator fixed, stops before anything runs.
- **One rule in both directions.** Either version can win: lower error in all three seeds, and a 95% range that excludes zero. Otherwise there is no clear winner. Actions are judged at 10 steps as before, everything else at 25.
- **Encoders need a fair reading.** Each encoder has its own position reader, so a lead could come from better reading instead of better prediction. The finding now says whether the readers alone could explain it.
- **DINOv2.** The encoder code works with a small random model. The weights' size, hash and licence were read from the model page. A study that needs an encoder that has not been prepared pauses before training and says so.
- **Where it starts.** The World Models page shows the exact question, main measure and time before anything starts. The CLI and MCP take the same choices.

**A better position reader, chosen without DINOv2 and without validation recordings.** The old reader had seen too few scenes. It now also learns from 2,040 extra simulator pictures, made from the 34 training recordings by moving the arm and shifting the objects, so the true positions are known. Designs were compared on training recordings that each reader had not seen, in four rounds:

| Reader | Bowl error after pickup | Worst recording |
|---|---|---|
| As before, recordings only | 11.8 mm | 19.8 mm |
| 15 extra pictures per recording | 10.7 mm | 16.7 mm |
| 30 extra pictures per recording | 10.2 mm | 16.1 mm |
| 60 extra pictures per recording | 9.9 mm | 15.7 mm |
| 60, with a fifth of the patches hidden at random | 10.2 mm | 17.7 mm |
| 60, and a network twice as wide | 9.2 mm | 13.8 mm |
| **60, and a network four times as wide (used)** | **9.0 mm** | **13.1 mm** |

The widest network tried is the one used. It beat the next by 0.3 mm. Wider ones and longer training were not tried. With the design fixed, it was measured once on the eight validation recordings. While the bowl moves, its error fell from 10.0 to 8.3 mm, both 10 and 25 steps ahead. Most of what is left is distance from the camera: 11.6 mm, against 6.0 mm across the picture. While the bowl stands still it reads slightly worse than before, 4.0 mm instead of 3.5 at 10 steps.

**Rehearsal on the real recordings.** Copies of the six models from the first real study went through everything that follows training, on the processor: scoring with the new reader, combining, rechecking and exporting. The conclusion is the same. Real actions win in all three seeds, and the 95% range of the lead is 3.5 to 6.7 mm at 10 steps and 7.0 to 12.3 mm at 25.

| Bowl error while it moves, old reader → new reader | 5 steps | 10 steps | 25 steps |
|---|---|---|---|
| Reader alone, on the true future image | 10.1 → 8.2 mm | 10.0 → 8.3 mm | 10.0 → 8.3 mm |
| Trained on real actions | 10.5 → 9.6 mm | 11.0 → 11.0 mm | 12.9 → 13.0 mm |
| Trained on shuffled actions | 12.5 → 12.1 mm | 15.6 → 16.0 mm | 22.1 → 22.7 mm |

- **What the better reader changes.** From 10 steps on, the models' own errors stay about the same. The reader mainly lowers the floor, so a better encoder now has 2.7 mm to gain at 10 steps instead of 1.0, and 4.7 mm at 25 instead of 2.8.
- **The recheck agrees.** It found nothing wrong, and the exported forecasts give the same errors as the scores.
- **Rounding on a GPU should not trip the recheck.** With the GPU's rounding imitated on the processor, 168 sampled forecasts moved by at most 0.41% in features and 0.62 mm in positions. The recheck allows 3% and 1.5 mm.

**Proof.** `scripts/world_study_check.py` with a real controller, real Linux jobs and real training of tiny networks on made-up recordings:

| Case | Result |
|---|---|
| Start a study on the page and leave it alone | Finding saved. Real actions led by 19.2 mm at 10 steps, in all three seeds. |
| Kill a training job, then kill and restart the whole controller | Same finding. All six models have exactly the same weights as without the interruptions. |
| Replace the actions with random numbers | "It is not clear", with a range of -0.7 to 0.7 mm |
| Change a finished model on disk | Stopped, no finding |
| Compare a blurred encoder with a sharp one | The blurred one predicted 23.1 mm worse at 25 steps, and lost in all three seeds. The finding adds that its reader alone could explain that. |
| Let the engineer ask for unusual settings | The finished models have exactly those settings |

- **Earlier results still hold.** The saved review and the study on real recordings both recheck and export with the new code, on a copy of the operator's data. Files of the first studies are read as they are and never rewritten.
- **A correction.** Earlier notes said the encoder ran in full precision. On NVIDIA GPUs, PyTorch keeps only about three digits in the first layer unless told otherwise, and all V-JEPA 2 features were made that way. Results stand, because every model used the same features. `encode --device cpu` imitates it, and its features then differ by 0.015% from the GPU's, against 3% without it.
- **Tests.** All 219 Windows tests and 70 Linux tests pass, and so do Ruff, the frontend build and the full browser check. Trained from the same seed, the old code and the new code give identical models.
- **Not verified.** DINOv2 itself, any comparison other than actions on real recordings, training with the new code on the GPU, and live models that choose settings. The scripted agents still only shorten the training. The estimate for the encoder comparison, 179 GPU minutes plus about 50 to prepare DINOv2's features, comes from the V-JEPA 2 runs.

### World models M1, part 9: the app repeats the three-seed result (1 January 2027)

**One request reproduced the real three-seed result, and every part of the rule fixed beforehand held.** That finishes step 1 of the plan, and M1. The operator approved the run with a limit of 230 GPU minutes. It used the prepared LIBERO recordings, no downloads and no paid service.

| Rule, written before the run | Result |
|---|---|
| One request leads to a saved finding | Yes. One CLI command, 13 jobs, no interruptions. |
| The real-action model wins in every seed and the 95% range excludes zero | Yes. 3 of 3 seeds. The app's range is 3.1 to 6.3 mm. |
| Each of the six errors at 10 steps is within 1.0 mm of the original | Yes. No difference to two decimals: 11.03, 11.27 and 10.81 mm with real actions, 15.02, 16.32 and 15.40 mm with shuffled ones. |
| The average lead is within 0.5 mm of the original 4.55 mm | Yes. 4.55 mm. |

- **The repeat is exact.** All six models have exactly the same weights as the originals, and the combined scores in `seeds.json` are the same byte for byte. The plan expected small rounding differences on the GPU. There were none.
- **The app did train them again.** Each model took 19 to 23 minutes, with 54 checkpoints recorded between 16:33 and 18:41. No study code opens the folder with the original models, and the new files have their own hashes.
- **What it proves.** The app does the same work as the commands run by hand, and training is repeatable on this computer with this software. Seed 0's original shuffled model had been interrupted and resumed, so resuming is exact on real recordings too.
- **What it does not prove.** This is the same calculation again, not new evidence. It says nothing about other seeds, recordings, tasks or cameras.
- **Time and heat.** 137 GPU minutes, cooling included. The app had estimated 172. The hottest reading was 87 °C.
- **Evidence.** Study `1940d353ac4a`, forecasts SHA-256 `a633f86a…`, research code SHA-256 `b379121e…`. Its evidence ZIP exports and matches the app's records. The page was checked in Chrome on a copy of the data, at desktop and phone size.
- **Not verified.** An interruption during a real run through the app, live models in the debate, and a study left running overnight.

### World models M1, part 8: a study that the app runs itself (1 January 2027)

One request now takes a world model study from a plan to a saved finding. This part proves it on made-up data. Part 9 repeats the real three-seed result. Nothing in this part used the GPU, a paid service or a download.

- **What runs.** The engineer proposes, the supervisor questions, and nothing trains before they agree. Then 13 jobs run one at a time: check the recordings, train two models and score them for each of three seeds, combine the seeds, recheck every error with separate code and write the forecasts. The controller recomputes the result, the agents debate it, and the controller checks it again before saving the finding. Both agents are still scripted.
- **Agents cannot raise a limit.** They may only shorten the training. The GPU limit and its approval belong to each request.
- **Where it starts.** The World Models page, `research run --protocol world_study`, or one MCP grant. The debate is always on.

**Proof.** `scripts/world_study_check.py` used a real controller, real Linux jobs and real training of tiny networks on made-up recordings:

| Case | Result |
|---|---|
| One request, sent as the page sends it, and no other command | Finding saved. Lead of 19.1 mm at 10 steps, 95% range 13.9 to 23.1 mm. |
| Started from the CLI. Training killed halfway, then the controller killed during another model | Same finding. Both jobs resumed from their checkpoints and no other job ran twice. **All six models have exactly the same weights as in the unbroken run.** |
| Started over MCP. The actions are random numbers | No clear result, as it should be. Lower error in 1 of 3 runs, 95% range -0.7 to 0.6 mm. |
| A finished model changed on disk | Blocked at the next job. No finding. |

The four cases ran twice with the same results. Each run took seven to nine minutes, three cases at a time.

- **Also blocked in tests:** a wrong number, another model's hash, other seeds, an extra or missing file, a changed job order, changed code, and forecasts changed during the debate.
- **Interruptions.** Training resumes by itself from a recorded checkpoint, at most three times per job. Every other interrupted job waits for the operator. A busy GPU makes the study wait. At the GPU limit it pauses and keeps its checkpoint.
- **The recheck now covers everything.** `verify.py` recomputes arm, still-bowl and feature errors, the reference errors, both intervals and the decision. On the finished real result it found no mismatch. The controller also recomputes the arm and still-bowl errors when an export has them.
- **The robot data check now passes or fails.** It passed on the real recordings in 22 seconds. A study on real recordings will not train without a pass.
- **A gap found by the new tests.** A wrong window count in `seeds.json` went unnoticed. It is now checked. The real result was not affected.
- **MCP and CLI.** Both now return the finding in one sentence and say plainly when KineMetis is not running.
- **GitHub checks** now lint and test `worldmodel/` and run three of the cases above, without a GPU.
- **Tests.** 189 tests pass on Windows, 47 of them new, and one file is skipped because it needs `numpy`. 49 world model tests pass in the Linux environment. Ruff, TypeScript, the Vite build and the full Chrome check pass. The Chrome check runs a study with stand-in jobs.
- **A second version exists.** Another session built its own step 1 at the same time, on the old branch `research/world-models` (`ead4e7c`). It is not merged, because both versions use the same file names in different ways. Its notes say it has not run on Windows or on real recordings. Two of its ideas are worth adding here later: live agents may cite only checked numbers, and GridWorld studies started over MCP include the debate.
- **Not verified in this part.** A study on real recordings or on the GPU, live models in the debate, and a study left running overnight. The time estimate of 172 GPU minutes comes from earlier runs.

### World models M1, part 7: the agent review (1 January 2027)

The engineer and supervisor reviewed the three-seed result. The verdict appears on the World Models page. **Both agents are scripted.** They follow fixed rules, so this shows that the review process works on a real result. It is not an independent judgement of the science.

- **Verdict.** The claim that the model uses the robot's actions was accepted for one task, one camera and eight validation recordings only. Planning, other tasks and other cameras remain open.
- **The controller checks first.** `backend/world_review.py` recomputes the moving-bowl errors and the decision from the saved paths before either agent speaks, and again before publishing. It shares no code with `worldmodel/`. It found leads of 4.00, 5.05 and 4.59 mm at 10 steps, and every reported error matched within 0.05 mm.
- **Its interval is a fresh estimate.** Resampling recordings again gave 3.05 to 6.27 mm, against 3.02 to 6.34 mm in part 5. The two use different random draws and are not compared automatically.
- **The exchange.** The supervisor challenged seed 0, which has the smallest lead. All seeds share the same eight recordings, so it asked what could be claimed beyond them. The engineer limited the claim and the supervisor accepted.
- **What stops a review.** Reported numbers that do not match, forecasts that change during the review, an agreed direction that contradicts the measurements, or an escalation. In each case nothing is published. Unfavourable and unclear results are published as they are.
- **Tied to the evidence.** A review names the SHA-256 of the forecasts it covers. If they change, the page marks it out of date and its export is refused.
- **Cost.** About one second, no GPU, no model calls and no spending.
- **Proposed next.** Carry out the edited actions in the simulator and compare each outcome with the prediction, before any planning. Nothing starts without the operator.
- **Tests.** 142 tests pass on Windows, 11 of them new. 19 world model tests pass in the Linux environment. Ruff, TypeScript, the Vite build and the full Chrome check pass. The Chrome check uses made-up data.
- **Still open in M1.** A world-model study that the app runs itself, from proposal to finding. That is step 1 in Part 0 of [the plan](docs/WORLD_MODELS_PLAN.md), which also moves the online version out of the current goal. Live models have not taken part in this review.

### Orchestration, CLI and MCP check (1 January 2027)

Nothing in the app was changed. The goal, done criteria and gaps are in Part 0 of [the plan](docs/WORLD_MODELS_PLAN.md).

- **CLI.** On Linux against a live controller with scripted agents, the budget, MCP and research commands worked. A debated GridWorld study ran from start to finish.
- **MCP.** Claude Code registered the server and connected, which was unverified before. It did not call a tool. The bundled client ran one study with a one-time grant, and a second use was refused.
- **Found.** A study started over MCP has no debate. Neither path can start a world-model study. The error for a stopped controller is vague.
- **On the operator's computer.** Codex's `config.toml` does not mention the server. The main project database, covering 28 to 31 December, has no MCP study and no used grant. Read-only MCP calls leave no record, so they cannot be ruled out. Other assistants' settings were not checked.
- **Tests.** The 8 budget, CLI and MCP tests pass. The full suite was not run, because only documents changed.

### World models M1, part 6: the World Models page (1 January 2027)

The dashboard opens on a page that explores the saved forecasts. It runs on this computer only. Nothing was published.

- **What it shows.** Any moment of the eight validation recordings, up to 25 steps ahead. The real path is solid and predictions are dashed, drawn on the real camera frame. Controls change the recording, moment, length, model, training run and actions. One setup can be pinned and compared with another.
- **Edited actions.** Hold still, half speed, opposite direction, gripper stays open, and actions from another moment. These have no real outcome, so the page hides the real path and the error, and says so. They have not been checked in the simulator.
- **Sliders never start a job.** `worldmodel/export.py` saved 962 starting moments for six models and six action choices, 43 MB in total. It took about seven minutes including cooling and trained only the small position readers again.
- **Same numbers as the study.** The export refuses to finish unless its forecasts match the scored ones. The largest gap was 0.000 mm. A separate decode of the page's files reproduced every reported moving-bowl error within 0.01 mm. One 5-step window differed, because the page stores positions in tenths of a millimetre.
- **Paths on the image** use the simulator's camera position. In all eight recordings the marks sat on the base of the bowl. This was checked by eye.
- **Serving.** `GET /api/world-model` and its file route need the operator sign-in, serve only listed files whose SHA-256 still matches, and refuse any export not labelled validation.
- **Not built yet.** Camera, lighting and object changes, other encoders, the static online version and the agent review.
- **Tests.** 131 tests pass on Windows, seven of them new. 19 world model tests pass in the Linux environment. Ruff, TypeScript and the Vite build pass. The full Chrome check passes with made-up data, which the page labels as synthetic, including a narrow screen. The page was also opened on the real forecasts with no page errors or failed requests.
- Forecast manifest SHA-256 `8295f3055acd9cd10dca0fcc9b4b8a35fe88bd94ebf357b2076f47903ff4f15e`, in `.local`, not in Git.

### World models M1, part 5: the result over three training seeds (1 January 2027)

Development result on one task and eight validation demonstrations. The test split stayed sealed. The agents have not reviewed it yet.

- **The result holds: the model uses the actions in all three seeds.** The rule was pushed in `1a381ca` before seeds 1 and 2 were scored. Seed 0 had already been seen. The rule needs a lower error than the shuffled-action control in every seed, and a 95% interval of the seed-averaged difference that excludes zero.

| Bowl error at 10 steps while it moves, 564 windows | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Trained on real actions | 11.03 mm | 11.27 mm | 10.81 mm |
| Trained on shuffled actions | 15.02 mm | 16.32 mm | 15.40 mm |
| Difference | -4.00 mm | -5.05 mm | -4.59 mm |

| Average over seeds, while the bowl moves | 1 step | 5 steps | **10 steps (main)** | 25 steps |
|---|---|---|---|---|
| Real minus shuffled | -0.33 mm | -2.00 mm | **-4.55 mm** | -9.29 mm |
| 95% interval over demonstrations | -0.49 to -0.16 | -3.35 to -0.82 | **-6.34 to -3.02** | -11.79 to -6.60 |
| 95% interval over seeds | -0.41 to -0.26 | -2.82 to -1.19 | **-5.86 to -3.23** | -10.59 to -7.99 |

- Errors are per coordinate. For comparison at 10 steps, assuming the bowl stays still gives 41.41 mm and the reader shown the true future frame gives 10.00 mm.
- The real-action model was better in all eight demonstrations in every seed. `demo_49` stayed the worst, at 21.5 to 23.0 mm.
- **Correction to part 4.** Seed 0 was slightly worse than its control while the bowl was still. That did not repeat. Over three seeds the difference changes sign, and its average is within 0.1 mm of zero at every horizon.
- Given the wrong actions, the real-action models had 10-step errors of 24.4 to 26.1 mm.
- **Still not shown.** One task, one camera and eight demonstrations. The seeds share the same training data, position readers and validation windows, so they only test training randomness. No new actions have been checked against the simulator.
- `worldmodel/verify.py` recomputed the moving-bowl errors of seeds 1 and 2, the three-seed differences and the decision with no mismatch. It does not cover still-bowl, arm or feature errors.
- Training and scoring four models took 85 minutes including cooling, about 20 minutes per model. Seed 0 took about 35 minutes per model.
- SHA-256, files on the Linux drive only: `real-1.pt` `fb175336b9694d1e5b46edbfec5d2a9b9757c327aeae7f313d3dc0aad205af9a`, `shuffled-1.pt` `f6b88fe3ec503ee675165b168b4bb37ac91180c11e1b2b9ac781edc248240cbe`, `real-2.pt` `295cb7c4d03df1e29c33a2dd6e3f9b33d60511a073d57e857eada361834db8fb`, `shuffled-2.pt` `4184897cc70e5fe7897792bf8aee98f7321a8865d30d8c11e8b89694e244b017`, `forecasts-1.npz` `9275f4b6dc69f4878766991da547691b40ffb0b952c7a058336f6f76eb63140f`, `forecasts-2.npz` `1a82c5cf3440c89e0a5bc785cccb469ca85dcbdad06105f2360f7a05d34e9348`, `seeds.json` `15bcbbda12ff1831607fc57ceefa4b0792ec908cc02127e17008f75ac83cea19`.
- **Tests.** The 124 existing tests, Ruff, TypeScript and the Vite production build pass on Windows. The 17 world model tests pass in the Linux environment.

### World models M1, part 4: first world model against a shuffled-action control (1 January 2027)

First signal from one training seed, one task and eight validation demonstrations. Not a finding yet. The test split stayed sealed.

- **The model uses the actions.** The rule was set before any score: the real-action model must have lower bowl error at 10 steps while the bowl moves, and the 95% interval of the difference must exclude zero.

| Bowl error while it moves | 1 step | 5 steps | **10 steps (main)** | 25 steps |
|---|---|---|---|---|
| Windows | 337 | 501 | **564** | 577 |
| Trained on real actions | 11.11 mm | 10.73 mm | **11.03 mm** | 13.09 mm |
| Trained on shuffled actions | 11.41 mm | 12.36 mm | **15.02 mm** | 21.78 mm |
| Real-action model given the wrong actions | 10.84 mm | 15.66 mm | **24.90 mm** | 45.77 mm |
| Bowl stays still, read from the current frame | 12.06 mm | 23.94 mm | **41.41 mm** | 83.65 mm |
| Reader shown the true future frame | 11.17 mm | 10.09 mm | **10.00 mm** | 10.01 mm |
| Real minus shuffled, 95% interval | -0.55 to -0.16 | -2.70 to -0.56 | **-5.18 to -2.91** | -11.07 to -6.29 |

- Errors are per coordinate. Intervals resample the eight demonstrations. They do not cover training seeds or other tasks.
- At 10 steps the real-action model was better in all eight demonstrations. `demo_49` was again the worst, at 21.5 mm.
- **Where the real-action model was worse.** While the bowl was still, its error was slightly higher than the control at 5 steps (4.15 against 3.94 mm) and 25 steps (2.86 against 2.09 mm), with intervals that exclude zero.
- **One step shows nothing useful,** as the grid check predicted. All errors there are about the size of the reader's own error.
- **The control is strong for a reason.** All demonstrations perform the same task in a similar way, so a model that ignores actions can still continue the usual motion.
- **Not shown.** All actions came from successful demonstrations. Wrong actions make the forecast worse, which shows the model reacts to them, not that it predicts their true outcome. That needs new actions replayed in the simulator before any planning.
- 25-step forecasts run beyond the 10 steps used in training.
- Both models have 3.8 million parameters and shared starting weights, batches, dropout and 2,000 updates. Final weights were scored. Ten-step validation feature error ended at 0.228 (real) and 0.245 (shuffled).
- The job was stopped after the real-action model finished and the control had reached 250 updates. The control resumed from that checkpoint. GPU time including cooling and the timing run was about 75 minutes.
- `worldmodel/verify.py --forecasts 0` recomputed the moving-bowl errors and window counts with no mismatch, and its own resampling gave intervals within 0.03 mm. It does not cover still-bowl, arm or feature errors.
- Saved on the Linux drive, not in Git. SHA-256: `real-0.pt` `262a73bf482dc4e486877069b47ea80e32f270f00b4a703f15fbaa54ef5f4b91`, `shuffled-0.pt` `a69f335ea5d21603b41e6645769b73644876ac002e39d52581496bd889b8cc5f`, `forecasts-0.npz` `946a6b454776ccbc050f90f14baa8ba0c175644fc1599dab4cb5e6bbebfdf238`.
- **Tests.** The 124 existing tests and Ruff pass on Windows. The 15 world model tests pass in the Linux environment. TypeScript and the Vite production build passed with no frontend changes.

### World models M1, part 3: 8x8 or 16x16 patch grid (31 December 2026)

Development result on one task and eight validation demonstrations. No world model was trained and the test split stayed sealed.

- **Decision: keep 8x8.** The rule was set before any result: keep 8x8 unless it raises bowl error after pickup by 2 mm or more, for the attention reader.

| Bowl error after pickup, 577 frames | 8x8 | 16x16 | Difference (95% interval) |
|---|---|---|---|
| Attention reader, three seeds | 10.38 mm | 10.27 mm | +0.12 mm (-0.56 to 0.75) |
| Ridge regression | 11.24 mm | 11.10 mm | +0.14 mm (-0.35 to 0.71) |
| Always guess the average training position | 77.79 mm | 77.79 mm | |

- Errors are per coordinate. Intervals resample eight demonstrations and do not cover other tasks.
- **Arm position is mixed.** After pickup, 8x8 was 1.24 mm worse with the attention reader (0.89 to 1.55) and 0.56 mm better with ridge (-1.55 to 0.35). The 16x16 ridge strength was the smallest value tried, so its best setting may lie outside the range.
- **The reader limits what can be shown.** Over windows where the bowl moves, assuming it stays still is wrong by 5.8, 23.2, 41.9 and 84.5 mm at 1, 5, 10 and 25 steps. The 8x8 reader is wrong by 10 to 11 mm even when given the true future frame. One-step bowl forecasts therefore cannot be judged through this reader. The main 10-step measure can.
- Readers fit training data to about 2 mm but validation to about 8 mm over all frames, and `demo_49` was about twice as bad as the others. With 34 training demonstrations, some overfitting is likely.
- `worldmodel/verify.py` recomputed every bowl error from saved arrays with no mismatch. It does not cover arm errors or intervals.
- The first attempt stopped before any comparison, because a game was using the GPU. Finished readers are now saved as they complete.
- **Tests.** The 124 existing tests and Ruff pass on Windows. The 12 world model tests pass in the Linux environment.

### World models M1, part 2: rendered frames and V-JEPA 2 features (31 December 2026)

Nothing has been trained. The eight test demonstrations were not rendered or encoded.

- **Rendered** 42 training and validation demonstrations (4,946 frames) at 256 pixels from saved states, in 509 seconds with two CPU processes. Each process needs about 2.5 GB. A first attempt with four nearly exhausted the 7.5 GB available to Linux and was stopped. Its eight finished files were identical to the later ones.
- **Encoded** every frame with V-JEPA 2 in `float32`. All 256 patch features per frame are stored as `float16`. Frames and features take 2.9 GB, outside the repository.
- **Checked.** All file hashes match the manifest. One frame per demonstration was encoded again on its own and matched the stored features (lowest cosine 1.0 to six places). In all 42 demonstrations the stored LIBERO images fit the render one step later better than the same step, which extends the earlier three-demonstration timing check.
- **Heat limits this laptop.** The GPU reached 93 C and dropped to 210 MHz during the first 20 demonstrations. The encoder now waits at 85 C and resumes at 75 C. For the other 22 it ran at 35 frames per second but spent 990 of 1,088 seconds waiting. Training time must be estimated from sustained speed, not short tests.
- **Tests.** The 124 existing tests and Ruff pass on Windows. The nine world model tests pass in the Linux environment.

### World models M1, part 1: data and encoder checks (31 December 2026)

M1 is not complete. No world model has been trained, and there is no forecast, demo page or agent round yet. The test split (8 of 50 demonstrations) was not opened by any check.

- **Inputs.** One LIBERO Spatial task (50 demonstrations, 5,882 steps) and V-JEPA 2 ViT-L, at pinned revisions with matching SHA-256 hashes. See [worldmodel/README.md](worldmodel/README.md).
- **Timing.** LIBERO saves each state before its action, but the image and arm reading after it. Arm error against the saved states was 0.3 mm with a one-step shift and 7.4 mm without. Images also matched best one step later. Checked on three training demonstrations.
- **Robot conventions, same three demonstrations.** 20 Hz, relative end-effector control, actions from -1 to 1, 0.05 m position scale, and +1 closes the gripper. Each position action correlated 0.91 to 0.98 with motion on its own axis. Rotation axes were not separately tested. Stored images are upside down and not mirrored.
- **Bowl position** was recovered from saved states. The target bowl travelled 214 to 252 mm in those three demonstrations.
- **Replay.** 41 of 42 training and validation demonstrations still succeed when their actions are replayed in MuJoCo 3.3.7. `demo_0` misses its grasp. Single steps from the true state drift 0.075 mm on average for the bowl (worst 4.35 mm) and 0.039 mm for the arm (worst 3.81 mm). The arm controller must be reset after jumping to a saved state.
- **V-JEPA 2 on the RTX 3070 Ti Laptop.** `float32`: 44 frames per second at batch 16, peak 1,379 MiB allocated. `float16`: 112 frames per second, 707 MiB. `bfloat16` changed some patch features badly (lowest cosine 0.29 against `float32`) and `float16` slightly (0.90), so `float32` is the default. Measured on eight frames from one episode video.
- **Tests.** The 124 existing tests and Ruff pass on Windows. The six new tests pass in the Linux environment and are skipped where numpy is missing, which includes the current Windows environment. The frontend was not changed or rebuilt.

### World models M0: first live LIBERO episode (31 December 2026)

- **M0 is complete.** The second approved run finished one SmolVLA episode on LIBERO Spatial task 0 with seed 42. It succeeded: 1 of 1, which cannot establish a success rate (the evaluator's 95% interval is 20.7% to 100%). The controller accepted the evidence. Both recorded SHA-256 hashes were recomputed and matched, and the 77-frame video was inspected and shows the bowl placed on the plate. The policy was not independently replayed.
- Timing: 328 seconds in total, mostly loading. LeRobot imports took 191 seconds. The evaluator reported 49 seconds for evaluation including the recording.
- Device memory peaked at 3,165 MiB from a 2,010 MiB baseline, so about 1.2 GB was added. Readings are device-wide samples every few seconds and can miss short peaks.
- The first approved run failed after 213 seconds, at the first simulator reset and before any robot action. It has no score and its record is kept.
- Cause: WSL denies this user access to `/dev/dri/renderD128`, so the first EGL device cannot start. The readiness check tried every device and passed on the second. Robosuite reads `CUDA_VISIBLE_DEVICES=0` as an EGL device number and tried only the first. The error was reproduced without the policy.
- Fix: the runner finds a device that starts, checks that same device and passes it to the simulator. It no longer sets `CUDA_VISIBLE_DEVICES`. A regression test covers a blocked first device.
- Checked before the second run without loading the policy: all 11 readiness checks, a LIBERO reset, 20 idle steps and an MP4 through LeRobot's own code.
- Rendering uses the CPU (llvmpipe) at 0.25 to 0.39 seconds per step for two 360-pixel cameras. Cold imports from the Windows drive took about 200 seconds.

### P1 negotiation and compute accounting

- In five simulated agent reviews, KineMetis blocked publication for a mismatched seed, a claim that contradicted the data, an unresolved dispute and an explicit escalation. It published the fifth study after the supervisor accepted the engineer’s second response.
- GridWorld research can run an evidence challenge on every comparison. Ordinary engineering tasks can opt into one counterproposal per revision. Neither path changes permissions, review criteria or the research design.
- Migration 006 records active task wall time and occupancy of the managed LIBERO GPU slot. The dashboard, authenticated API, CLI and read-only MCP tool show usage. No budget-aware planning or automatic allocation was added.
- A scripted offline study ran 18 CPU training jobs. On seeds 11, 22 and 33, learning rates 0.3 and 0.7 improved mean alternate-start return by 6.778 and 7.467 points respectively against the 0.1 baseline. The selected 0.7 rate improved it by 15.889 points on seeds 34, 35 and 36. The negotiation limited the conclusion to these measurements. The original run recorded 19.782 active seconds and zero GPU hours. A fresh CLI run recorded 21.438 active seconds and reproduced every paired difference and negotiation. Local report, ledger and archive are in `research-results/p1-332be4ae87cf`.
- Windows testing passed with 107 pytest cases and one Starlette TestClient deprecation warning. Ruff lint and format checks passed for 64 files. The MCP client integration test caught a missing CLI choice for `compute_status`. The corrected client matched the compute endpoint in the full rerun.
- Disposable headless Chrome completed 12 tasks including an engineering counterproposal, negotiated research, checked export and compute selection. The frontend build passed. Mocked LIBERO checks covered both successful and failed GPU slot accounting. No paid provider or live GPU workload was run for P1. The ledger excludes external inference and custom GPU jobs. It does not impose compute-time caps.

### P0 budget and MCP controls

- The controller enforces project, UTC-day, role and task limits, counting pending requests and recovered reservations. Role and daily caps default to unset. No operator settings were changed. Usage & costs shows each balance.
- The CLI supports inspecting and changing limits, auditing usage, submitting bounded studies and generating MCP configuration. The SDK stdio server defaults to read-only. The engineer can receive a single-use offline study grant. See [operator commands](docs/MCP_CLI.md).
- Windows Python 3.12 checks passed with 95 pytest tests and one Starlette TestClient deprecation warning, Ruff lint and formatting for 61 files, pip check, TypeScript and the production Vite build. Disposable headless Chrome completed 12 workflows including the spending table. SDK sessions ran against an isolated loopback controller using mock model providers, exercised real offline GridWorld, and rejected unauthorized tools and duplicate grants. Recovery tests included cancellation and restart.
- External host registration, hosted billing, live robot control and non-Windows runtimes remain unverified. The existing operator controller was left running as found. Restart after active work finishes to load the new routes and migration.

### Adaptive reach milestone

- The scheduler ran a CPU MuJoCo 3.3.7 study with seed 20261230. It used 248 of 312 permitted reaches on 44 distinct targets. The shared-gain control matched the baseline, so the runner skipped duplicate controls.
- Tuning selected 2.5 / 1.25 shoulder and elbow damping. Confirmation yielded +1.998 mm mean reduction (paired 95% interval −0.032 to +4.172 mm). Replication yielded +5.337 mm (+3.323 to +7.445 mm). Only replication met the decision rule. Retain the 2.5 / 2.5 baseline.
- The exported kit reproduced all five raw batch hashes locally. A separate script using the archived XML and MuJoCo reconstructed all 25,048 recorded frames exactly. Per-rollout error differences were below 2e-14 mm. The local kit and checks are in the ignored `research-results/reach-20261230` folder. See [Simulation Lab](docs/SIMULATION.md#adaptive-reach-study) for reproduction.
- 87 pytest cases passed with one Starlette TestClient deprecation warning. Ruff lint and format checks passed on 56 files. TypeScript and the Vite production build passed. Disposable headless Chrome completed 12 tasks including the adaptive simulation, verified export download and checked the 390 px layout.
- The study uses a fixed research question and bounded parameter search. No paid provider, SmolVLA, GPU or robot was used in this milestone. Cross-machine reproduction, contact dynamics and hardware transfer remain unverified.

### Simulation recovery and project memory

- 81 pytest tests passed. One Starlette TestClient/httpx deprecation warning remains. Ruff lint and formatting passed on 53 Python files. TypeScript and the Vite production build passed. The isolated Chrome run completed 11 tasks with mock providers and exercised the simulation archive, memory search, annotations and source task links. The stopped-run inspection path was tested through the API.
- The first WSL evaluation stopped before saving an episode result. Its journal only confirmed process launch. A read-only inspection found no evaluation record. No process remained and the Linux evaluation lock was free. The unknown outcome was left unresolved. No automatic replay, paid service, live hosted model generation, physical control or modification to the existing operator workspace.
- Ubuntu WSL setup completed with Python 3.12.16, LeRobot 0.7.1, torch 2.15.0, hf-libero 0.1.6, MuJoCo 3.3.7 and Transformers 5.22.2. The 143 installed package versions passed pip check and the offline constraint check. The policy, vision model and 586 scene files were cached. A fresh environment check passed all 11 prerequisites in 37 seconds. Separate cold imports took 255 seconds for the evaluator and 17 seconds for LIBERO. The SmolVLA policy module imported too. These checks did not perform inference.
- A fresh four-target CPU run reproduced the 68.74 mm reduction. All checksums in the CPU and readiness ZIPs were independently checked. Simulated LIBERO cases verified rejection of missing, mismatched and altered evidence, including an interrupted run that still had a matching completion record. Live episode inference, metrics and video remain unverified.

### Bounded studies, checkpoint comparisons and Simulation Lab

- 75 pytest tests passed with one Starlette TestClient/httpx deprecation warning. Ruff lint and formatting passed on 52 Python files. TypeScript and the Vite production build passed. The disposable Chrome test completed 11 tasks, including a three-round study, review panel, checked ZIP export, registry download, MuJoCo replay and narrow-screen checks. Mock providers only.
- One offline study trained 24 policies and indexed 48 checkpoints. Against baseline 0.1, candidates 0.3, 0.6 and 0.8 improved mean alternate-start return by 6.78, 9.97 and 12.42 on seeds 11, 22, 33. The selected 0.8 candidate improved the mean by 18.48 on seeds 34, 35, 36 with population SD 5.69. The checked archive contained 99 files including its checksum list. These results cover one deterministic map.
- Real Windows CPU MuJoCo 3.3.7, four matched targets and seed 42 gave mean tip errors of 118.23 mm and 49.49 mm. Real CPU CartPole PPO training for 6,144 steps per seed gave validation-selected and final held-out returns of 477.44 and 360.08 on training seed 42, and 412.32 and 412.32 on seed 43. These use the new fixed set of 25 test resets. All six checkpoint records were indexed.
- Tests rejected modified screening files and checkpoint downloads, unapproved rates, bad held-out records, invalid LIBERO counts and changed video bytes. Synthetic GPU jobs tested stale and low memory readings, one evaluation slot and expired launch authority. A completed zero-success episode is accepted.
- Live hosted API keys, GPT and DeepSeek generation, physical actuation and Docker remain untested. No paid requests or physical control. An older running operator session and its paused work were left alone. The new executable paths were tested with isolated data directories.

### Earlier Research Center and hosted model selection

- 65 pytest tests passed with one Starlette TestClient/httpx deprecation warning. Ruff lint and formatting passed on 42 Python files. TypeScript and the production Vite build passed using the installed dependencies.
- The disposable Chrome test completed nine tasks. It exercised an offline paired research round, fresh seed preparation, policy replay, mobile layout, a separate required GridWorld score of 11, and both model pickers with synthetic catalogs. Transport tests used mock OpenAI and DeepSeek streams and session keys. They verified role routing, missing stream completion, key removal, restart behavior and secret exclusion from state, events and SQLite.
- Independent CPU run with 100 episodes per arm on seeds 11, 22 and 33 verified both checkpoints for six runs. Mean alternate-start return changed from −4.90 to 1.88, a paired difference of +6.78 with population SD 1.09. The original start scored 11 for every final policy. The result describes this fixed map only. A separate test modified a saved Q table and confirmed publication stopped.
- No live provider catalog or generation, WSL2, Docker, GPU, SmolVLA/LIBERO or physical hardware was exercised in this pass. The existing operator's paused task was left untouched. The new dashboard and backend were tested with temporary controllers. Restart older controllers to serve the new API.

### Earlier checks

- Apache 2.0 release checks verified the Python wheel's license expression and three notice files. The production dashboard included 80 dependency license entries, the project license and notices, and Swagger UI's separate upstream notices. All seven mock browser tasks passed with this build.

- Python 3.12 environment, locked frontend install, TypeScript and Vite production build. Ruff and Prettier checks passed. 56 pytest cases passed with one Starlette TestClient/httpx deprecation warning. Seven disposable browser tasks completed.
- Mock Ollama streams verified full instruction retention across context growth, rejection of interrupted responses, file recovery with one approval for the assembled write, checkpoint reuse, bounded retries, accounting and independent revision requests. Six placeholder files reached a separate simulated reviewer. Missing or blank files blocked premature approval. Repeated identical searches still paused the task.
- Separate synthetic GPU checks on an 8 GB RTX 3070 Ti Laptop confirmed 8,192-token windows for Qwen 3.5 4B and 9B with one model loaded at a time. The initial 4B response hit the output limit. The structured worker setting returned a valid action with 4,668 input and 95 output tokens through the adapter. The 9B supervisor used some system memory. An ambiguous marker test missed a check. With an explicit file-existence criterion, the supervisor retained the opening marker, flagged the missing file and requested revision in 95.5 seconds.
- The dashboard restarted with authentication and task history intact. The saved local pair uses 8,192 context and 3,072 output tokens, three worker retries, two supervisor retries and one concurrent task. An offline checkpoint check identified the next missing file. The live research job was left untouched. No SmolVLA setup or benchmark was run.
- A clean frozen-lockfile install, build and pnpm audit passed after blocking the optional Scarf install script flagged by the first hosted run.
- Security pass verified authentication and rotation, request origin checks, command restrictions, approval after restart, blocked provider profiles, key destination checks and redaction. The local controller rejected unauthenticated requests and preserved the saved task count after restart. Custom commands are disabled.
- Verified the local Swagger UI and authenticated event stream with the disposable Chrome test. Gitleaks detected a synthetic operator credential, actionlint accepted the CI workflow, pnpm audit found no known advisories and PyPI metadata reported no active advisories for the 41 checked pins. These results are a snapshot.
- Disposable Chrome end-to-end run completed seven tasks, including human approval, revision, training, a queued three-seed study, history replay and file inspection. Inspected desktop, mobile and study renderings.
- Verified the README examples in a separate mock workspace. The two validator approvals covered `RRRDD` and its correction to `RRRDDD`. GridWorld seeds 11, 22 and 33 each reached the goal with a final evaluation of 11. Inspected both README screenshots and checked the local links.
- Local FastAPI dashboard and API served on 127.0.0.1:8765. SQLite history survived restarts. The .env file is ignored. New workspaces default to mock providers.
- The Ollama service on 127.0.0.1:11434 listed qwen3.5:4b and qwen3.5:9b through both inventory endpoints. Dashboard preset selection verified without a generation request.

## Scope and future work

- Docker runner arguments and failure handling were tested with a simulated launch. Live container isolation remains unverified. GitHub secret scanning, push protection, private vulnerability reporting and Dependabot alerts are enabled. See the [public workflow results](https://github.com/Allenp10/KineMetis-Agents-for-Embodied-AI-Research/actions/workflows/checks.yml) and [security policy](SECURITY.md).

- Automated provider tests use synthetic HTTP responses. Larger GPU context windows, end-to-end live research generation, live multipart recovery and hosted providers remain unverified.
- The service is designed for a trusted single operator. Host commands require careful review. Docker and Compose are supplied but could not be run here because the Docker CLI is absent on Windows and in Ubuntu. Linux and macOS launchers remain unverified.
- MuJoCo CPU simulation and a fixed LeRobot evaluation path are implemented. Remaining work includes GPU training, ROS 2, Isaac Sim/Lab, external tracking, vector retrieval and distributed storage. Custom training and evaluation jobs can use the JSONL adapter. Codex was evaluated as a potential nested executor only.
- Use scripts/browser_check.py for isolated UI verification and rerun pytest, Ruff and the frontend build after changes. Next engineering priorities include storage pagination, production sandboxing and provider-specific contract verification subject to operator authorization.
