# World model research code

Runs in a Linux GPU environment and never imports `backend`. The plan is in
[WORLD_MODELS_PLAN.md](../docs/WORLD_MODELS_PLAN.md) and measured results are in
[PROGRESS.md](../PROGRESS.md). A study compares two versions of a world model that differ in one
setting, with three seeds each, and KineMetis runs it by itself. On real recordings it has compared
real with shuffled actions, and DINOv2 with V-JEPA 2. There is no planner yet.

## Pinned inputs

| Input | Source and revision | SHA-256 |
|---|---|---|
| LIBERO demonstrations, one task (Apache 2.0) | `yifengzhu-hf/LIBERO-datasets` at `f13aa24a3da8c43c7225569f28c562979fa0e35a` | `75ede0cf5fbfc925093671b55032ad80f1b1f1cf35442ec6c663460d37d3e0b3` |
| V-JEPA 2 ViT-L weights (MIT) | `facebook/vjepa2-vitl-fpc64-256` at `b3c1679b7c34d3255ef3547f27c7b226aefab26f` | `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b` |
| DINOv2 ViT-L weights (Apache 2.0) | `facebook/dinov2-large` at `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c` | `399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23` |

The task is `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate`.
Packages are those of the LIBERO runner, plus `h5py` 3.16.0.

## Rules learned from the data

- **Time.** LIBERO saves each state before its action, but each image and arm reading after
  it. Render images from saved states. Do not pair a stored image with the same row's action.
- **Images.** Stored images and fresh simulator renders are both upside down. Flip them
  vertically only. Rotating by 180 degrees also mirrors the scene.
- **Precision.** Run the encoder in `float32`. Half precision changed patch features, and
  `bfloat16` changed them badly. There is one exception that earlier notes missed: on NVIDIA GPUs,
  PyTorch keeps only about three digits in an encoder's first layer unless told otherwise. All
  V-JEPA 2 features so far were made that way, and results stand. `encode --device cpu` imitates it.
  Features from the processor then differ by 0.015%, against 3% without it.
- **Jumping to a state.** Setting a simulator state does not reset the arm controller. Reload
  the scene first, or the next step can be wrong by about a centimetre.
- **Grid.** Use 8x8 patches. 16x16 did not locate the bowl meaningfully better.
- **One-step bowl error.** Do not use it to judge a model. The position reader is less accurate
  than the movement it would measure.
- **Position reader.** It turns features into arm and bowl positions, so it limits what any study
  can show. Each encoder gets its own, made in the same way before any model is trained. It learns
  from the training recordings and from extra simulator pictures with known positions.
- **Test data.** `Demos` refuses to open the test split. Only the last step of a campaign may use
  test recordings, and so far only made-up ones. See [Run a campaign](#run-a-campaign).

## Run a study

KineMetis runs the whole three-seed study from one request on the **World Models** page, the
[command line or MCP](../docs/MCP_CLI.md#run-a-world-model-study). It checks the recordings, makes
the position reader, trains both models for each seed, scores them, rechecks every error with
separate code and writes the forecasts. Then the engineer and supervisor review the result.

| Setting | Values for `table_center` | Usual |
|---|---|---|
| Actions | The recorded ones, or whole windows from other moments (`shuffled`) | Recorded |
| Encoder | `vjepa2`, `dinov2` | `vjepa2` |
| Past frames | 1 to 5 | 3 |
| Training updates | 100 to 4,000 | 2,000 |
| Training recordings | 4 to 34. Smaller sets are part of the larger ones. | 34 |

Exactly one setting differs between the two versions. The limits are in `datasets.py`, and the
controller enforces them. Network size, scoring, data splits and the position reader are fixed, and
no agent can change them. The main measure is the moving bowl's error after 10 steps for actions
and after 25 steps for every other comparison. One version counts as better only if it wins in all
three seeds and the 95% range of its average lead excludes zero.

Each step is one job that runs here through `run.sh` and `job.py`:

- The controller writes a job file first. It holds the settings and the hash of this code, the
  prepared data and every earlier output. A job refuses to run if any of them differ.
- A study runs its own copy of this folder, made when its plan was approved.
- Training saves its state eight times, so every 250 of 2,000 updates. If it is interrupted,
  KineMetis resumes it from the last checkpoint that it recorded. A resumed run ends
  with exactly the same weights as an unbroken one on the same computer.
- Results go to `~/kinemetis-wm/studies/TASK_ID`. Set `KINEMETIS_WM` to use another folder.

| Recordings | What they are | Needs |
|---|---|---|
| `table_center` | The prepared LIBERO demonstrations | GPU, prepared data, two to three hours |
| `practice` | Made up. The motion follows the actions, so real actions should win. | Processor only, about five minutes |
| `practice_random` | Made up. The actions are random, so there should be no clear winner. | Processor only, about five minutes |

Practice results only show that the machinery works. To set up that part alone, in Linux:

```bash
python3.12 -m venv ~/kinemetis-wm/venv
~/kinemetis-wm/venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
~/kinemetis-wm/venv/bin/python -m pip install -r worldmodel/requirements-practice.txt
```

`python scripts/world_study_check.py` then proves the whole path with a real controller. It kills
training and the controller halfway, changes a finished model, checks a case where nothing should
be found, compares a good encoder with a blurred one, and checks that settings chosen by an agent
are the ones that run. Two more cases run whole campaigns, one with a useless idea and one with an
idea that helps.

## Run a campaign

Twenty tries at a useless idea often turn up one that looks better. In the measurement below, that
happened in 39 to 61% of the campaigns. A campaign keeps KineMetis from reporting it as a discovery,
and confirmed it in 0.1 to 0.25%. It starts from one request on the **World Models** page, the
[command line or MCP](../docs/MCP_CLI.md#run-a-campaign), and the controller applies the rules in
`backend/rules.py`. They were [fixed in the plan](../docs/WORLD_MODELS_PLAN.md#step-3-protection-against-lucky-results)
before any campaign ran.

1. **Search.** A fixed number of full studies, each with its own three seeds. All of them count.
2. **Repeat.** The best try runs once more, with new seeds, on a second set of recordings.
3. **Test.** If it still looks better, the controller opens the test recordings of the second set,
   once, and scores the same models on them.

The second sets are `practice_kept` and `practice_random_kept`. No request can name them. A study
that uses one needs a line in the controller's permanent record, and so does opening its test
recordings. The database allows each once per campaign. The page shows no pictures, paths or features
of a second set, so nobody can tune to it by eye. The LIBERO recordings have no second set yet, and
opening LIBERO test recordings is not written.

These rules are measured with small models that really train on a useless idea. That takes about 45
minutes on 12 processor threads and needs no GPU:

```bash
sh worldmodel/run.sh scripts.false_wins
```

## Prepare an encoder

An encoder needs its features of every recording and of the extra pictures. Until both exist, a
study that uses it pauses before training and says so. Rendering the pictures takes about five
minutes and encoding everything on the processor about an hour. No GPU is needed.

```bash
sh worldmodel/run.sh worldmodel.extra DEMOS.hdf5 DATA --bddl TASK.bddl --part 0 --parts 2
sh worldmodel/run.sh worldmodel.extra DEMOS.hdf5 DATA --bddl TASK.bddl --part 1 --parts 2
sh worldmodel/run.sh worldmodel.prepare encode DEMOS.hdf5 DATA --encoder dinov2 --models MODELS --device cpu
sh worldmodel/run.sh worldmodel.prepare check DEMOS.hdf5 DATA --encoder dinov2 --models MODELS --device cpu
```

`MODELS` is the folder that holds `vjepa2-vitl-fpc64-256` and `dinov2-large`. `encode` refuses weights
whose hash differs from the table above. Each encoder has its own folder and record, so adding one
changes no other file.

## Commands

Run these from the project folder in Linux. `DATA` is the prepared folder.

```bash
sh worldmodel/run.sh worldmodel.measure MODEL_FOLDER VIDEO
sh worldmodel/run.sh worldmodel.contract check DEMOS.hdf5 TASK.bddl DATA
sh worldmodel/run.sh worldmodel.contract judge DATA/contract.json
sh worldmodel/run.sh worldmodel.replay DEMOS.hdf5 TASK.bddl --part 0 --parts 4
sh worldmodel/run.sh worldmodel.prepare render DEMOS.hdf5 DATA --bddl TASK.bddl --part 0 --parts 2
sh worldmodel/run.sh worldmodel.prepare encode DEMOS.hdf5 DATA --encoder vjepa2 --models MODELS
sh worldmodel/run.sh worldmodel.prepare check DEMOS.hdf5 DATA --encoder vjepa2 --models MODELS
sh worldmodel/run.sh worldmodel.export camera DEMOS.hdf5 DATA --bddl TASK.bddl
sh worldmodel/run.sh worldmodel.readout DATA
sh worldmodel/run.sh worldmodel.verify DATA
sh worldmodel/run.sh worldmodel.dynamics time DATA --updates 200
sh worldmodel/run.sh pytest -q --noconftest tests/test_worldmodel.py
```

A study on real recordings needs a robot data check that passed, so run `contract check` before it.
`readout` and `verify` belong to the earlier comparison of 8x8 and 16x16 patches. Studies score,
recheck and export by themselves.

The World Models page first shows the saved result in `.local/world-models/table_center`. Set
`WORLD_MODELS_DIR` to use another folder. **Show its forecasts** switches the page to a study.
**Start review** has the engineer and supervisor debate the saved result. Before they speak, the
controller recomputes the errors and the decision from the saved paths without using any scoring
code from this folder. Both agents are scripted for now.

Each rendering process needs about 2.5 GB of memory. Encoding and training pause when the GPU reaches
85 C. Rendering and encoding skip finished files. Each full-size model took 19 to 35 minutes on an
8 GB RTX 3070 Ti Laptop, mostly cooling time.
