# World model research code

Runs in a Linux GPU environment and never imports `backend`. The plan is in
[WORLD_MODELS_PLAN.md](../docs/WORLD_MODELS_PLAN.md) and measured results are in
[PROGRESS.md](../PROGRESS.md). One world model and its shuffled-action control have been
trained with three seeds each. KineMetis can now run that study by itself. There is no planner yet.

## Pinned inputs

| Input | Source and revision | SHA-256 |
|---|---|---|
| LIBERO demonstrations, one task (Apache 2.0) | `yifengzhu-hf/LIBERO-datasets` at `f13aa24a3da8c43c7225569f28c562979fa0e35a` | `75ede0cf5fbfc925093671b55032ad80f1b1f1cf35442ec6c663460d37d3e0b3` |
| V-JEPA 2 ViT-L weights (MIT) | `facebook/vjepa2-vitl-fpc64-256` at `b3c1679b7c34d3255ef3547f27c7b226aefab26f` | `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b` |

The task is `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate`.
Packages are those of the LIBERO runner, plus `h5py` 3.16.0.

## Rules learned from the data

- **Time.** LIBERO saves each state before its action, but each image and arm reading after
  it. Render images from saved states. Do not pair a stored image with the same row's action.
- **Images.** Stored images and fresh simulator renders are both upside down. Flip them
  vertically only. Rotating by 180 degrees also mirrors the scene.
- **Precision.** Run the encoder in `float32`. Half precision changed patch features, and
  `bfloat16` changed them badly.
- **Jumping to a state.** Setting a simulator state does not reset the arm controller. Reload
  the scene first, or the next step can be wrong by about a centimetre.
- **Grid.** Use 8x8 patches. 16x16 did not locate the bowl meaningfully better.
- **One-step bowl error.** Do not use it to judge a model. The position reader is less accurate
  than the movement it would measure.
- **Test data.** `Demos` refuses to open the test split.

## Run a study

KineMetis runs the whole three-seed study from one request on the **World Models** page, the
[command line or MCP](../docs/MCP_CLI.md#run-a-world-model-study). It checks the recordings, trains
both models for each seed, scores them, rechecks every error with separate code and writes the
forecasts. Then the engineer and supervisor review the result.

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
training and the controller halfway, changes a finished model, and checks a case where nothing
should be found.

## Commands

Run these from the project folder in Linux. `DATA` is the prepared folder.

```bash
sh worldmodel/run.sh worldmodel.measure MODEL_FOLDER VIDEO
sh worldmodel/run.sh worldmodel.contract check DEMOS.hdf5 TASK.bddl DATA
sh worldmodel/run.sh worldmodel.contract judge DATA/contract.json
sh worldmodel/run.sh worldmodel.replay DEMOS.hdf5 TASK.bddl --part 0 --parts 4
sh worldmodel/run.sh worldmodel.prepare render DEMOS.hdf5 DATA --bddl TASK.bddl --part 0 --parts 2
sh worldmodel/run.sh worldmodel.prepare encode DEMOS.hdf5 DATA --model MODEL_FOLDER
sh worldmodel/run.sh worldmodel.prepare check DEMOS.hdf5 DATA --model MODEL_FOLDER
sh worldmodel/run.sh worldmodel.export camera DEMOS.hdf5 DATA --bddl TASK.bddl
sh worldmodel/run.sh worldmodel.readout DATA
sh worldmodel/run.sh worldmodel.verify DATA
sh worldmodel/run.sh worldmodel.dynamics time DATA --updates 200
sh worldmodel/run.sh worldmodel.verify DATA --results RESULTS
sh worldmodel/run.sh worldmodel.export build table_center DATA RESULTS OUTPUT
sh worldmodel/run.sh pytest -q --noconftest tests/test_worldmodel.py
```

A study on real recordings needs a robot data check that passed, so run `contract check` before it.
The `verify --results` and `export build` commands work on any finished three-seed result. Studies
run them by themselves.

The World Models page first shows the saved result in `.local/world-models/table_center`. Set
`WORLD_MODELS_DIR` to use another folder. **Show its forecasts** switches the page to a study.
**Start review** has the engineer and supervisor debate the saved result. Before they speak, the
controller recomputes the errors and the decision from the saved paths without using any scoring
code from this folder. Both agents are scripted for now.

Each rendering process needs about 2.5 GB of memory. Encoding and training pause when the GPU reaches
85 C. Rendering and encoding skip finished files. Each full-size model took 19 to 35 minutes on an
8 GB RTX 3070 Ti Laptop, mostly cooling time.
