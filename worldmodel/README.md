# World model research code

Runs in a Linux GPU environment and never imports `backend`. Practice studies also run on a CPU. The plan is in
[WORLD_MODELS_PLAN.md](../docs/WORLD_MODELS_PLAN.md) and measured results are in
[PROGRESS.md](../PROGRESS.md). One world model and its shuffled-action control have been
trained with three seeds each. There is no planner yet.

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

## Studies the app runs itself

Set the paths in [.env.example](../.env.example), restart KineMetis, and press **Run a practice
study** on the World Models page. From there the controller does everything:

1. The engineer proposes the study. The supervisor challenges it and may ask for one revision.
2. The controller fixes the plan, then runs `study.py` once per job: check the recordings, train
   three seeds of each model, forecast, apply the three-seed rule, and recompute every number.
3. The controller compares the recheck with the report and decides the outcome itself.
4. The agents interpret and debate the result. They may only cite checked numbers.
5. The finding is saved.

**Stopping and resuming.** Only training resumes, and only from a checkpoint whose hash, settings
and recordings match. Other jobs write one file each and start again. If the app closes, the job
saves and stops within about a minute. A changed file, a changed line of this code or a number the
recheck cannot reproduce stops the study.

**Practice or real.** A practice study trains tiny models on made-up data on the CPU in a few
minutes. Its result says nothing about robots and is not saved to memory. A real study uses
`KINEMETIS_WORLD_DATA`, which must be the output folder of `prepare` with the `contract.json` of
`contract` beside its `manifest.json`.

**Not covered.** Feature errors are not recomputed, so agents may not cite them. The export leaves
out model weights, so back up the study folder separately.

## Commands

```bash
python -m worldmodel.measure MODEL_FOLDER VIDEO
python -m worldmodel.contract DEMOS.hdf5 TASK.bddl OUTPUT_FOLDER
python -m worldmodel.replay DEMOS.hdf5 TASK.bddl --part 0 --parts 4
python -m worldmodel.prepare render DEMOS.hdf5 OUTPUT_FOLDER --bddl TASK.bddl --part 0 --parts 2
python -m worldmodel.prepare encode DEMOS.hdf5 OUTPUT_FOLDER --model MODEL_FOLDER
python -m worldmodel.prepare check DEMOS.hdf5 OUTPUT_FOLDER --model MODEL_FOLDER
python -m worldmodel.readout OUTPUT_FOLDER
python -m worldmodel.verify OUTPUT_FOLDER
python -m worldmodel.dynamics time OUTPUT_FOLDER --updates 200
python -m worldmodel.dynamics train OUTPUT_FOLDER --arm real --seed 0
python -m worldmodel.dynamics train OUTPUT_FOLDER --arm shuffled --seed 0
python -m worldmodel.dynamics forecast OUTPUT_FOLDER --seed 0
python -m worldmodel.verify OUTPUT_FOLDER --forecasts 0
python -m worldmodel.seeds OUTPUT_FOLDER
python -m worldmodel.verify OUTPUT_FOLDER --seeds
python -m worldmodel.export camera DEMOS.hdf5 OUTPUT_FOLDER --bddl TASK.bddl
python -m worldmodel.export build OUTPUT_FOLDER .local/world-models/table_center
python -m pytest --noconftest tests/test_worldmodel.py
```

The last two commands save what the World Models page shows, in about seven minutes. They refuse
to run unless the results passed the recheck, and unless the new forecasts match the scored ones.
The page reads `.local/world-models/table_center`. Set `WORLD_MODELS_DIR` to use another folder.

Each rendering process needs about 2.5 GB of memory. Encoding and training pause when the GPU reaches 85 C.
Rendering and encoding skip finished files. Training saves every 250 updates and resumes from there.
Each model took 20 to 35 minutes on an 8 GB RTX 3070 Ti Laptop, mostly cooling time.
