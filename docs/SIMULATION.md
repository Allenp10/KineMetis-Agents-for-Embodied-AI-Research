# Simulation Lab

Open **Simulation Lab** in the upgraded dashboard. The fixed runners use their own task folders and do not invoke the language models. A hosted API key is unnecessary. Neither runner connects to a robot. Each request is separate from existing operator tasks.

## Two-link reach

From the repository root on Windows with the base Python 3.12 environment installed, run `.\scripts\setup-sim.ps1`. This installs pinned CPU packages in `.venv-sim`. Select **Run reach benchmark**. The default uses seed 42, four matched targets, baseline damping 0.45 and candidate damping 2.50. Each arm starts at rest and has two seconds to reach each target. The experiment changes the damping gain only.

The controller checks the SHA-256 digest of the recorded trajectories, recreates the targets from the seed and recomputes the end effector location from the two joint angles. The primary metric averages the distance to the target over all 101 recorded frames per trial, sampled every 20 ms. A positive reduction favors the candidate. Settling requires remaining within 20 mm throughout the final 200 ms. Replay uses the checked samples. **Files** includes `runner.py`, `arm.xml` and `trajectories.json`.

## Adaptive reach study

Use the CPU environment from **Two-link reach**. Open **Simulation Lab**, review the protocol under **Adaptive reach study** and choose **Run adaptive study**. The default study seed is `20261230` with a maximum of 312 reaches. **Reproduce this study** runs a new task with the same parameters. **New study** changes the seed and repeats selection. Each run is separate from existing work.

The study asks whether damping tuning reduces tip error at both 0.7 and 1.4 kg distal mass. A fixed controller generates the design from the budget and seed. No language model is involved.

1. Screen five shared shoulder and elbow damping gains on six targets at 0.7 kg.
2. Challenge the same gains at 1.4 kg on the same targets. Rank them by their smaller mean reduction across the two masses, relative to 2.5 / 2.5.
3. Test up to five pairs on six new targets at both masses. Include half and three-quarter elbow damping at the best robust shoulder gain. Lock the strongest alternative, even if its estimated benefit is negative.
4. Confirm on fresh targets against the baseline and the shared setting at the selected shoulder gain. Identical controls run once.
5. Replicate on a disjoint set, keeping the gains fixed regardless of the confirmation result.

Each fresh set gets 8, 16 or 24 targets for the respective dashboard budgets of 216, 312 or 408. Unused reaches stay unused. The unit of analysis is one target, with the paired error reductions averaged across both masses. Each fresh set must independently show a mean reduction of at least 2 mm, a positive lower bound on a 95% percentile interval from 2,000 paired bootstrap resamples, lower mean error for each mass and no drop in settled counts at either mass. Otherwise the study recommends retaining 2.5 / 2.5. The outcome applies only to this deterministic, zero-gravity planar model.

A completed study can reject the proposed change. A stopped study needs inspection. The scheduler records the planned batches, allows 60 seconds per batch and 180 seconds for the study execution and verification loop, and never automatically replays an uncertain batch.

### Reproduce an exported study

Choose **Verify & export simulation**. The controller checks the recorded hashes, reconstructs the comparisons from the trajectories and includes the source, model XML in each batch, protocol, per-reach CSV, report, pinned dependencies and checksums. Extract the trusted ZIP to a writable directory. From the project root with the CPU environment installed, substitute the extracted directory below.

```powershell
.\.venv-sim\Scripts\python.exe -I .\extracted\replicate.py
```

Each invocation creates a separate `replication-*` folder and checks the decision and both mean reductions against the archive within 0.00001 mm. Raw hashes may vary with runtime. Append `--seed 81347` to run a new experiment with a different target sample. The archive README has setup instructions for another machine.

## SmolVLA and LIBERO Spatial

This optional path needs Ubuntu on WSL2 with the project and data directory on mounted Windows drives, or native Linux. It uses CUDA on GPU 0 and headless EGL. The default WSL distribution name for the runner is `Ubuntu`. Install dependencies only from trusted sources. Allow several GB for the public weights, scene assets, Python packages and caches. Setup downloads third-party code that runs with your local privileges. The virtual environment isolates dependencies and does not provide a security sandbox.

1. To opt into the downloads, run the following from PowerShell at the project root.

   ```powershell
   wsl.exe -d Ubuntu --exec /bin/bash scripts/setup-libero.sh --download
   ```

   The script uses Python 3.12 when available and bootstraps it through uv otherwise. It builds `.libero/venv`, records resolved versions in `.libero/requirements.lock`, and caches the [SmolVLA policy](https://huggingface.co/lerobot/smolvla_libero), its [vision model](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) and [simulation assets](https://huggingface.co/datasets/lerobot/libero-assets). The revision records are `assets.json`, `revision.txt` and `scenes.json` inside `.libero`. The checked-in files `configs/libero-linux-py312.txt` and `configs/libero-assets.json` constrain package versions and pin the public snapshots. Keep the resolved records with any results. Avoid changing the environment during a run.

2. Select **Check environment**. Inspect the individual checks. A completed probe means the diagnostic finished. Every prerequisite must pass for GPU evaluation. The probe checks versions, EGL, CUDA, the policy and config hashes, the local vision model reference and the scene directories. It does not perform policy inference. The local manifests protect against accidental changes and are unsigned.
3. After stopping any old controller on the same data directory, start the new controller with `.\scripts\start.ps1 -AllowLibero`. Equivalently set `KINEMETIS_ALLOW_LIBERO=1` for that process. Hosted APIs and general command execution can stay disabled. Only enable this for a trusted installation.
4. Select a task index from 0 to 9 and a seed. Choose **Review GPU launch** and confirm one simulation. The server waits for a current reading with at least 4,096 MiB free. This threshold is a scheduling check and cannot guarantee sufficient VRAM. Only one evaluation can run at a time. The fixed [LeRobot 0.7.1 evaluation](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/scripts/lerobot_eval.py) uses the two observation names from the policy training configuration, one [LIBERO Spatial](https://huggingface.co/docs/lerobot/en/libero) task, one episode, batch size one and local weights. Hugging Face runs in offline mode during evaluation.
5. Inspect the report, `readiness.json` and `evaluation/eval_info.json`. The controller checks the task, episode flag, count and percentage against both task and overall totals. A measured failure is a valid 0/1 result. A missing or inconsistent record fails the task. Recordings up to 32 MB appear in the result viewer when available. The server checks the MP4 against the original hash before playback. One episode cannot establish a success rate for the suite. The controller does not independently replay the vision policy.

The runner records milestones as it checks packages and weights, imports LeRobot, loads the policy and collects evidence. A cold import on a Windows-mounted directory can take several minutes. The dashboard warns after ten minutes in the LeRobot import phase. After a successful exit the controller checks the requested seed, task index and SHA-256 digest against the runner's completion record. **Verify & export simulation** checks the files again and creates a ZIP with the report, settings, runner, evidence files and checksums. The archive excludes environment caches and model weights.

For stopped GPU evaluations, choose **Inspect saved evidence** to check the runner copy and any recorded result. An absent result means the outcome is unknown. A matching completion record still leaves the task stopped because the controller did not verify process exit. Inspection never starts a process or accepts an uncertain result.

The Linux runner has a 30-minute timeout. A Windows cancellation may leave Linux children running until they finish or time out. The Linux process retains an exclusive lock while evaluating. Verify process state before starting another task after interruption. The Windows process memory monitor does not enforce a per-process memory limit inside the WSL VM. Approval expires on controller restart. An uncertain job is never retried automatically.

## API examples

Send one of these JSON bodies to authenticated `POST /api/benchmarks` with the normal request headers.

```json
{"mode":"reach","seed":42,"trials":4,"damping":2.5}
```

```json
{"mode":"probe"}
```

```json
{"mode":"libero","seed":42,"task_id":0,"confirm":true}
```

## Model Registry

**Model Registry** lists newly completed fixed GridWorld and CartPole checkpoint records. The index is append-only. It references files in task workspaces and does not duplicate weights. **Verify & download** checks size and SHA-256 before returning a file. The digest cannot certify that arbitrary model code is safe to load. Older runs are available under **Experiments**. The registry never imports external checkpoints or executes downloaded archives.
