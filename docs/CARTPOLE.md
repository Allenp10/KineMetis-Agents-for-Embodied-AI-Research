# CartPole baseline on Windows

## Automatic checkpoint comparison

New fixed PPO runs retain a copy of the highest validation policy in memory, with ties going to the earlier checkpoint. After training, the trainer compares that policy with the final policy over the same 25 deterministic resets, seeds 4294967271 through 4294967295. These seeds are reserved above the permitted training and validation ranges. This path never reloads a model archive. The controller checks checkpoint hashes, selected step, validation means, seed sequence and return bounds, then recomputes the paired difference from episode returns. It relies on the trainer for episode data.

Open **Experiments** for the per-run result and the mean difference across completed training seeds. See the last entry of `ppo-SEED/evaluation.json` for individual returns. **Model Registry** includes held-out scores for selected and final checkpoints. Reusing the test scores for tuning would weaken their value as a final test.

## Earlier manual baseline

The Windows CPU run trained PPO for 12,288 environment steps with training seed 42, saving every 2,048 steps. Each validation point covers five groups of five deterministic evaluation episodes. Model inference was local to PyTorch. No language model was involved.

| Steps | Validation return | Held-out return |
| ---: | ---: | ---: |
| 2,048 | 101.4 | — |
| 4,096 | 496.00 | 494.52 |
| 6,144 | 335.16 | — |
| 8,192 | 406.52 | — |
| 10,240 | 227.96 | — |
| 12,288 | 231.64 | 234.48 |

The checkpoint selected by validation was evaluated against the final policy on 25 identical new resets, seeds 9000–9024. The selected policy cleared the 475 target. The last policy fell below it. These results cover one training seed. Additional independent training seeds would be needed to estimate training variability.

## Inspect and reproduce

- Open the run in **Code & artifacts** for the validation records in `ppo-42/evaluation.json`. Generated data stays in the local workspace.
- Open Experiments and select your CartPole PPO run for the reward curve, loss samples and all six downloads. The selected policy is policy-4096.zip.
- To repeat the training, choose Reproduce or start a CartPole-v1 PPO run with seed 42 and six rounds.
- To repeat the comparison, replace TASK_ID with the ID of your own training task and run the command below from the project root. Loading model archives can execute code. Use only checkpoints you trust.

```powershell
.venv-rl\Scripts\python -I examples/cartpole/compare_checkpoints.py .data/work/TASK_ID/ppo-42
```
