# CartPole baseline on Windows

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
