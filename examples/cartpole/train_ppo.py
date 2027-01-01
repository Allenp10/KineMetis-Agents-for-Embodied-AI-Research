"""Optional SB3/PyTorch adapter. Writes one JSON metric per evaluation."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from statistics import mean, pstdev

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


def evaluate_resets(model, seeds):
    scores = []
    test = gym.make("CartPole-v1")
    try:
        for seed in seeds:
            obs, _ = test.reset(seed=seed)
            total = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = test.step(int(action.item()))
                total += int(reward)
                if terminated or truncated:
                    break
            scores.append(total)
    finally:
        test.close()
    return scores


def run(seed, rounds):
    torch.set_num_threads(1)
    env = Monitor(gym.make("CartPole-v1"))
    model = PPO(
        "MlpPolicy", env, n_steps=512, batch_size=64, seed=seed, device="cpu", verbose=0
    )
    path = Path(f"ppo-{seed}")
    path.mkdir(exist_ok=True)
    history = []
    best = None
    for i in range(rounds):
        model.learn(total_timesteps=2048, reset_num_timesteps=False)
        scores = []
        for trial in range(seed + 1000, seed + 1005):
            test = Monitor(gym.make("CartPole-v1"))
            test.reset(seed=trial)
            scores.append(
                float(
                    evaluate_policy(model, test, n_eval_episodes=5, deterministic=True)[
                        0
                    ]
                )
            )
            test.close()
        checkpoint = (path / f"policy-{model.num_timesteps}.zip").as_posix()
        model.save(checkpoint)
        metric = dict(
            step=model.num_timesteps,
            evaluation=mean(scores),
            reward=mean(scores),
            std=pstdev(scores),
            seed_means=scores,
            evaluation_seeds=list(range(seed + 1000, seed + 1005)),
            loss=model.logger.name_to_value.get("train/loss"),
            checkpoint=checkpoint,
            success=mean(scores) >= 475,
            regression=bool(history and history[-1]["evaluation"] - mean(scores) > 50),
        )
        history.append(metric)
        if best is None or metric["evaluation"] > best["evaluation"]:
            best = metric
            selected = deepcopy(model.policy.state_dict())
        if i == rounds - 1:
            # Reserve a common block above all permitted training and validation seeds.
            seeds = list(range(2**32 - 25, 2**32))
            final = evaluate_resets(model, seeds)
            model.policy.load_state_dict(selected)
            metric["holdout"] = dict(
                seeds=seeds,
                selected_step=best["step"],
                final=final,
                selected=evaluate_resets(model, seeds),
            )
        print(json.dumps(metric), flush=True)
        (path / "evaluation.json").write_text(json.dumps(history, indent=2))
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=10)
    args = p.parse_args()
    run(args.seed, args.rounds)
