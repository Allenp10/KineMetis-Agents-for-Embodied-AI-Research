"""Evaluate trusted, locally generated PPO files on new, paired resets."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import gymnasium as gym
import torch
from stable_baselines3 import PPO


def compare(folder, seed, count):
    torch.set_num_threads(1)
    history = json.loads((folder / "evaluation.json").read_text())
    best = max(history, key=lambda m: m["evaluation"])
    latest = history[-1]
    seeds = list(range(seed, seed + count))
    if set(best.get("evaluation_seeds", [])).intersection(seeds):
        raise ValueError("Use held-out seeds")
    env = gym.make("CartPole-v1")
    out = {"seeds": seeds}
    for label, row in [("best_validation", best), ("last", latest)]:
        file = folder / Path(row["checkpoint"]).name
        model = PPO.load(file, device="cpu")
        returns = []
        for trial in seeds:
            obs, _ = env.reset(seed=trial)
            total = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            returns.append(total)
        out[label] = {
            "file": file.name,
            "validation": row["evaluation"],
            "mean": mean(returns),
            "stdev": pstdev(returns),
            "returns": returns,
        }
    env.close()
    (folder / "held-out.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--count", type=int, default=25)
    args = parser.parse_args()
    result = compare(args.folder, args.seed, args.count)
    print(json.dumps(result))
