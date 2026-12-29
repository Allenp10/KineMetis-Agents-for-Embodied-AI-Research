"""Tabular Q learning on a 6x6 grid with a wall, start (0,0), goal (5,5)."""

import json
import random
import sys
import time
from pathlib import Path


def train(seed, episodes, alpha, delay, folder):
    rng = random.Random(seed)
    q = [[0.0] * 4 for _ in range(36)]

    def play(epsilon, learn):
        state = 0
        total = 0
        loss = 0
        for step in range(60):
            row = q[state]
            action = (
                rng.randrange(4)
                if rng.random() < epsilon
                else max(range(4), key=row.__getitem__)
            )
            x, y = state % 6, state // 6
            dx, dy = [(0, -1), (1, 0), (0, 1), (-1, 0)][action]
            x, y = x + dx, y + dy
            nxt = (
                6 * y + x
                if 0 <= x < 6
                and 0 <= y < 6
                and (x, y) not in [(2, 0), (2, 1), (2, 2), (2, 3)]
                else state
            )
            reward = 20 if nxt == 35 else -1
            total += reward
            td = reward + 0.95 * max(q[nxt]) - row[action]
            if learn:
                row[action] += alpha * td
            loss += td**2
            state = nxt
            if state == 35:
                break
        return total, loss / (step + 1), state == 35

    folder.mkdir(parents=True, exist_ok=True)
    scores = []
    for i in range(1, episodes + 1):
        score, loss, _ = play(max(0.04, 0.9 * (1 - i / episodes)), True)
        scores.append(score)
        if i % max(1, episodes // 80) == 0 or i in (episodes // 2, episodes):
            evaluation, _, success = play(0, False)
            metric = dict(
                step=i,
                reward=round(sum(scores[-10:]) / len(scores[-10:]), 2),
                loss=round(loss, 4),
                evaluation=evaluation,
                success=success,
            )
            if i in (episodes // 2, episodes):
                metric["checkpoint"] = (folder / f"q-{i}.json").as_posix()
                Path(metric["checkpoint"]).write_text(json.dumps(q))
            print(json.dumps(metric), flush=True)
            time.sleep(delay)
    (folder / "evaluation.json").write_text(json.dumps(metric))


if __name__ == "__main__":
    train(
        int(sys.argv[1]),
        int(sys.argv[2]),
        float(sys.argv[3]),
        float(sys.argv[4]),
        Path(sys.argv[5]),
    )
