"""Recompute the grid check from saved arrays. Shares no code with training.

True positions come from the rendered files, not from the predictions file. Also reports
how far the bowl really moves at each horizon, next to the reader's own error. A forecast
cannot be shown to beat "the bowl stays still" where the reader's error is the larger one.
Exits with an error if any recomputed number differs from grid.json.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

HORIZONS = (1, 5, 10, 25)
MOVED = 0.005


def error_mm(guess, truth):
    total = math.fsum(
        float(v) ** 2 for v in (np.asarray(guess) - np.asarray(truth)).ravel()
    )
    return 1000 * math.sqrt(total / np.size(truth))


def moving(path, horizon):
    """Start frames whose next `horizon` steps cover more than MOVED metres of travel."""
    steps = [math.dist(a, b) for a, b in zip(path[:-1], path[1:], strict=True)]
    last = len(path) - horizon
    return [t for t in range(last) if math.fsum(steps[t : t + horizon]) > MOVED]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    root = Path(parser.parse_args().folder)
    demos = json.loads((root / "manifest.json").read_text())["demos"]
    report = json.loads((root / "grid.json").read_text())
    saved = np.load(root / "grid_predictions.npz")
    paths = {}
    for name, record in demos.items():
        if record["split"] == "validation":
            with np.load(root / "frames" / f"{name}.npz") as frames:
                paths[name] = frames["bowl"]
    truth = np.concatenate(list(paths.values()))
    lifted = np.concatenate(
        [
            np.array([math.dist(p, path[0]) > MOVED for p in path])
            for path in paths.values()
        ]
    )
    rows = {"all": lifted | True, "before_pickup": ~lifted, "after_pickup": lifted}
    wrong = []
    for label, keep in rows.items():
        for kind in ("attention", "ridge"):
            for grid, claimed in report["bowl"][label][kind]["each_seed_mm"].items():
                names = [f"ridge_{grid}"]
                if kind == "attention":
                    names = [f"attention_{grid}_{seed}" for seed in range(len(claimed))]
                for name, value in zip(names, claimed, strict=True):
                    found = error_mm(saved[name][keep, 3:], truth[keep])
                    if abs(found - value) > 0.0051:
                        wrong.append([label, name, value, round(found, 3)])
    guess = np.mean([saved[f"attention_8_{seed}"][:, 3:] for seed in range(3)], axis=0)
    table, start = {h: [[], [], []] for h in HORIZONS}, 0
    for path in paths.values():
        mine = guess[start : start + len(path)]
        start += len(path)
        for horizon in HORIZONS:
            for t in moving(path, horizon):
                now, later, seen = table[horizon]
                now.append(path[t])
                later.append(path[t + horizon])
                seen.append(mine[t + horizon])
    scale = {
        str(h): {
            "moving_windows": len(now),
            "stays_still_mm": round(error_mm(now, later), 1),
            "reader_mm": round(error_mm(seen, later), 1),
        }
        for h, (now, later, seen) in table.items()
    }
    result = {"validation_demos": len(paths), "mismatches": wrong, "horizons": scale}
    print(json.dumps(result, indent=1))
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
