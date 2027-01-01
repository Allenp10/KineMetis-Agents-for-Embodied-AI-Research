"""Recompute reported errors from saved arrays. Shares no code with training.

True positions come from the rendered files, not from the predictions file. Also reports
how far the bowl really moves at each horizon, next to the reader's own error. A forecast
cannot be shown to beat "the bowl stays still" where the reader's error is the larger one.
Exits with an error if any recomputed number differs from the report.
"""

import argparse
import json
import math
import random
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


def resampled(first, second, draws=4000):
    """95% interval of the error difference. Each is a list of (squared sum, count) per demo."""
    rng, gaps = random.Random(7), []
    for _ in range(draws):
        pick = rng.choices(range(len(first)), k=len(first))
        count = sum(first[i][1] for i in pick)
        gaps.append(
            1000 * math.sqrt(sum(first[i][0] for i in pick) / count)
            - 1000 * math.sqrt(sum(second[i][0] for i in pick) / count)
        )
    gaps.sort()
    return [round(gaps[int(draws * q)], 2) for q in (0.025, 0.975)]


def check_forecasts(root, seed):
    """Recompute bowl errors over moving windows for every forecast and baseline."""
    demos = json.loads((root / "manifest.json").read_text())["demos"]
    report = json.loads((root / "dynamics" / f"forecasts-{seed}.json").read_text())
    saved = np.load(root / "dynamics" / f"forecasts-{seed}.npz")
    order = [
        n for s in ("train", "validation") for n in demos if demos[n]["split"] == s
    ]
    where = {int(row): i for i, row in enumerate(saved["rows"])}
    ways = ("real", "shuffled", "real_wrong_actions")
    wrong, intervals, start = [], {}, 0
    tally = {h: {} for h in HORIZONS}
    for name in order:
        with np.load(root / "frames" / f"{name}.npz") as frames:
            path = frames["bowl"]
        if demos[name]["split"] == "validation":
            for h in HORIZONS:
                # Two earlier frames are needed as history.
                for t in (t for t in moving(path, h) if t >= 2):
                    guesses = {w: saved[f"{w}_{h}"][where[start + t]][3:] for w in ways}
                    guesses["stays_still_true"] = path[t]
                    guesses["stays_still_read"] = saved["reader"][start + t][3:]
                    guesses["reader_on_true_future"] = saved["reader"][start + t + h][
                        3:
                    ]
                    for way, guess in guesses.items():
                        cell = tally[h].setdefault(way, {}).setdefault(name, [0.0, 0])
                        cell[0] += sum(
                            (float(a) - float(b)) ** 2
                            for a, b in zip(guess, path[t + h], strict=True)
                        )
                        cell[1] += 3
        start += len(path)
    for h, rows in tally.items():
        block = report["horizons"][str(h)]
        count = sum(c for _, c in rows["real"].values()) // 3
        if count != block["moving_windows"]:
            wrong.append([h, "windows", block["moving_windows"], count])
        for way, cells in rows.items():
            total, size = (sum(c[i] for c in cells.values()) for i in (0, 1))
            found = 1000 * math.sqrt(total / size)
            if not abs(found - block["bowl_moving_mm"][way]) <= 0.0051:
                wrong.append([h, way, block["bowl_moving_mm"][way], round(found, 3)])
        real, other = list(rows["real"].values()), list(rows["shuffled"].values())
        intervals[str(h)] = {
            "recomputed": resampled(real, other),
            "reported": block["bowl_moving_mm"]["real_minus_shuffled_interval"],
        }
    print(
        json.dumps({"mismatches": wrong, "real_minus_shuffled_mm": intervals}, indent=1)
    )
    raise SystemExit(bool(wrong))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--forecasts", type=int, metavar="SEED")
    args = parser.parse_args()
    root = Path(args.folder)
    if args.forecasts is not None:
        check_forecasts(root, args.forecasts)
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
