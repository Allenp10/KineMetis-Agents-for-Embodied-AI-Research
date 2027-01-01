"""Recompute reported errors from saved arrays. Shares no code with training.

True positions come from the rendered files, not from the predictions file. Also reports
how far the bowl really moves at each horizon, next to the reader's own error. A forecast
cannot be shown to beat "the bowl stays still" where the reader's error is the larger one.
Exits with an error if any recomputed number differs from the report.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

HORIZONS = (1, 5, 10, 25)
MOVED = 0.005
PARTS = ("bowl_moving", "bowl_still", "arm")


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


def tally_parts(data, folder, seed):
    """Squared error and count, by part, horizon, forecast and demo.

    Parts are the bowl while it moves, the bowl while it does not, and the arm.
    """
    demos = json.loads((data / "manifest.json").read_text())["demos"]
    saved = np.load(folder / f"forecasts-{seed}.npz")
    order = [
        n for s in ("train", "validation") for n in demos if demos[n]["split"] == s
    ]
    where = {int(row): i for i, row in enumerate(saved["rows"])}
    ways = ("real", "shuffled", "real_wrong_actions")
    guesses = {w: {h: saved[f"{w}_{h}"] for h in HORIZONS} for w in ways}
    reader = saved["reader"]
    start, tally = 0, {p: {h: {} for h in HORIZONS} for p in PARTS}
    for name in order:
        with np.load(data / "frames" / f"{name}.npz") as frames:
            arm, bowl = frames["arm"], frames["bowl"]
        if demos[name]["split"] == "validation":
            for h in HORIZONS:
                moves = set(moving(bowl, h))
                # Two earlier frames are needed as history.
                for t in range(2, len(bowl) - h):
                    row = where[start + t]
                    found = {w: guesses[w][h][row] for w in ways}
                    found["stays_still_true"] = [*arm[t], *bowl[t]]
                    found["stays_still_read"] = reader[start + t]
                    found["reader_on_true_future"] = reader[start + t + h]
                    for part, cut, truth in (
                        ("bowl_moving" if t in moves else "bowl_still", 3, bowl),
                        ("arm", 0, arm),
                    ):
                        for way, guess in found.items():
                            cells = tally[part][h].setdefault(way, {})
                            cell = cells.setdefault(name, [0.0, 0])
                            cell[0] += sum(
                                (float(a) - float(b)) ** 2
                                for a, b in zip(
                                    guess[cut : cut + 3], truth[t + h], strict=True
                                )
                            )
                            cell[1] += 3
        start += len(bowl)
    return tally


def tally_forecasts(root, seed):
    """The moving-bowl part, by horizon, forecast and demo."""
    return tally_parts(root, root / "dynamics", seed)["bowl_moving"]


REPORTED = {
    "real_mm": "real",
    "shuffled_mm": "shuffled",
    "wrong_actions_mm": "real_wrong_actions",
    "stays_still_mm": "stays_still_read",
    "reader_on_true_future_mm": "reader_on_true_future",
}


def root_mm(cells, picked=None):
    """Error over whole demonstrations, each given as (squared sum, count)."""
    chosen = cells if picked is None else [cells[i] for i in picked]
    return 1000 * math.sqrt(math.fsum(c[0] for c in chosen) / sum(c[1] for c in chosen))


def recheck(data, folder, draws=4000):
    """Recompute every number in seeds.json and its decision from the saved arrays."""
    report = json.loads((folder / "seeds.json").read_text())
    runs = [tally_parts(data, folder, seed) for seed in report["seeds"]]
    wrong, table, decision = [], {}, None
    for h in HORIZONS:
        for part in PARTS:
            claimed = report["horizons"][str(h)][part]
            tallies = [run[part][h] for run in runs]
            windows = sum(c[1] for c in tallies[0]["real"].values()) // 3
            row = {"windows": windows}
            if windows != claimed["windows"]:
                wrong.append([h, part, "windows", claimed["windows"], windows])
            cells = {
                way: [list(t[way].values()) for t in tallies]
                for way in REPORTED.values()
            }
            for label, way in REPORTED.items():
                row[label] = [root_mm(c) for c in cells[way]]
                for a, b in zip(claimed[label], row[label], strict=True):
                    if not abs(a - b) <= 0.0051:
                        wrong.append([h, part, label, a, round(b, 3)])
            pairs = list(zip(cells["real"], cells["shuffled"], strict=True))
            gaps = [root_mm(a) - root_mm(b) for a, b in pairs]
            rng, count = random.Random(7), len(pairs[0][0])
            means = []
            for _ in range(draws):
                pick = rng.choices(range(count), k=count)
                means.append(
                    math.fsum(root_mm(a, pick) - root_mm(b, pick) for a, b in pairs)
                    / len(pairs)
                )
            means.sort()
            row["difference_mm"] = gaps
            row["mean_difference_mm"] = math.fsum(gaps) / len(gaps)
            ends = [means[int(draws * q)] for q in (0.025, 0.975)]
            row["interval_over_demonstrations"] = ends
            for a, b in zip(claimed["difference_mm"], gaps, strict=True):
                if not abs(a - b) <= 0.0051:
                    wrong.append([h, part, "difference_mm", a, round(b, 3)])
            if not abs(claimed["mean_difference_mm"] - row["mean_difference_mm"]) <= (
                0.0051
            ):
                wrong.append([h, part, "mean_difference_mm"])
            theirs = claimed["interval_over_demonstrations"]
            # Different random draws, so the ends agree only approximately.
            room = 0.1 * (theirs[1] - theirs[0]) + 0.02
            if any(abs(a - b) > room for a, b in zip(ends, theirs, strict=True)):
                wrong.append([h, part, "interval", theirs, ends])
            if h == 10 and part == "bowl_moving":
                decision = all(g < 0 for g in gaps) and ends[1] < 0
            table.setdefault(str(h), {})[part] = {
                k: [round(x, 3) for x in v]
                if isinstance(v, list)
                else round(v, 3)
                if isinstance(v, float)
                else v
                for k, v in row.items()
            }
    if decision != report["uses_actions_across_seeds"]:
        wrong.append(["decision", report["uses_actions_across_seeds"], decision])
    source = (folder / "seeds.json").read_bytes()
    return {
        "seeds": report["seeds"],
        "mismatches": wrong,
        "horizons": table,
        "uses_actions_across_seeds": decision,
        "seeds_sha256": hashlib.sha256(source).hexdigest(),
    }


def check_forecasts(root, seed):
    """Recompute bowl errors over moving windows for every forecast and baseline."""
    report = json.loads((root / "dynamics" / f"forecasts-{seed}.json").read_text())
    wrong, intervals = [], {}
    for h, rows in tally_forecasts(root, seed).items():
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


def check_seeds(root, draws=4000):
    """Recompute the three-seed moving-bowl differences, interval and decision."""
    report = json.loads((root / "dynamics" / "seeds.json").read_text())
    runs = [tally_forecasts(root, seed) for seed in report["seeds"]]
    wrong, found = [], {}
    for h in HORIZONS:
        block = report["horizons"][str(h)]["bowl_moving"]
        pairs = [
            (list(run[h]["real"].values()), list(run[h]["shuffled"].values()))
            for run in runs
        ]

        def gap(pick, pairs=pairs):
            errors = [
                [
                    1000
                    * math.sqrt(
                        sum(arm[i][0] for i in pick) / sum(arm[i][1] for i in pick)
                    )
                    for arm in pair
                ]
                for pair in pairs
            ]
            return errors, [real - other for real, other in errors]

        everyone = range(len(pairs[0][0]))
        errors, differences = gap(everyone)
        for label, claimed, values in (
            ("real_mm", block["real_mm"], [e[0] for e in errors]),
            ("shuffled_mm", block["shuffled_mm"], [e[1] for e in errors]),
            ("difference_mm", block["difference_mm"], differences),
        ):
            for seed, a, b in zip(report["seeds"], claimed, values, strict=True):
                if not abs(a - b) <= 0.0051:
                    wrong.append([h, label, seed, a, round(b, 3)])
        rng = random.Random(7)
        means = sorted(
            math.fsum(gap(rng.choices(everyone, k=len(everyone)))[1]) / len(runs)
            for _ in range(draws)
        )
        ours = [round(means[int(draws * q)], 2) for q in (0.025, 0.975)]
        theirs = block["interval_over_demonstrations"]
        # Different random draws, so the ends agree only approximately.
        room = 0.1 * (theirs[1] - theirs[0])
        if any(abs(a - b) > room for a, b in zip(ours, theirs, strict=True)):
            wrong.append([h, "interval", theirs, ours])
        found[str(h)] = {"recomputed": ours, "reported": theirs}
        if h == 10:
            decision = all(d < 0 for d in differences) and ours[1] < 0
    if decision != report["uses_actions_across_seeds"]:
        wrong.append(["decision", report["uses_actions_across_seeds"], decision])
    print(json.dumps({"mismatches": wrong, "mean_difference_mm": found}, indent=1))
    # The result page calls a number checked only while this hash still matches.
    checked = root / "dynamics" / "seeds-checked.json"
    checked.unlink(missing_ok=True)
    if not wrong:
        source = (root / "dynamics" / "seeds.json").read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        checked.write_text(json.dumps({"seeds_sha256": digest}))
    raise SystemExit(bool(wrong))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--forecasts", type=int, metavar="SEED")
    parser.add_argument("--seeds", action="store_true")
    args = parser.parse_args()
    root = Path(args.folder)
    if args.forecasts is not None:
        check_forecasts(root, args.forecasts)
    if args.seeds:
        check_seeds(root)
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
