"""Recompute reported errors from saved arrays. Shares no code with training.

True positions come from the rendered files, not from the predictions file. Also reports
how far the bowl really moves at each horizon, next to the reader's own error. A forecast
cannot be shown to beat "the bowl stays still" where the reader's error is the larger one.
Exits with an error if any recomputed number differs from the report.
"""

import argparse
import bisect
import hashlib
import json
import math
import random
import statistics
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


def windows(root, saved):
    """Every scored validation window as (recording, start, horizon, moving, true path)."""
    demos = json.loads((root / "manifest.json").read_text())["demos"]
    order = [
        n for s in ("train", "validation") for n in demos if demos[n]["split"] == s
    ]
    first = 0
    for name in order:
        with np.load(root / "frames" / f"{name}.npz") as frames:
            path = np.hstack([frames["arm"], frames["bowl"]])
        if demos[name]["split"] == "validation":
            for h in HORIZONS:
                moves = set(moving(path[:, 3:], h))
                # Two earlier frames are needed as history.
                for t in range(2, len(path) - h):
                    yield name, first + t, h, t in moves, path[t], path[t + h]
        first += len(path)


PARTS = {
    "bowl_moving": ("bowl_moving_mm", slice(3, 6)),
    "bowl_still": ("bowl_still_mm", slice(3, 6)),
    "arm": ("arm_mm", slice(0, 3)),
}
WAYS = ("real", "shuffled", "real_wrong_actions")
# Other errors that a three-seed result reports, and the forecast each belongs to.
SHOWN = {
    "wrong_actions_mm": "real_wrong_actions",
    "stays_still_mm": "stays_still_read",
    "reader_on_true_future_mm": "reader_on_true_future",
}
T_TWO_SIDED = 4.303  # 95% for three seeds


def tally_forecasts(root, folder, seed):
    """Squared error and count as {part: {horizon: {forecast: {recording: [sum, count]}}}}."""
    with np.load(folder / f"forecasts-{seed}.npz") as file:
        saved = {k: file[k] for k in file.files}
    where = {int(row): i for i, row in enumerate(saved["rows"])}
    tally = {part: {h: {} for h in HORIZONS} for part in PARTS}
    for name, row, h, moves, now, later in windows(root, saved):
        guesses = {w: saved[f"{w}_{h}"][where[row]] for w in WAYS}
        guesses["stays_still_true"] = now
        guesses["stays_still_read"] = saved["reader"][row]
        guesses["reader_on_true_future"] = saved["reader"][row + h]
        for part in ("arm", "bowl_moving" if moves else "bowl_still"):
            columns = PARTS[part][1]
            for way, guess in guesses.items():
                cell = tally[part][h].setdefault(way, {}).setdefault(name, [0.0, 0])
                cell[0] += sum(
                    (float(a) - float(b)) ** 2
                    for a, b in zip(guess[columns], later[columns], strict=True)
                )
                cell[1] += 3
    return tally


def check_forecasts(root, folder, seed):
    """Recompute every position error of one seed. Returns the numbers that differ."""
    report = json.loads((folder / f"forecasts-{seed}.json").read_text())
    wrong = []
    for part, table in tally_forecasts(root, folder, seed).items():
        for h, rows in table.items():
            block = report["horizons"][str(h)]
            claimed = block[PARTS[part][0]]
            counted = {
                "arm": block["windows"],
                "bowl_moving": block["moving_windows"],
                "bowl_still": block["windows"] - block["moving_windows"],
            }[part]
            count = sum(c for _, c in rows["real"].values()) // 3
            if count != counted:
                wrong.append([seed, part, h, "windows", counted, count])
            for way, cells in rows.items():
                total, size = (sum(c[i] for c in cells.values()) for i in (0, 1))
                found = 1000 * math.sqrt(total / size)
                if not abs(found - claimed[way]) <= 0.0051:
                    wrong.append([seed, part, h, way, claimed[way], round(found, 3)])
    return wrong


def plausible(drawn, end, share, room=0.015):
    """Whether a reported interval end fits our own resample, which is sorted.

    With few recordings a resample takes only a few distinct values, so two honest ones can
    end far apart. The share of draws beyond the end is stable, so that is what is compared.
    Room is five standard errors. The report is rounded to 0.01.
    """
    under = bisect.bisect_left(drawn, end - 0.006) / len(drawn)
    upto = bisect.bisect_right(drawn, end + 0.006) / len(drawn)
    return under <= share + room and upto >= share - room


def check_seeds(root, folder, draws=4000):
    """Recompute the three-seed errors, intervals and decision. Returns what differs."""
    report = json.loads((folder / "seeds.json").read_text())
    runs = [tally_forecasts(root, folder, seed) for seed in report["seeds"]]
    wrong = []
    for h, part in ((h, part) for h in HORIZONS for part in PARTS):
        block = report["horizons"][str(h)][part]
        pairs = [
            (
                list(run[part][h]["real"].values()),
                list(run[part][h]["shuffled"].values()),
            )
            for run in runs
        ]
        others = {
            name: [
                1000
                * math.sqrt(math.fsum(c[0] for c in cells) / sum(c[1] for c in cells))
                for cells in (run[part][h][way].values() for run in runs)
            ]
            for name, way in SHOWN.items()
        }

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

        count = sum(c[1] for c in runs[0][part][h]["real"].values()) // 3
        if count != block["windows"]:
            wrong.append([h, part, "windows", block["windows"], count])
        everyone = range(len(pairs[0][0]))
        errors, differences = gap(everyone)
        for label, claimed, values in (
            ("real_mm", block["real_mm"], [e[0] for e in errors]),
            ("shuffled_mm", block["shuffled_mm"], [e[1] for e in errors]),
            ("difference_mm", block["difference_mm"], differences),
            *((name, block[name], values) for name, values in others.items()),
        ):
            for seed, a, b in zip(report["seeds"], claimed, values, strict=True):
                if not abs(a - b) <= 0.0051:
                    wrong.append([h, part, label, seed, a, round(b, 3)])
        middle, spread = statistics.fmean(differences), statistics.stdev(differences)
        reach = T_TWO_SIDED * spread / math.sqrt(len(differences))
        for label, claimed, value in (
            ("mean_difference_mm", block["mean_difference_mm"], middle),
            ("sd_between_seeds", block["sd_between_seeds"], spread),
            ("low over seeds", block["interval_over_seeds"][0], middle - reach),
            ("high over seeds", block["interval_over_seeds"][1], middle + reach),
        ):
            if not abs(claimed - value) <= 0.0051:
                wrong.append([h, part, label, claimed, round(value, 3)])
        rng = random.Random(7)
        means = sorted(
            math.fsum(gap(rng.choices(everyone, k=len(everyone)))[1]) / len(runs)
            for _ in range(draws)
        )
        ends = block["interval_over_demonstrations"]
        if not all(
            plausible(means, end, q)
            for end, q in zip(ends, (0.025, 0.975), strict=True)
        ):
            wrong.append([h, part, "interval", ends, means[0], means[-1]])
        if h == 10 and part == "bowl_moving":
            # The ends were checked just above, so the rule can be applied to them.
            decision = all(d < 0 for d in differences) and ends[1] < 0
    if decision != report["uses_actions_across_seeds"]:
        wrong.append(["decision", report["uses_actions_across_seeds"], decision])
    return wrong


def next_frame(w, frames, actions, heads):
    """The network written out again from its weights, without the training code."""
    from torch.nn import functional as F

    def line(name, x):
        return F.linear(x, w[name + ".weight"], w[name + ".bias"])

    def norm(name, x):
        return F.layer_norm(x, x.shape[-1:], w[name + ".weight"], w[name + ".bias"])

    n, times, cells, _ = frames.shape
    told = line("act.2", F.gelu(line("act.0", actions)))
    x = line("inputs", frames) + w["place"] + w["when"] + told[:, :, None]
    x = x.reshape(n, times * cells, -1)
    layer = 0
    while f"blocks.{layer}.linear1.weight" in w:
        at = f"blocks.{layer}."
        parts = F.linear(
            norm(at + "norm1", x),
            w[at + "self_attn.in_proj_weight"],
            w[at + "self_attn.in_proj_bias"],
        ).chunk(3, -1)
        ask, key, value = (
            p.reshape(n, times * cells, heads, -1).transpose(1, 2) for p in parts
        )
        share = (ask @ key.transpose(-1, -2) / ask.shape[-1] ** 0.5).softmax(-1)
        joined = (share @ value).transpose(1, 2).reshape(n, times * cells, -1)
        x = x + line(at + "self_attn.out_proj", joined)
        x = x + line(
            at + "linear2", F.gelu(line(at + "linear1", norm(at + "norm2", x)))
        )
        layer += 1
    return frames[:, -1] + line("outputs", norm("norm", x[:, -cells:]))


def prepared(root):
    """Scaled 8x8 features of validation recordings, and every scaled action.

    Scaling uses training recordings only. Worked out here again, in one pass over the files.
    """
    demos = json.loads((root / "manifest.json").read_text())["demos"]
    total = squares = count = 0
    actions, known, held, first = [], 0, {}, 0
    for split in ("train", "validation"):
        for name, record in demos.items():
            if record["split"] != split:
                continue
            raw = np.load(root / "features" / f"{name}.npy").astype(np.float32)
            n, _, width = raw.shape
            cells = raw.reshape(n, 8, 2, 8, 2, width).mean((2, 4)).reshape(n, 64, width)
            with np.load(root / "frames" / f"{name}.npz") as frames:
                actions.append(frames["actions"])
            if split == "train":
                flat = cells.reshape(-1, width).astype(np.float64)
                total, squares = total + flat.sum(0), squares + (flat**2).sum(0)
                count, known = count + len(flat), known + n
            else:
                held[first] = cells
            first += n
    mean = total / count
    spread = np.sqrt((squares - count * mean**2) / (count - 1))
    moves = np.concatenate(actions).astype(np.float64)
    wide = np.maximum(moves[:known].std(0, ddof=1), 1e-6)
    moves = (moves - moves[:known].mean(0)) / wide
    scaled = {k: ((v - mean) / spread).astype(np.float32) for k, v in held.items()}
    return scaled, moves.astype(np.float32)


def check_features(root, folder, seeds, heads, sample=24, room=0.03):
    """Rebuild a sample of forecasts from the saved weights. Returns what differs.

    This also shows that the forecasts came from these weights. Training used half precision
    on a GPU and this does not, so a small relative gap is expected.
    """
    import torch

    held, moves = prepared(root)
    wrong, largest = [], 0.0
    for seed in seeds:
        with np.load(folder / f"forecasts-{seed}.npz") as file:
            saved = {k: file[k] for k in file.files}
        report = json.loads((folder / f"forecasts-{seed}.json").read_text())
        rows = saved["rows"]
        half = len(rows) // 2 + 1
        pick = np.unique(np.linspace(0, len(rows) - 1, sample).astype(int))
        bases = np.array([max(b for b in held if b <= row) for row in rows[pick]])
        seen = np.stack(
            [held[b][r - b - 2 : r - b + 1] for b, r in zip(bases, rows[pick])]
        )
        for way in WAYS:
            # Wrong actions come from the window half the list away.
            origin = (
                np.roll(rows, half)[pick] if way == "real_wrong_actions" else rows[pick]
            )
            state = torch.load(
                folder / f"{'shuffled' if way == 'shuffled' else 'real'}-{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )["model"]
            recent = torch.from_numpy(seen)
            for step in range(1, max(HORIZONS) + 1):
                line = np.minimum(
                    origin[:, None] + np.arange(step - 3, step), len(moves) - 1
                )
                with torch.inference_mode():
                    made = next_frame(
                        state, recent, torch.from_numpy(moves[line]), heads
                    )
                recent = torch.cat([recent[:, 1:], made[:, None]], dim=1)
                if step not in HORIZONS:
                    continue
                stored = saved[f"features_{way}_{step}"][pick]
                for i, (b, r) in enumerate(zip(bases, rows[pick])):
                    if r - b + step >= len(held[b]):
                        if not np.isnan(stored[i]):
                            wrong.append([seed, way, step, int(r), "past the end"])
                        continue
                    found = float(
                        ((made[i].numpy() - held[b][r - b + step]) ** 2).mean()
                    )
                    largest = max(largest, abs(found - stored[i]) / found)
                    if not abs(found - stored[i]) <= room * found:
                        wrong.append([seed, way, step, int(r), float(stored[i]), found])
        for h in HORIZONS:
            for way in (*WAYS, "stays_still"):
                values = saved[f"features_{way}_{h}"]
                inside = ~np.isnan(saved[f"real_{h}"][:, 0])
                found = math.fsum(float(v) for v in values[inside]) / inside.sum()
                claimed = report["horizons"][str(h)]["feature_error"][way]
                if not abs(found - claimed) <= 0.0001:
                    wrong.append([seed, way, h, "mean", claimed, round(found, 5)])
    return wrong, largest


def check_result(root, folder, seeds, heads):
    """Every check on a finished result. Writes the receipt the export step needs."""
    checked = folder / "seeds-checked.json"
    checked.unlink(missing_ok=True)
    wrong = [w for seed in seeds for w in check_forecasts(root, folder, seed)]
    wrong += check_seeds(root, folder)
    features, largest = check_features(root, folder, seeds, heads)
    wrong += features
    if not wrong:
        digest = hashlib.sha256((folder / "seeds.json").read_bytes()).hexdigest()
        receipt = {"seeds_sha256": digest, "largest_feature_gap": round(largest, 5)}
        checked.write_text(json.dumps(receipt))
    return wrong


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--results", metavar="FOLDER", help="Check a three-seed result")
    args = parser.parse_args()
    root = Path(args.folder)
    if args.results:
        folder = Path(args.results)
        seeds = json.loads((folder / "seeds.json").read_text())["seeds"]
        wrong = [w for seed in seeds for w in check_forecasts(root, folder, seed)]
        wrong += check_seeds(root, folder)
        print(json.dumps({"mismatches": wrong}, indent=1))
        raise SystemExit(bool(wrong))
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
