"""Recompute reported errors from saved arrays. Shares no code with training or scoring.

True positions come from the prepared recordings, not from the forecasts file. A sample of the
forecasts is also rebuilt from the saved weights, and read again with the saved position
readers, so the numbers are tied to the models and not only to each other.

    check_result   every check on a finished study. The recheck job calls it
    main           the earlier comparison of 8x8 and 16x16 patches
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

from worldmodel.datasets import ENCODERS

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


def recordings(root, known, split):
    """Names and true paths (arm, then bowl) of one split, in the recorded order."""
    for name, record in known["demos"].items():
        if record["split"] == split:
            with np.load(root / "frames" / f"{name}.npz") as frames:
                yield name, np.hstack([frames["arm"], frames["bowl"]])


def windows(root, known, first):
    """Every scored window as (recording, row, horizon, moving, true now, true later)."""
    base = 0
    for name, path in recordings(root, known, known["scored"]):
        for h in HORIZONS:
            moves = set(moving(path[:, 3:], h))
            for t in range(first, len(path) - h):
                yield name, base + t, h, t in moves, path[t], path[t + h]
        base += len(path)


PARTS = {"bowl_moving": slice(3, 6), "bowl_still": slice(3, 6), "arm": slice(0, 3)}
ARMS = ("candidate", "baseline")
WAYS = (*ARMS, "wrong_actions")
T_TWO_SIDED = 4.303  # 95% for three seeds


def tally_forecasts(root, known, folder, seed, first):
    """Squared error and count as {part: {horizon: {way: {recording: [sum, count]}}}}."""
    with np.load(folder / f"forecasts-{seed}.npz") as file:
        saved = {k: file[k] for k in file.files}
    where = {int(row): i for i, row in enumerate(saved["rows"])}
    tally = {part: {h: {} for h in HORIZONS} for part in PARTS}
    for name, row, h, moves, now, later in windows(root, known, first):
        guesses = {w: saved[f"{w}_{h}"][where[row]] for w in WAYS}
        guesses["stays_still"] = now
        guesses |= {f"reader_{a}": saved[f"reader_{a}"][row + h] for a in ARMS}
        for part in ("arm", "bowl_moving" if moves else "bowl_still"):
            for way, guess in guesses.items():
                cell = tally[part][h].setdefault(way, {}).setdefault(name, [0.0, 0])
                cell[0] += sum(
                    (float(a) - float(b)) ** 2
                    for a, b in zip(guess[PARTS[part]], later[PARTS[part]], strict=True)
                )
                cell[1] += 3
    return tally


def plausible(drawn, end, share, room=0.015):
    """Whether a reported interval end fits our own resample, which is sorted.

    With few recordings a resample takes only a few distinct values, so two honest ones can
    end far apart. The share of draws beyond the end is stable, so that is what is compared.
    Room is five standard errors. The report is rounded to 0.01.
    """
    under = bisect.bisect_left(drawn, end - 0.006) / len(drawn)
    upto = bisect.bisect_right(drawn, end + 0.006) / len(drawn)
    return under <= share + room and upto >= share - room


def check_seeds(root, known, folder, first, main, draws=4000):
    """Recompute the three-seed errors, intervals and decision. Returns what differs."""
    report = json.loads((folder / "seeds.json").read_text())
    runs = [
        tally_forecasts(root, known, folder, seed, first) for seed in report["seeds"]
    ]
    wrong = [] if report["main"] == main else [["main", report["main"], main]]
    for h, part in ((h, part) for h in HORIZONS for part in PARTS):
        block = report["horizons"][str(h)][part]
        cells = [run[part][h] for run in runs]
        everyone = list(cells[0]["candidate"])

        def error(run, way, pick=everyone, cells=cells):
            total, count = (sum(cells[run][way][n][i] for n in pick) for i in (0, 1))
            return 1000 * math.sqrt(total / count)

        def leads(pick=everyone, error=error):
            return [
                error(run, "baseline", pick) - error(run, "candidate", pick)
                for run in range(len(runs))
            ]

        count = sum(c for _, c in cells[0]["candidate"].values()) // 3
        if count != block["windows"]:
            wrong.append([h, part, "windows", block["windows"], count])
        mine = leads()
        found = {f"{w}_mm": [error(i, w) for i in range(len(runs))] for w in WAYS}
        found["lead_mm"] = mine
        middle, spread = statistics.fmean(mine), statistics.stdev(mine)
        reach = T_TWO_SIDED * spread / math.sqrt(len(mine))
        found["mean_lead_mm"], found["sd_between_seeds"] = [middle], [spread]
        found["interval_over_seeds"] = [middle - reach, middle + reach]
        found["stays_still_mm"] = [error(0, "stays_still")]
        found["reader_mm"] = [error(0, f"reader_{a}") for a in ARMS]
        for label, values in found.items():
            claimed = block[label]
            if isinstance(claimed, dict):
                claimed = [claimed[a] for a in ARMS]
            claimed = claimed if isinstance(claimed, list) else [claimed]
            for i, (a, b) in enumerate(zip(claimed, values, strict=True)):
                if not abs(a - b) <= 0.0051:
                    wrong.append([h, part, label, i, a, round(b, 3)])
        rng = random.Random(7)
        means = sorted(
            math.fsum(leads(rng.choices(everyone, k=len(everyone)))) / len(runs)
            for _ in range(draws)
        )
        ends = block["interval_over_recordings"]
        if not all(
            plausible(means, end, q)
            for end, q in zip(ends, (0.025, 0.975), strict=True)
        ):
            wrong.append([h, part, "interval", ends, means[0], means[-1]])
        if h == main and part == "bowl_moving":
            # The ends were checked just above, so the rule can be applied to them.
            decision = None
            if all(v > 0 for v in mine) and ends[0] > 0:
                decision = "candidate"
            elif all(v < 0 for v in mine) and ends[1] < 0:
                decision = "baseline"
    if decision != report["better"]:
        wrong.append(["decision", report["better"], decision])
    return wrong


def next_frame(w, frames, actions, heads):
    """The world model written out again from its weights, without the training code."""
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


def positions(state, raw):
    """The position readers written out again. raw is (n, 64, width), before any scaling."""
    import torch

    own = {k: v.double() for k, v in state["scaling"].items()}
    cells = (torch.from_numpy(raw).double() - own["mean"]) / own["scale"]
    line = (torch.arange(8).double() + 0.5) / 4 - 1
    spots = torch.cartesian_prod(line, line)
    total = 0
    for net in state["nets"]:
        net = {k: v.double() for k, v in net.items()}

        def linear(name, x, net=net):
            return x @ net[f"{name}.weight"].T + net[f"{name}.bias"]

        x = linear("inputs", cells) + linear("place", spots)
        gelu = torch.nn.functional.gelu
        share = linear("score.1", gelu(x)).exp()
        share = share / share.sum(1, keepdim=True)
        seen = torch.cat([x, spots.expand(len(x), 64, 2)], dim=-1)
        flat = (share.transpose(1, 2) @ seen).reshape(len(x), -1)
        total = total + linear("head.2", gelu(linear("head.0", flat)))
    guess = total / len(state["nets"]) * state["spread"] + state["centre"]
    return guess.numpy()


def pooled(path):
    raw = np.load(path).astype(np.float32)
    n, _, width = raw.shape
    return raw.reshape(n, 8, 2, 8, 2, width).mean((2, 4)).reshape(n, 64, width)


def spread_of(parts):
    """Mean and standard deviation of each column, in one pass over (rows, columns) arrays."""
    total = squares = count = 0
    for part in parts:
        flat = part.reshape(-1, part.shape[-1]).astype(np.float64)
        total, squares = total + flat.sum(0), squares + (flat**2).sum(0)
        count += len(flat)
    mean = total / count
    return mean, np.sqrt((squares - count * mean**2) / (count - 1))


class Prepared:
    """Raw features and actions, and how each model's training recordings were scaled."""

    def __init__(self, root, known):
        self.root, self.known = root, known
        self.training, self.scored = (
            [n for n, r in known["demos"].items() if r["split"] == s]
            for s in ("train", known["scored"])
        )
        self.kept = {}

    def features(self, encoder, name):
        return pooled(self.root / ENCODERS[encoder].folder / f"{name}.npy")

    def actions(self, name):
        with np.load(self.root / "frames" / f"{name}.npz") as frames:
            return frames["actions"].astype(np.float64)

    def learned(self, version, seed):
        """Training recordings of one model. Worked out here again."""
        names = sorted(self.training)
        random.Random(f"recordings {seed}").shuffle(names)
        return tuple(sorted(names[: version["recordings"]]))

    def scaled(self, version, seed):
        """Scored features by first row, every action of those recordings, and the scaling."""
        names, encoder = self.learned(version, seed), version["encoder"]
        if (encoder, names) not in self.kept:
            mean, wide = spread_of(self.features(encoder, n) for n in names)
            level, reach = spread_of(self.actions(n) for n in names)
            reach, base, held, moves = np.maximum(reach, 1e-6), 0, {}, []
            for name in self.scored:
                cells = self.features(encoder, name)
                held[base] = ((cells - mean) / wide).astype(np.float32)
                moves.append((self.actions(name) - level) / reach)
                base += len(cells)
            moves = np.concatenate(moves).astype(np.float32)
            # Only the newest is kept, because real features are large.
            self.kept = {(encoder, names): (held, moves, mean, wide)}
        return self.kept[encoder, names]


def check_models(root, known, folder, seeds, versions, first, heads, sample=24):
    """Rebuild a sample of forecasts from the saved weights. Returns what differs.

    This shows that the forecasts came from these weights and that the positions were read by the
    saved readers. Training used half precision on a GPU and this does not, so a small gap is
    expected. Also returns the largest relative gap in features and the largest in millimetres.
    """
    import torch

    data = Prepared(root, known)
    wrong, largest, furthest = [], 0.0, 0.0
    readers = {}
    for encoder in sorted({v["encoder"] for v in versions.values()}):
        file = folder / f"reader-{encoder}.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
        found = np.concatenate(
            [positions(state, data.features(encoder, n)) for n in data.scored]
        )
        gap = 1000 * float(np.abs(found - state["seen"].numpy()).max())
        furthest = max(furthest, gap)
        if gap > 1.5:
            wrong.append(["reader", encoder, "seen", round(gap, 2)])
        readers[encoder] = state
    for arm, seed in ((a, s) for a in ARMS for s in seeds):
        version = versions[arm]
        past = version["history"]
        held, moves, mean, wide = data.scaled(version, seed)
        with np.load(folder / f"forecasts-{seed}.npz") as file:
            saved = {k: file[k] for k in file.files}
        reader = readers[version["encoder"]]
        if not np.array_equal(saved[f"reader_{arm}"], reader["seen"].numpy()):
            wrong.append([seed, arm, "reader"])
        report = json.loads((folder / f"forecasts-{seed}.json").read_text())
        rows, ends = saved["rows"], {b: b + len(v) for b, v in held.items()}
        half = len(rows) // 2 + 1
        pick = np.unique(np.linspace(0, len(rows) - 1, sample).astype(int))
        bases = np.array([max(b for b in held if b <= row) for row in rows[pick]])
        if [min(r - b for r in rows if b <= r < ends[b]) for b in held] != [
            first
        ] * len(held):
            wrong.append([seed, arm, "first window"])
        seen = np.stack(
            [held[b][r - b - past + 1 : r - b + 1] for b, r in zip(bases, rows[pick])]
        )
        file = folder / f"{arm}-{seed}.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)["model"]
        for way in (arm,) if arm == "baseline" else (arm, "wrong_actions"):
            # Wrong actions come from the window half the list away.
            origin = (np.roll(rows, half) if way == "wrong_actions" else rows)[pick]
            recent = torch.from_numpy(seen)
            for step in range(1, max(HORIZONS) + 1):
                line = origin[:, None] + np.arange(step - past, step)
                told = torch.from_numpy(moves[np.minimum(line, len(moves) - 1)])
                with torch.inference_mode():
                    made = next_frame(state, recent, told, heads)
                recent = torch.cat([recent[:, 1:], made[:, None]], dim=1)
                if step not in HORIZONS:
                    continue
                guess = positions(reader, made.numpy() * wide + mean)
                for i, (b, r) in enumerate(zip(bases, rows[pick])):
                    stored = saved[f"features_{way}_{step}"][pick[i]]
                    place = saved[f"{way}_{step}"][pick[i]]
                    if r + step >= ends[b]:
                        if not (np.isnan(stored) and np.isnan(place).all()):
                            wrong.append([seed, way, step, int(r), "past the end"])
                        continue
                    found = float(
                        ((made[i].numpy() - held[b][r - b + step]) ** 2).mean()
                    )
                    gap = 1000 * float(np.abs(guess[i] - place).max())
                    largest = max(largest, abs(found - stored) / found)
                    furthest = max(furthest, gap)
                    if not (abs(found - stored) <= 0.03 * found and gap <= 1.5):
                        wrong.append([seed, way, step, int(r), float(stored), found])
        for h in HORIZONS:
            inside = ~np.isnan(saved[f"{arm}_{h}"][:, 0])
            extra = ["wrong_actions"] if arm == "candidate" else []
            for way in (arm, f"no_change_{arm}", *extra):
                values = saved[f"features_{way}_{h}"][inside]
                found = math.fsum(float(v) for v in values) / inside.sum()
                claimed = report["feature_error"][str(h)][way]
                if not abs(found - claimed) <= 0.0001:
                    wrong.append([seed, way, h, "mean", claimed, round(found, 5)])
    return wrong, largest, furthest


def check_same(known, folder, origin):
    """The opened test recordings must be judged by the models and readers of the study.

    Returns the files that differ. A reader's readings belong to the recordings, so they may.
    """
    import torch

    wrong = []
    for path in sorted(origin.glob("*-[0-9]*.pt")):
        if path.read_bytes() != (folder / path.name).read_bytes():
            wrong.append([path.name, "differs"])
    for encoder in known["encoders"]:
        name = f"reader-{encoder}.pt"
        first, second = (
            torch.load(f / name, map_location="cpu", weights_only=True)
            for f in (folder, origin)
        )

        def numbers(state):
            parts = {k: v for k, v in state.items() if torch.is_tensor(v)}
            parts |= {f"scaling {k}": v for k, v in state["scaling"].items()}
            for i, net in enumerate(state["nets"]):
                parts |= {f"{i} {k}": v for k, v in net.items()}
            return {k: v for k, v in parts.items() if k != "seen"}

        first, second = numbers(first), numbers(second)
        if first.keys() != second.keys() or not all(
            torch.equal(first[k], second[k]) for k in first
        ):
            wrong.append([name, "differs"])
    return wrong


def check_result(root, folder, seeds, versions, first, main, heads, origin=None):
    """Every check on a finished result. Writes the receipt the export step needs.

    origin is the folder of the study, if this is its part for the opened test recordings.
    """
    checked = folder / "seeds-checked.json"
    checked.unlink(missing_ok=True)
    known = json.loads((folder / "data.json").read_text())
    wrong = check_same(known, folder, origin) if origin else []
    wrong += check_seeds(root, known, folder, first, main)
    models, largest, furthest = check_models(
        root, known, folder, seeds, versions, first, heads
    )
    wrong += models
    if not wrong:
        digest = hashlib.sha256((folder / "seeds.json").read_bytes()).hexdigest()
        receipt = {
            "seeds_sha256": digest,
            "largest_feature_gap": round(largest, 5),
            "largest_position_gap_mm": round(furthest, 4),
        }
        checked.write_text(json.dumps(receipt))
    return wrong


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    args = parser.parse_args()
    root = Path(args.folder)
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
