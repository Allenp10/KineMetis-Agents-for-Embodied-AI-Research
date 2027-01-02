"""Measure how often a campaign confirms a useless idea, with small models that are really trained.

    sh worldmodel/run.sh scripts.false_wins          about 45 minutes on 12 processor threads
    sh worldmodel/run.sh scripts.false_wins --help   smaller or larger runs

The idea is to give a model the recorded actions instead of shuffled ones, where the recorded ones
are random numbers too. They say nothing about the motion, so a confirmed campaign is a false win.
Each version takes its turn as the new one, in case one of them is slightly better after all. Then
some wins of that version are real, and the share of false wins is smaller than the one found.

1. Make several sets of recordings from new random numbers, each with its own position reader.
   These are not the sets that studies use, so nothing sealed is opened.
2. For every set and seed, train both versions with the code of a study. Score them on the
   validation and the test recordings. One past frame and 100 updates are allowed in a study too,
   and they are quick.
3. Put campaigns together. A few sets are only searched, and many others are only used for the
   repeat. Every set has seeds of its own, because luck can be in the recordings and in the
   training. No two studies of a campaign share a model. `backend/rules.py` makes every decision.

Finished seeds stay in the folder, so a stopped run can continue. No GPU is used.
"""

import argparse
import json
import math
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from backend import rules
from worldmodel import seeds as scoring
from worldmodel.datasets import DATASETS
from worldmodel.prepare import finish

KIND = "practice_random"
ABOUT = DATASETS[KIND]
PARTS = ("validation", "test")
AHEAD, FIRST = (
    10,
    2,
)  # steps ahead and first frame, as in every study of this comparison
VERSIONS = {
    arm: {
        "actions": actions,
        "encoder": "sharp",
        "history": 1,
        "updates": 100,
        "recordings": ABOUT.training,
    }
    for arm, actions in (("candidate", "real"), ("baseline", "shuffled"))
}
ALLOWED = 0.025  # the share of confirmed campaigns that the plan accepts


def alone():
    """Keep each worker to one thread, or they mostly wait for one another, and off the GPU."""
    # PyTorch opens a GPU in every training step, even for a model on the processor.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)


def prepare(root, number):
    """Make one set of recordings, its test recordings and its position reader."""
    import torch

    from worldmodel import data, dynamics, reader, synthetic

    place = root / f"set-{number}"
    place.mkdir(exist_ok=True)
    if (place / "ready.pt").exists():
        return
    streams = (10_000 + 2 * number, 10_001 + 2 * number)
    with tempfile.TemporaryDirectory() as folder:
        made = Path(folder)
        synthetic.write(made, KIND, streams)
        known = data.listing(made, ["sharp"])
        training = {n: r for n, r in known["demos"].items() if r["split"] == "train"}
        opened = synthetic.unseal(made, KIND, streams)
        tested = known | {"scored": "test", "demos": training | opened}
        views = [
            dynamics.Lessons(made, listing, VERSIONS["candidate"], 0, "cpu")
            for listing in (known, tested)
        ]
        file, scale = made / "reader.pt", ABOUT.scale
        size, updates = scale.reader, scale.reader_updates
        reader.make(views[0], made, known, "sharp", file, size, updates)
        # Only what training needs. The recordings themselves are large.
        kept = views, reader.load(file)
        finish(place / "ready.pt", lambda part: torch.save(kept, part))


@lru_cache(maxsize=2)
def loaded(place):
    """The training recordings with the validation ones, and with the test ones; the reader."""
    import torch

    return torch.load(place / "ready.pt", weights_only=False)


def measure(root, number, seed):
    """Train both versions with one seed and keep their squared errors where the bowl moves."""
    import torch

    from worldmodel import dynamics, reader

    file = root / f"set-{number}" / f"seed-{seed}.npz"
    if file.exists():
        return
    dynamics.HORIZONS = (AHEAD,)  # The others play no part in the rules.
    views, instrument = loaded(file.parent)
    made = {}
    with tempfile.TemporaryDirectory() as folder:
        for arm, version in VERSIONS.items():
            path = dynamics.train(
                views[0],
                Path(folder),
                arm,
                seed,
                version,
                FIRST,
                ABOUT.scale,
                "",
                None,
                lambda *_, **__: None,
            )
            width = views[0].tokens.shape[-1]
            model = dynamics.network(
                width, version["history"], ABOUT.scale, views[0].device
            )
            model.load_state_dict(torch.load(path, weights_only=True)["model"])
            model.eval()
            for part, view in zip(PARTS, views, strict=True):
                read = reader.Positions(instrument, view.scaling, view.device)
                owner = np.repeat(np.arange(len(view.names)), view.lengths)
                rows = dynamics.starts(view.lengths[view.known :], 1, FIRST)
                rows += sum(view.lengths[: view.known])
                guess, _ = dynamics.predict(
                    model, read, view, rows, rows, version["history"]
                )
                _, moves, target = scoring.chosen_windows(
                    owner, view.positions, rows.numpy(), AHEAD
                )
                gap = guess[AHEAD][moves] - view.positions[target[moves]]
                made[f"{part}_{arm}"] = (gap[:, 3:] ** 2).sum(-1)
                made[f"{part}_recordings"] = owner[rows.numpy()[moves]]
    finish(file, lambda part: np.savez(part.open("wb"), **made))


@lru_cache(maxsize=None)
def errors(place):
    """For each part: errors as (version, seed, window), and the recording of each window."""
    files = sorted(place.glob("seed-*.npz"), key=lambda p: int(p.stem[5:]))
    files = [dict(np.load(file)) for file in files]
    return {
        part: (
            np.stack([[f[f"{part}_{arm}"] for f in files] for arm in VERSIONS]),
            files[0][f"{part}_recordings"],
        )
        for part in PARTS
    }


def study(measured, runs, new):
    """What a study with these three training runs would have measured."""
    squares = measured[0][:, runs]
    first, second = squares if new == "recorded" else squares[::-1]
    block = scoring.combine(first, second, measured[1])
    won = {"candidate": "Improved", "baseline": "Declined", None: "Tied"}
    return {
        "outcome": won[scoring.better(block)],
        "differences": block["lead_mm"],
        "interval": block["interval_over_recordings"],
    }


def campaign(root, searched, kept, new, number):
    """Put one campaign together. Returns its conclusion and how many tries looked better."""
    draw = np.random.default_rng([2031, number])
    mine = errors(root / f"set-{draw.integers(searched)}")["validation"]
    runs = draw.permutation(mine[0].shape[1]).reshape(-1, 3)
    results = {n: study(mine, three, new) for n, three in enumerate(runs, 1)}
    other = errors(root / f"set-{searched + draw.integers(kept)}")
    three = draw.choice(other["test"][0].shape[1], 3, replace=False)
    repeat, test = (study(other[part], three, new) for part in PARTS)
    lucky = sum(rules.looks_better(v) for v in results.values())
    return rules.conclude(results, repeat, test), lucky


def repeat(root, new, number, first):
    """Whether this study looks better, and its conclusion if a search had picked the idea."""
    three = np.arange(first, first + 3)
    result, test = (
        study(errors(root / f"set-{number}")[part], three, new) for part in PARTS
    )
    lucky = {1: {"outcome": "Improved", "interval": [1, 2]}}
    return rules.looks_better(result), rules.conclude(lucky, result, test)


def leads(root, number):
    """The lead of every training run of a set, on both parts together."""
    parts = errors(root / f"set-{number}")
    squares = np.concatenate([parts[part][0] for part in PARTS], axis=-1)
    each = 1000 * np.sqrt(squares.mean(-1) / 3)
    return each[1] - each[0]


def highest(count, total, chance=0.05):
    """The largest true share that would still give this few with at least this chance."""
    low, high = count / total, 1.0
    for _ in range(50):
        p = (low + high) / 2
        few = sum(
            math.comb(total, k) * p**k * (1 - p) ** (total - k)
            for k in range(count + 1)
        )
        low, high = (p, high) if few > chance else (low, p)
    return high


def summed(campaigns, repeats, tries):
    """The results for one version as the new one."""
    ended, lucky = zip(*campaigns, strict=True)
    better, alone = zip(*repeats, strict=True)
    passed = alone.count("confirmed")
    return {
        "campaigns": len(ended),
        "tries_each": tries,
        "a_try_looks_better": round(sum(lucky) / len(lucky) / tries, 4),
        "campaigns_with_a_lucky_try": round(sum(map(bool, lucky)) / len(lucky), 4),
        "ended": {c: ended.count(c) for c in sorted(set(ended))},
        "confirmed_share": round(ended.count("confirmed") / len(ended), 4),
        # No model is used twice here, so this shows how precise the answer is.
        "repeats_without_a_search": {
            "count": len(alone),
            "look_better": sum(better),
            "confirmed": passed,
            "confirmed_share_at_most_95": round(highest(passed, len(alone)), 4),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--searched", type=int, default=6, help="sets to search")
    parser.add_argument("--tries", type=int, default=20, help="tries of a campaign")
    parser.add_argument("--kept", type=int, default=90, help="sets for the repeat")
    parser.add_argument("--repeats", type=int, default=2, help="for each kept set")
    parser.add_argument("--campaigns", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--folder", type=Path, help="keeps finished seeds")
    args = parser.parse_args()
    counts = [3 * args.tries] * args.searched + [3 * args.repeats] * args.kept
    sets, jobs = range(len(counts)), []
    for n, count in enumerate(counts):
        jobs += [(n, len(jobs) + k) for k in range(count)]
    thirds = [(n, 3 * k) for n in sets[args.searched :] for k in range(args.repeats)]
    found = {}
    with tempfile.TemporaryDirectory() as spare:
        root = args.folder or Path(spare)
        root.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(
            args.workers, get_context("spawn"), initializer=alone
        ) as pool:
            list(pool.map(partial(prepare, root), sets))
            done = pool.map(partial(measure, root), *zip(*jobs, strict=True))
            for count, _ in enumerate(done, 1):
                if count % 50 == 0 or count == len(jobs):
                    print(f"{2 * count} of {2 * len(jobs)} models", flush=True)
            for new in ("recorded", "shuffled"):
                ask = partial(campaign, root, args.searched, args.kept, new)
                ended = list(pool.map(ask, range(args.campaigns), chunksize=20))
                check = partial(repeat, root, new)
                held = list(pool.map(check, *zip(*thirds, strict=True)))
                found[new] = summed(ended, held, args.tries)
            lead = list(pool.map(partial(leads, root), sets))
    middles = np.array([run.mean() for run in lead])
    within = np.sqrt(np.mean([run.var(ddof=1) for run in lead]))
    error = middles.std(ddof=1) / math.sqrt(len(middles))
    passed = all(f["confirmed_share"] <= ALLOWED for f in found.values())
    summary = {
        "models": 2 * len(jobs),
        "sets": {"searched": args.searched, "kept": args.kept},
        # Close to zero if the idea is really useless.
        "average_lead_of_recorded_mm": round(float(middles.mean()), 3),
        "its_standard_error": round(float(error), 3),
        "sd_between_sets_mm": round(float(middles.std(ddof=1)), 3),
        "sd_between_training_runs_mm": round(float(within), 3),
        "new_version": found,
        "allowed_share": ALLOWED,
        "passed": passed,
    }
    print(json.dumps(summary, indent=1))
    raise SystemExit(not passed)


if __name__ == "__main__":
    main()
