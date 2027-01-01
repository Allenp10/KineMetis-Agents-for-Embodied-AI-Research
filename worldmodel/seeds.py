"""Combine the forecasts of three training seeds into one result.

Rule fixed on 1 January 2027, after seed 0 was scored and before seeds 1 and 2 were:
- Main measure: bowl error at 10 steps over windows where the bowl moves.
- "Uses the actions across seeds" needs both of these. The real-action model is better in
  every seed, and the 95% interval of the seed-averaged difference, resampling whole
  demonstrations, excludes zero.
- The spread between seeds is reported next to it, with a t interval over the seeds. Three
  seeds make that interval wide, so it does not decide the claim.
- Every planned seed is reported. None is dropped or replaced.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from worldmodel.data import moving_windows

SEEDS = (0, 1, 2)
HORIZONS = (1, 5, 10, 25)
T_TWO_SIDED = 4.303  # 95%, two degrees of freedom


def chosen_windows(owner, positions, rows, horizon):
    """Masks over rows: target inside the recording, and bowl moving on the way there."""
    target = np.minimum(rows + horizon, len(owner) - 1)
    inside = (rows + horizon < len(owner)) & (owner[target] == owner[rows])
    moves = np.zeros(len(rows), dtype=bool)
    for demo in np.unique(owner[rows]):
        own = np.flatnonzero(owner == demo)
        mine = inside & (owner[rows] == demo)
        moves[mine] = moving_windows(positions[own, 3:], horizon)[rows[mine] - own[0]]
    return inside, moves, target


def combine(real, shuffled, demos, draws=10000):
    """real and shuffled are (seeds, windows) squared errors summed over xyz, in metres."""
    names = np.unique(demos)
    size = np.array([3 * (demos == n).sum() for n in names])
    sums = np.array(
        [[arm[:, demos == n].sum(1) for n in names] for arm in (real, shuffled)]
    )
    each = 1000 * np.sqrt(sums.sum(1) / size.sum())
    pick = np.random.default_rng(0).integers(len(names), size=(draws, len(names)))
    drawn = 1000 * np.sqrt(
        sums[:, pick].sum(2) / size[pick].sum(1)[None, :, None]
    )  # (arm, draw, seed)
    gaps = (drawn[0] - drawn[1]).mean(1)
    difference = each[0] - each[1]
    spread = difference.std(ddof=1)
    reach = T_TWO_SIDED * spread / np.sqrt(len(difference))
    middle = difference.mean()
    return {
        "real_mm": np.round(each[0], 2).tolist(),
        "shuffled_mm": np.round(each[1], 2).tolist(),
        "difference_mm": np.round(difference, 2).tolist(),
        "mean_difference_mm": round(float(middle), 2),
        "interval_over_demonstrations": np.round(
            np.percentile(gaps, (2.5, 97.5)), 2
        ).tolist(),
        "sd_between_seeds": round(float(spread), 2),
        "interval_over_seeds": [
            round(float(middle - reach), 2),
            round(float(middle + reach), 2),
        ],
    }


def holds(block):
    return (
        all(d < 0 for d in block["difference_mm"])
        and block["interval_over_demonstrations"][1] < 0
    )


def report_on(folder, seeds=SEEDS):
    """Write seeds.json from one forecasts file per seed."""
    if len(set(seeds)) != 3:
        raise SystemExit("The rule is defined for three different seeds.")
    runs = [dict(np.load(folder / f"forecasts-{seed}.npz")) for seed in seeds]
    owner, positions, rows = (runs[0][k] for k in ("owner", "positions", "rows"))
    if any(
        not np.array_equal(r[k], runs[0][k])
        for r in runs
        for k in ("owner", "positions", "rows")
    ):
        raise SystemExit("The seeds were not scored on the same windows.")
    report = {"seeds": list(seeds), "horizons": {}}
    for h in HORIZONS:
        inside, moves, target = chosen_windows(owner, positions, rows, h)
        block = {}
        for part, columns, keep in (
            ("bowl_moving", slice(3, 6), moves),
            ("bowl_still", slice(3, 6), inside & ~moves),
            ("arm", slice(0, 3), inside),
        ):
            truth = positions[target[keep]][:, columns]

            def squares(guess, truth=truth, columns=columns):
                return ((guess[:, columns] - truth) ** 2).sum(1)

            real, shuffled, wrong = (
                np.stack([squares(r[f"{way}_{h}"][keep]) for r in runs])
                for way in ("real", "shuffled", "real_wrong_actions")
            )
            block[part] = {"windows": int(keep.sum())}
            block[part] |= combine(real, shuffled, owner[rows[keep]])
            for label, value in (
                ("wrong_actions_mm", wrong),
                (
                    "stays_still_mm",
                    np.stack([squares(r["reader"][rows[keep]]) for r in runs]),
                ),
                (
                    "reader_on_true_future_mm",
                    np.stack([squares(r["reader"][target[keep]]) for r in runs]),
                ),
            ):
                block[part][label] = np.round(
                    1000 * np.sqrt(value.mean(1) / 3), 2
                ).tolist()
        report["horizons"][str(h)] = block
    report["uses_actions_across_seeds"] = holds(report["horizons"]["10"]["bowl_moving"])
    (folder / "seeds.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    folder = Path(parser.parse_args().folder) / "dynamics"
    print(json.dumps(report_on(folder), indent=1))


if __name__ == "__main__":
    main()
