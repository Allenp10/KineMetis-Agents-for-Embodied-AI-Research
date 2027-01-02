"""Combine three training seeds into one result and decide whether the candidate is better.

The rule is the same for every comparison and was fixed before any of them was scored:
- Main measure: bowl error over windows where the bowl moves. It is taken 10 steps ahead for
  real against shuffled actions, as in the first study, and 25 steps ahead for anything else.
  Two working models differ little, and the position reader hides less of it further ahead.
- One version "is better" if both of these hold. It has the lower error in every seed, and the
  95% interval of its average lead, resampling whole recordings, excludes zero. The rule is the
  same for the candidate and the baseline. If it holds for neither, there is no clear result.
- The spread between seeds is reported next to it, with a t interval over the seeds. Three
  seeds make that interval wide, so it does not decide the claim.
- Every planned seed is reported. None is dropped or replaced.
"""

import json

import numpy as np

from worldmodel.data import moving_windows
from worldmodel.prepare import finish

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


def combine(candidate, baseline, demos, draws=10000):
    """Both are (seeds, windows) squared errors summed over xyz, in metres.

    A lead is the baseline's error minus the candidate's, so above zero favors the candidate.
    """
    names = np.unique(demos)
    size = np.array([3 * (demos == n).sum() for n in names])
    sums = np.array(
        [[arm[:, demos == n].sum(1) for n in names] for arm in (candidate, baseline)]
    )
    each = 1000 * np.sqrt(sums.sum(1) / size.sum())
    pick = np.random.default_rng(0).integers(len(names), size=(draws, len(names)))
    drawn = 1000 * np.sqrt(
        sums[:, pick].sum(2) / size[pick].sum(1)[None, :, None]
    )  # (arm, draw, seed)
    leads = (drawn[1] - drawn[0]).mean(1)
    lead = each[1] - each[0]
    spread, middle = lead.std(ddof=1), lead.mean()
    reach = T_TWO_SIDED * spread / np.sqrt(len(lead))

    def two(values):
        return np.round(values, 2).tolist()

    return {
        "candidate_mm": two(each[0]),
        "baseline_mm": two(each[1]),
        "lead_mm": two(lead),
        "mean_lead_mm": round(float(middle), 2),
        "interval_over_recordings": two(np.percentile(leads, (2.5, 97.5))),
        "sd_between_seeds": round(float(spread), 2),
        "interval_over_seeds": two([middle - reach, middle + reach]),
    }


def better(block):
    """The version that wins by the rule, or None."""
    leads, (low, high) = block["lead_mm"], block["interval_over_recordings"]
    if min(leads) > 0 and low > 0:
        return "candidate"
    if max(leads) < 0 and high < 0:
        return "baseline"
    return None


def combine_runs(folder, seeds, main):
    """Score three training seeds together and return the file with the result."""
    if len(set(seeds)) != 3 or main not in HORIZONS:
        raise ValueError("The rule needs three seeds and a known horizon.")
    runs = [dict(np.load(folder / f"forecasts-{seed}.npz")) for seed in seeds]
    shared = ("owner", "positions", "rows", "reader_candidate", "reader_baseline")
    if any(not np.array_equal(r[k], runs[0][k]) for r in runs for k in shared):
        raise ValueError("The seeds were not scored on the same windows.")
    owner, positions, rows = (runs[0][k] for k in shared[:3])
    report = {"seeds": list(seeds), "main": main, "horizons": {}}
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
                return ((guess[:, columns] - truth) ** 2).sum(-1)

            def rms(squared):
                return round(float(1000 * np.sqrt(squared.mean() / 3)), 2)

            candidate, baseline, wrong = (
                np.stack([squares(r[f"{way}_{h}"][keep]) for r in runs])
                for way in ("candidate", "baseline", "wrong_actions")
            )
            block[part] = {"windows": int(keep.sum())}
            block[part] |= combine(candidate, baseline, owner[rows[keep]])
            block[part] |= {
                "wrong_actions_mm": [rms(w) for w in wrong],
                # Where the object already is. No model and no reader are involved.
                "stays_still_mm": rms(squares(positions[rows[keep]])),
                # The least error that a forecast read by this reader can show.
                "reader_mm": {
                    arm: rms(squares(runs[0][f"reader_{arm}"][target[keep]]))
                    for arm in ("candidate", "baseline")
                },
            }
        report["horizons"][str(h)] = block
    report["better"] = better(report["horizons"][str(main)]["bowl_moving"])
    path = folder / "seeds.json"
    finish(path, lambda target: target.write_text(json.dumps(report, indent=1)))
    return path
