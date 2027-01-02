"""Engineer and supervisor review of a world model result.

Runs no training and no GPU job. The controller recomputes the result from the saved paths
before either agent sees it, and again before anything is published. Both agents are scripted
for now: they follow the fixed rules below and make no judgement of their own.

`create` reviews the forecasts on the World Models page. `world_study` uses the same checks,
statements and report for a study that it ran from the start.
"""

import array
import json
import math
import random
import statistics
import sys
from pathlib import Path

from . import negotiation, research, study, verification, world
from .lifecycle import DONE
from .messages import Objective, Strict
from .store import clean
from .study import Verdict

STUDY = "world_model"
MAIN = 10  # steps ahead
MOVED = 50  # tenths of a millimetre
TOLERANCE = 0.05  # millimetres, because saved paths are rounded to 0.1
DRAWS = 4000
METHOD = (
    "World models predict V-JEPA 2 features from three past frames and the robot's actions. "
    "The candidate trained on real actions and the baseline on shuffled actions, with the same "
    "starting weights, batches and updates. Primary score is bowl position error per axis, 10 "
    "steps ahead, over windows where the bowl moves. Each difference is shuffled error minus "
    "real error in millimetres, so a positive value favors real actions. The result counts as "
    "improved only if every training seed is positive and the 95% interval over recordings "
    "excludes zero."
)


# What else a result may report at each horizon, and the columns it is measured on.
OTHERS = {"bowl_still": slice(3, 6), "arm": slice(0, 3)}


def squares(export, horizons, folder):
    """Squared error in mm^2 as {horizon: {part: {way: [per recording: [per seed sum]]}}}.

    The main part is the bowl while it moves. The others are included if they were reported.
    """
    models = [o.id for o in export.models]
    actions = [o.id for o in export.actions]
    shape = len(models) * len(export.seeds) * len(actions)
    ways = {
        "real": ("real", "recorded"),
        "shuffled": ("shuffled", "recorded"),
        "other": ("real", "other"),
    }
    parts = {
        h: {"bowl_moving": slice(3, 6)}
        | {k: v for k, v in OTHERS.items() if getattr(export.results[str(h)], k)}
        for h in horizons
    }
    found = {
        h: {part: {way: [] for way in ("count", "still", *ways)} for part in parts[h]}
        for h in horizons
    }
    for r in export.recordings:
        raw, _ = world.file(r.paths.name, folder)
        if len(raw) != shape * r.starts * export.horizon * 12 or any(
            len(row) != 6 for row in r.positions + r.reader
        ):
            raise ValueError("Saved paths have an unexpected size.")
        paths = array.array("h", raw)
        if sys.byteorder == "big":
            paths.byteswap()
        bowl = [row[3:] for row in r.positions]
        steps = [math.dist(a, b) for a, b in zip(bowl[:-1], bowl[1:], strict=True)]
        for h in horizons:
            inside = [i for i in range(r.starts) if r.first_start + i + h < r.steps]
            moving = [
                i
                for i in inside
                if math.fsum(steps[r.first_start + i : r.first_start + i + h]) > MOVED
            ]
            windows = {
                "bowl_moving": moving,
                "bowl_still": sorted(set(inside) - set(moving)),
                "arm": inside,
            }
            for part, columns in parts[h].items():
                rows, block = windows[part], found[h][part]

                def gap(guess, i, r=r, h=h, columns=columns):
                    true = r.positions[r.first_start + i + h][columns]
                    pairs = zip(guess[columns], true, strict=True)
                    return sum((a - b) ** 2 for a, b in pairs) / 100

                block["count"].append(len(rows))
                block["still"].append(
                    [sum(gap(r.reader[r.first_start + i], i) for i in rows)]
                )
                for way, (model, action) in ways.items():
                    sums = []
                    for s in range(len(export.seeds)):
                        base = (models.index(model) * len(export.seeds) + s) * len(
                            actions
                        ) + actions.index(action)
                        total = 0
                        for i in rows:
                            at = ((base * r.starts + i) * export.horizon + h - 1) * 6
                            total += gap(paths[at : at + 6], i)
                        sums.append(total)
                    block[way].append(sums)
    return found


def rms(sums, counts, pick, seed):
    return math.sqrt(
        sum(sums[i][seed] for i in pick) / (3 * sum(counts[i] for i in pick))
    )


def measure(folder=None):
    """Recompute the result from hash-checked files. Raises ValueError on any mismatch."""
    export, sha = world.read(folder)
    if not export:
        raise ValueError("No saved forecasts.")
    horizons = sorted(int(h) for h in export.results)
    if MAIN not in horizons:
        raise ValueError("The main measure is missing.")
    found = squares(export, horizons, folder)
    seeds, every = range(len(export.seeds)), range(len(export.recordings))
    leads = {}

    def compare(block, claimed):
        ours = {
            way: [rms(block[way], block["count"], every, s) for s in seeds]
            for way in ("real", "shuffled")
        }
        for way, reported in (
            ("real", claimed.real_mm),
            ("shuffled", claimed.shuffled_mm),
        ):
            if len(reported) != len(ours[way]) or any(
                abs(a - b) > TOLERANCE for a, b in zip(ours[way], reported, strict=True)
            ):
                raise ValueError("Recomputed errors differ from the reported ones.")
        if abs(sum(block["count"]) - claimed.windows) > 2:
            raise ValueError("The scored windows differ from the reported ones.")
        return ours

    others = {}
    for h in horizons:
        ours = compare(found[h]["bowl_moving"], export.results[str(h)])
        for part in OTHERS:
            if part in found[h]:
                checked = compare(found[h][part], getattr(export.results[str(h)], part))
                others.setdefault(part, {})[str(h)] = {
                    k: round(statistics.fmean(v), 3) for k, v in checked.items()
                }
        leads[str(h)] = round(
            statistics.fmean(ours["shuffled"]) - statistics.fmean(ours["real"]), 3
        )
        if h == MAIN:
            main = ours
    block = found[MAIN]["bowl_moving"]

    def lead(pick):
        return statistics.fmean(
            rms(block["shuffled"], block["count"], pick, s)
            - rms(block["real"], block["count"], pick, s)
            for s in seeds
        )

    rng = random.Random(7)
    usable = [i for i in every if block["count"][i]]
    drawn = sorted(lead(rng.choices(usable, k=len(usable))) for _ in range(DRAWS))
    interval = [round(drawn[int(DRAWS * q)], 3) for q in (0.025, 0.975)]
    differences = [
        round(b - a, 3) for a, b in zip(main["real"], main["shuffled"], strict=True)
    ]
    outcome = "Tied"
    if min(differences) > 0 and interval[0] > 0:
        outcome = "Improved"
    elif max(differences) < 0 and interval[1] < 0:
        outcome = "Declined"
    if (outcome == "Improved") != export.uses_actions:
        # With few recordings the range can end almost exactly at zero. Two honest resamples
        # may then disagree, and the careful answer is that the result is not clear.
        share = sum(v <= 0 for v in drawn) / DRAWS
        if min(differences) <= 0 or abs(share - 0.025) > 0.015:
            raise ValueError("The recomputed decision differs from the reported one.")
        outcome = "Tied"
    if world.read(folder)[1] != sha:
        raise ValueError("Saved forecasts changed during the check.")
    return {
        "manifest": sha,
        "synthetic": export.synthetic,
        "horizon": MAIN,
        "windows": sum(block["count"]),
        "recordings": len(every),
        "real_mm": [round(v, 3) for v in main["real"]],
        "shuffled_mm": [round(v, 3) for v in main["shuffled"]],
        "wrong_actions_mm": round(
            statistics.fmean(
                rms(block["other"], block["count"], every, s) for s in seeds
            ),
            3,
        ),
        "stays_still_mm": round(rms(block["still"], block["count"], every, 0), 3),
        "lead_by_horizon_mm": leads,
        "differences": differences,
        "delta": round(statistics.fmean(differences), 3),
        "deviation": round(statistics.pstdev(differences), 3),
        "interval": interval,
        "outcome": outcome,
    } | ({"others": others} if others else {})


def claim(v):
    size = f"{abs(v['delta']):.1f} mm"
    wins = sum(d > 0 for d in v["differences"])
    runs = len(v["differences"])
    span = f"{v['interval'][0]:.1f} to {v['interval'][1]:.1f} mm"
    lead = f"had the lower error in {wins} of {runs} training runs. The 95% range of its lead is {span}."
    if v["outcome"] == "Improved":
        return f"The model trained on real actions predicted the moving bowl {size} more accurately, {v['horizon']} steps ahead. It {lead}"
    if v["outcome"] == "Declined":
        return f"The model trained on real actions predicted the moving bowl {size} less accurately, {v['horizon']} steps ahead. It {lead}"
    return f"It is not clear whether training on real actions helped, {v['horizon']} steps ahead. That model {lead}"


def misled(v):
    """What wrong actions did to the model trained on real ones."""
    usual, wrong = (
        f"{statistics.fmean(v['real_mm']):.1f}",
        f"{v['wrong_actions_mm']:.1f}",
    )
    if usual == wrong:
        return f"Giving it actions from other moments left its error at {usual} mm."
    did = "raised" if float(wrong) > float(usual) else "lowered"
    return f"Giving it actions from other moments {did} its error from {usual} to {wrong} mm."


def scope(v):
    return f"one task, one camera and {v['recordings']} validation recordings"


def finding(v):
    return f"{claim(v)} Limited to {scope(v)}."


def scripted(t, kind, _):
    """Fixed rules applied to the measured values. No model is called."""
    r = t["research"]
    v = r["verified"]
    pairs = dict(zip(r["config"]["seeds"], v["differences"], strict=True))
    if kind is research.Analysis:
        return kind(
            summary=f"{claim(v)} {misled(v)}",
            limitation=f"The evidence covers {scope(v)}. Predictions for edited actions have not been checked in the simulator.",
        )
    if kind is negotiation.Challenge:
        # The least favorable seed is the hardest one for the claim to survive.
        seed = min(pairs, key=pairs.get)
        if pairs[seed] <= 0:
            return kind(
                seed=seed,
                concern="variation",
                summary=f"Seed {seed} favored the shuffled model by {-pairs[seed]:.1f} mm. Can the claim stand when a training run disagrees?",
            )
        return kind(
            seed=seed,
            concern="generalization",
            summary=f"Seed {seed} has the smallest lead, {pairs[seed]:.1f} mm. Every seed was scored on the same {v['recordings']} recordings of one task. What can be claimed beyond them?",
        )
    if kind is negotiation.Response:
        seed = r["negotiation"]["challenge"]["seed"]
        meaning = {
            "Improved": "This shows the model uses the robot's actions here. It does not show better planning, other tasks or other cameras.",
            "Declined": "This does not show that the model uses the robot's actions.",
            "Tied": "This does not show that the model uses the robot's actions.",
        }[v["outcome"]]
        return kind(
            seed=seed,
            position="amend",
            outcome=v["outcome"],
            summary=f"Nothing beyond {scope(v)}. I limit the claim to those. {meaning}",
        )
    if kind is negotiation.Resolution:
        return kind(
            seed=r["negotiation"]["challenge"]["seed"],
            decision="accept",
            summary="The limited claim matches the recomputed result. Other tasks, cameras and planning remain open.",
        )
    return Verdict(
        summary=f"Accepted for {scope(v)} only. The controller recomputed the errors and the decision from the saved paths, and both matched. The test recordings stay sealed, so this is a development result.",
        decision="accept",
        next_experiment="Run the same study on real robot recordings. Practice data only tests the machinery."
        if v["synthetic"]
        else "Carry out the edited actions in the simulator from the same starting moments and compare each outcome with the prediction. Do this before using the model for planning.",
    )


def source():
    """Hash of every file that checks a result."""
    names = (
        "study.py",
        "negotiation.py",
        "world.py",
        "world_review.py",
        "world_study.py",
    )
    here = Path(__file__).parent
    return verification.digest(b"\0".join((here / n).read_bytes() for n in names))


def create(e):
    """Queue one review of the forecasts that are saved now."""
    export, _ = world.read()
    if not export:
        raise ValueError("Save the forecasts first.")
    for t in e.s.tasks.values():
        if t.get("research", {}).get("study") == STUDY and t["state"] not in DONE | {
            "WAITING_FOR_HUMAN"
        }:
            raise ValueError("A review is already open. Finish or cancel it first.")
    return e.create(
        Objective(
            objective="Does the V-JEPA 2 world model use the robot's actions to predict the bowl?",
            demo="training",
            dollars=0,
        ),
        research=dict(
            study=STUDY,
            config={"seeds": export.seeds, "negotiate": True, "configured": False},
            runs=[],
            method=METHOD,
            team={},
            phase="Verify",
        ),
    )


def report(t, extra=()):
    r = t["research"]
    v = r["verified"]
    lines = [
        "# " + t["objective"],
        *(["Synthetic test data. Every number is made up."] if v["synthetic"] else []),
        "Scripted offline agents wrote the statements below from fixed rules. No AI model judged this result.",
        r["method"],
        *extra,
        "## Controller measurements",
        "\n".join(
            [
                "| Seed | Real actions | Shuffled actions | Lead |",
                "|---|---|---|---|",
                *(
                    f"| {seed} | {a:.2f} mm | {b:.2f} mm | {d:+.2f} mm |"
                    for seed, a, b, d in zip(
                        r["config"]["seeds"],
                        v["real_mm"],
                        v["shuffled_mm"],
                        v["differences"],
                        strict=True,
                    )
                ),
            ]
        ),
        f"{v['outcome']}. Mean lead {v['delta']:+.2f} mm, 95% interval {v['interval'][0]:.2f} to {v['interval'][1]:.2f} mm over {v['recordings']} recordings and {v['windows']} windows.",
        "## Engineer",
        r["analysis"]["summary"],
        r["analysis"]["limitation"],
        *negotiation.report(r),
        "## Supervisor",
        r["assessment"]["summary"],
        "## Proposed next experiment",
        r["assessment"]["next_experiment"],
        "Nothing runs until the operator approves it.",
        "## Reproduction",
        f"Forecast manifest SHA-256 {v['manifest']} · review code SHA-256 {r['verifier']}",
    ]
    return clean("\n\n".join(lines))


def bundle_files(e, t, folder=None):
    """Report, evidence and manifest, after repeating every check."""
    r = t["research"]
    negotiation.verify(e, t)
    if measure(folder) != r["verified"]:
        raise ValueError("Measurements changed")
    manifest = ((folder or world.folder()) / "manifest.json").read_bytes()
    if verification.digest(manifest) != r["verified"]["manifest"]:
        raise ValueError("Forecasts changed")
    return {
        "report.md": t["report"].encode(),
        "evidence.json": json.dumps(r, indent=2, ensure_ascii=False).encode(),
        "manifest.json": manifest,
    }


CONTRACT = study.Contract(
    settings=Strict,
    choices=(),
    jobs=lambda _: [],
    prepare=lambda *_: None,
    start=lambda *_: None,
    verify=lambda *_: measure(),
    outcome=finding,
    report=lambda t: report(t),
    script=lambda *a: scripted(*a),
    source=source,
)


async def tick(e, t):
    await study.tick(e, t, CONTRACT)
