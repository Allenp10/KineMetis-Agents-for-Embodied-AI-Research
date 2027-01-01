"""Engineer and supervisor review of the saved world model result.

Runs no training and no GPU job. The controller recomputes the result from the saved paths
before either agent sees it, and again before anything is published. Both agents are scripted
for now: they follow the fixed rules below and make no judgement of their own.
"""

import array
import asyncio
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import memory, negotiation, research, verification, world
from .lifecycle import DONE, STOP
from .messages import Objective, Strict
from .store import clean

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


class Verdict(Strict):
    """Review the analysis against the measured evidence. Negative and tied results are valid."""

    summary: str = Field(min_length=1, max_length=800)
    decision: Literal["accept", "escalate"]
    next_experiment: str = Field(min_length=1, max_length=500)


def squares(export, horizons):
    """Squared bowl error in mm^2 as {horizon: {way: [per recording: [per seed sum]]}}."""
    models = [o.id for o in export.models]
    actions = [o.id for o in export.actions]
    shape = len(models) * len(export.seeds) * len(actions)
    ways = {
        "real": ("real", "recorded"),
        "shuffled": ("shuffled", "recorded"),
        "other": ("real", "other"),
    }
    found = {h: {way: [] for way in ("count", "still", *ways)} for h in horizons}
    for r in export.recordings:
        raw, _ = world.file(r.paths.name)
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
            rows = [
                i
                for i in range(r.starts)
                if r.first_start + i + h < r.steps
                and math.fsum(steps[r.first_start + i : r.first_start + i + h]) > MOVED
            ]

            def gap(guess, i, r=r, h=h, bowl=bowl):
                true = bowl[r.first_start + i + h]
                return sum((a - b) ** 2 for a, b in zip(guess, true, strict=True)) / 100

            found[h]["count"].append(len(rows))
            found[h]["still"].append(
                [sum(gap(r.reader[r.first_start + i][3:], i) for i in rows)]
            )
            for way, (model, action) in ways.items():
                sums = []
                for s in range(len(export.seeds)):
                    base = (models.index(model) * len(export.seeds) + s) * len(
                        actions
                    ) + actions.index(action)
                    total = 0
                    for i in rows:
                        at = ((base * r.starts + i) * export.horizon + h - 1) * 6 + 3
                        total += gap(paths[at : at + 3], i)
                    sums.append(total)
                found[h][way].append(sums)
    return found


def rms(sums, counts, pick, seed):
    return math.sqrt(
        sum(sums[i][seed] for i in pick) / (3 * sum(counts[i] for i in pick))
    )


def measure():
    """Recompute the result from hash-checked files. Raises ValueError on any mismatch."""
    export, sha = world.read()
    if not export:
        raise ValueError("No saved forecasts.")
    horizons = sorted(int(h) for h in export.results)
    if MAIN not in horizons:
        raise ValueError("The main measure is missing.")
    found = squares(export, horizons)
    seeds, every = range(len(export.seeds)), range(len(export.recordings))
    leads = {}
    for h in horizons:
        block, claimed = found[h], export.results[str(h)]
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
        leads[str(h)] = round(
            statistics.fmean(ours["shuffled"]) - statistics.fmean(ours["real"]), 3
        )
        if h == MAIN:
            main = ours
    block = found[MAIN]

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
        raise ValueError("The recomputed decision differs from the reported one.")
    if world.read()[1] != sha:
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
    }


def claim(v):
    size = f"{abs(v['delta']):.1f} mm"
    wins = sum(d > 0 for d in v["differences"])
    runs = len(v["differences"])
    span = f"{v['interval'][0]:.1f} to {v['interval'][1]:.1f} mm"
    lead = f"It had the lower error in {wins} of {runs} training runs. The 95% range of its lead is {span}."
    if v["outcome"] == "Improved":
        return f"The model trained on real actions predicted the moving bowl {size} more accurately, {v['horizon']} steps ahead. {lead}"
    if v["outcome"] == "Declined":
        return f"The model trained on real actions predicted the moving bowl {size} less accurately, {v['horizon']} steps ahead. {lead}"
    return f"The comparison is not clear {v['horizon']} steps ahead. {lead}"


def scope(v):
    return f"one task, one camera and {v['recordings']} validation recordings"


def scripted(t, kind, _):
    """Fixed rules applied to the measured values. No model is called."""
    r = t["research"]
    v = r["verified"]
    pairs = dict(zip(r["config"]["seeds"], v["differences"], strict=True))
    if kind is research.Analysis:
        return kind(
            summary=f"{claim(v)} Giving it actions from other moments raised its error from "
            f"{statistics.fmean(v['real_mm']):.1f} to {v['wrong_actions_mm']:.1f} mm.",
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
        next_experiment="Carry out the edited actions in the simulator from the same starting moments and compare each outcome with the prediction. Do this before using the model for planning.",
    )


def source():
    return verification.digest(Path(__file__).read_bytes())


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
            verifier=source(),
            team={},
            phase="Verify",
        ),
    )


def report(t):
    r = t["research"]
    v = r["verified"]
    lines = [
        "# " + t["objective"],
        *(["Synthetic test data. Every number is made up."] if v["synthetic"] else []),
        "Scripted offline agents wrote the statements below from fixed rules. No AI model judged this result.",
        METHOD,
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


def bundle_files(e, t):
    """Report, evidence and manifest, after repeating every check."""
    r = t["research"]
    negotiation.verify(e, t)
    if measure() != r["verified"]:
        raise ValueError("Measurements changed")
    manifest = (world.folder() / "manifest.json").read_bytes()
    if verification.digest(manifest) != r["verified"]["manifest"]:
        raise ValueError("Forecasts changed")
    return {
        "report.md": t["report"].encode(),
        "evidence.json": json.dumps(r, indent=2, ensure_ascii=False).encode(),
        "manifest.json": manifest,
    }


PHASES = {
    "Analyze": ("worker", research.Analysis, "analysis", "Challenge"),
    "Review": ("supervisor", Verdict, "assessment", "Publish"),
}


async def tick(e, t):
    r = t["research"]
    phase = r["phase"]
    if r["verifier"] != source():
        return research.stop(e, t, "Review code changed. Start a new review.")
    if phase in ("Verify", "Publish"):
        try:
            v = await asyncio.to_thread(measure)
            if phase == "Publish":
                if v != r["verified"]:
                    raise ValueError
                negotiation.verify(e, t)
        except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError):
            return research.stop(
                e,
                t,
                "The recheck did not match the saved result. Inspect the forecasts, then start a new review.",
            )
        if t["state"] in STOP:
            return
        if phase == "Verify":
            r.update(verified=v, phase="Analyze")
            e.s.log(t, "system", "verified", claim(v))
            return e.move(t, "RUNNING")
        t["report"] = report(t)
        if not v["synthetic"]:
            memory.save(
                e.s,
                t,
                f"{t['objective']} {claim(v)} Limited to {scope(v)}.",
                "shared",
                t["id"],
                key=t["id"],
            )
        r["phase"] = "Complete"
        return e.move(t, "COMPLETED")
    if phase in negotiation.PHASES:
        role, kind = negotiation.PHASES[phase]
        result = await research.message(e, t, kind, role, scripted)
        try:
            return negotiation.record(e, t, phase, result)
        except (ValueError, KeyError, IndexError, TypeError):
            return research.stop(
                e,
                t,
                "A statement does not match the active seed or turn. Inspect the recorded evidence.",
            )
    role, kind, field, following = PHASES[phase]
    r[field] = await research.message(e, t, kind, role, scripted)
    if r[field].get("decision") == "escalate":
        return research.stop(
            e, t, "Supervisor requested review. Inspect the evidence and assessment."
        )
    r["phase"] = following
    e.move(t, "WAITING_FOR_REVIEW", role)
