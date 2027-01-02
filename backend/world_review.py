"""Engineer and supervisor review of a world model result.

Runs no training and no GPU job. The controller recomputes the result from the saved paths
before either agent sees it, and again before anything is published. Both agents are scripted
for now: they follow the fixed rules below and make no judgement of their own.

`create` reviews the forecasts on the World Models page. `world_study` uses the same checks,
statements and report for a study that it ran from the start. Every result compares two versions
of a model that differ in one setting, and a lead above zero favors the candidate. One study can
only say that a version looks better. Whether an idea is confirmed is for `campaign` to say.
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
MOVED = 50  # tenths of a millimetre
TOLERANCE = 0.05  # millimetres, because saved paths are rounded to 0.1
DRAWS = 4000
ARMS = ("candidate", "baseline")
# Words for the first studies, which were saved before other settings could be compared.
FIRST = {
    "compare": "actions",
    "models": {
        "candidate": {"label": "Real actions", "words": "trained on real actions"},
        "baseline": {
            "label": "Shuffled actions",
            "words": "trained on shuffled actions",
        },
    },
}


def method(encoders, candidate, baseline, main):
    return (
        f"World models predict {encoders} features from recent frames and the robot's actions. "
        f"The candidate is the model {candidate} and the baseline is the one {baseline}. "
        "Everything else is the same, including the training moments and, where the setting "
        "allows it, the starting weights. Primary score is bowl position error per axis, "
        f"{main} steps ahead, over windows where the bowl moves. Each difference is baseline "
        "error minus candidate error in millimetres, so a positive value favors the candidate. "
        "A version counts as better only if it leads in every training seed and the 95% "
        "interval over recordings excludes zero."
    )


def question(compare, candidate, baseline):
    if compare == "actions":
        return "Does training on the robot's real actions help a world model predict the bowl?"
    return f"Does a world model predict the bowl better with {candidate} than with {baseline}?"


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
        "candidate": ("candidate", "recorded"),
        "baseline": ("baseline", "recorded"),
        "other": ("candidate", "other"),
    }
    read = [f"reader_{arm}" for arm in ARMS]
    parts = {
        h: {"bowl_moving": slice(3, 6)}
        | {k: v for k, v in OTHERS.items() if getattr(export.results[str(h)], k)}
        for h in horizons
    }
    found = {
        h: {
            part: {way: [] for way in ("count", "still", *read, *ways)}
            for part in parts[h]
        }
        for h in horizons
    }
    for r in export.recordings:
        raw, _ = world.file(r.paths.name, folder, export.split)
        if len(raw) != shape * r.starts * export.horizon * 12 or any(
            len(row) != 6 for row in r.positions + r.readers[0] + r.readers[1]
        ):
            raise ValueError("Saved paths have an unexpected size.")
        paths = array.array("h", raw)
        if sys.byteorder == "big":
            paths.byteswap()
        # Format 1 reported this the way its reader saw the object.
        now = r.readers[0] if export.format == 1 else r.positions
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
                    [sum(gap(now[r.first_start + i], i) for i in rows)]
                )
                for name, seen in zip(read, r.readers, strict=True):
                    later = r.first_start + h
                    block[name].append([sum(gap(seen[later + i], i) for i in rows)])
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


def measure(folder=None, split="validation"):
    """Recompute the result from hash-checked files. Raises ValueError on any mismatch."""
    export, sha = world.read(folder, split)
    if not export:
        raise ValueError("No saved forecasts.")
    horizons = sorted(int(h) for h in export.results)
    if export.main not in horizons:
        raise ValueError("The main measure is missing.")
    found = squares(export, horizons, folder)
    seeds, every = range(len(export.seeds)), range(len(export.recordings))
    leads = {}

    def compare(block, claimed):
        ours = {
            way: [rms(block[way], block["count"], every, s) for s in seeds]
            for way in ARMS
        }
        for way in ARMS:
            reported = getattr(claimed, f"{way}_mm")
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
            statistics.fmean(ours["baseline"]) - statistics.fmean(ours["candidate"]), 3
        )
        if h == export.main:
            main = ours
    block = found[export.main]["bowl_moving"]
    floor = {k: rms(block[f"reader_{k}"], block["count"], every, 0) for k in ARMS}
    claimed = export.results[str(export.main)].reader_mm
    if any(abs(floor[k] - claimed[k]) > TOLERANCE for k in ARMS):
        raise ValueError("The recomputed reading errors differ from the reported ones.")

    def lead(pick):
        return statistics.fmean(
            rms(block["baseline"], block["count"], pick, s)
            - rms(block["candidate"], block["count"], pick, s)
            for s in seeds
        )

    rng = random.Random(7)
    usable = [i for i in every if block["count"][i]]
    drawn = sorted(lead(rng.choices(usable, k=len(usable))) for _ in range(DRAWS))
    interval = [round(drawn[int(DRAWS * q)], 3) for q in (0.025, 0.975)]
    differences = [
        round(b - a, 3)
        for a, b in zip(main["candidate"], main["baseline"], strict=True)
    ]
    outcome = "Tied"
    if min(differences) > 0 and interval[0] > 0:
        outcome = "Improved"
    elif max(differences) < 0 and interval[1] < 0:
        outcome = "Declined"
    if outcome != {"candidate": "Improved", "baseline": "Declined"}.get(
        export.better, "Tied"
    ):
        # Format 1 had no word for a baseline that was better. Otherwise, with few recordings
        # the range can end almost exactly at zero. Two honest resamples may then disagree, and
        # the careful answer is that the result is not clear.
        share = sum(v <= 0 for v in drawn) / DRAWS
        alike = min(differences) > 0 or max(differences) < 0
        edge = alike and abs(min(share, 1 - share) - 0.025) <= 0.015
        level = min(abs(d) for d in differences) <= TOLERANCE / 10
        if not (export.format == 1 and outcome == "Declined"):
            if not (edge or level):
                raise ValueError(
                    "The recomputed decision differs from the reported one."
                )
            outcome = "Tied"
    if world.read(folder, split)[1] != sha:
        raise ValueError("Saved forecasts changed during the check.")
    return {
        "manifest": sha,
        "synthetic": export.synthetic,
        "compare": export.compare,
        "models": {m.id: {"label": m.label, "words": m.words} for m in export.models},
        "horizon": export.main,
        "windows": sum(block["count"]),
        "recordings": len(every),
        "candidate_mm": [round(v, 3) for v in main["candidate"]],
        "baseline_mm": [round(v, 3) for v in main["baseline"]],
        "wrong_actions_mm": round(
            statistics.fmean(
                rms(block["other"], block["count"], every, s) for s in seeds
            ),
            3,
        ),
        "stays_still_mm": round(rms(block["still"], block["count"], every, 0), 3),
        "reader_mm": {k: round(v, 3) for k, v in floor.items()},
        "lead_by_horizon_mm": leads,
        "differences": differences,
        "delta": round(statistics.fmean(differences), 3),
        "deviation": round(statistics.pstdev(differences), 3),
        "interval": interval,
        "outcome": outcome,
    } | ({"others": others} if others else {})


def current(v):
    """Measurements in today's form. The first studies saved them under other names."""
    if "compare" in v:
        return v
    names = {"real_mm": "candidate_mm", "shuffled_mm": "baseline_mm"}
    made = FIRST | {names.get(k, k): value for k, value in v.items()}
    if "others" in v:
        made["others"] = {
            part: {
                h: {"candidate": pair["real"], "baseline": pair["shuffled"]}
                for h, pair in rows.items()
            }
            for part, rows in v["others"].items()
        }
    return made


def same(found, saved):
    """Whether a fresh recheck gives the saved measurements again."""
    if "compare" in saved:
        return found == saved
    saved = current(saved)
    return {k: found[k] for k in saved} == saved


def claim(v):
    size = f"{abs(v['delta']):.1f} mm"
    wins = sum(d > 0 for d in v["differences"])
    runs = len(v["differences"])
    span = f"{v['interval'][0]:.1f} to {v['interval'][1]:.1f} mm"
    lead = f"had the lower error in {wins} of {runs} training runs. The 95% range of its lead is {span}."
    first, second = (v["models"][k]["words"] for k in ARMS)
    if v["outcome"] == "Tied":
        return f"It is not clear whether the model {first} predicts the moving bowl better than the one {second}, {v['horizon']} steps ahead. The first {lead}"
    how = "more" if v["outcome"] == "Improved" else "less"
    return f"The model {first} predicted the moving bowl {size} {how} accurately than the one {second}, {v['horizon']} steps ahead. It {lead}"


def misled(v):
    """What wrong actions did to the candidate."""
    usual, wrong = (
        f"{statistics.fmean(v['candidate_mm']):.1f}",
        f"{v['wrong_actions_mm']:.1f}",
    )
    if usual == wrong:
        return f"Giving it actions from other moments left its error at {usual} mm."
    did = "raised" if float(wrong) > float(usual) else "lowered"
    return f"Giving it actions from other moments {did} its error from {usual} to {wrong} mm."


def reading(v):
    """Each encoder has its own position reader, so a comparison of encoders includes both."""
    first, second = (f"{v['reader_mm'][k]:.1f}" for k in ARMS)
    return f"On true frames, the position readers of the two encoders are off by {first} and {second} mm."


def readers(v):
    """Whether the winner's position reader alone could account for the lead of an encoder.

    If both models predicted equally well, the lead could not be larger than the difference
    between their readers. So a larger lead has to come partly from predicting better.
    """
    if v["compare"] != "encoder" or v["outcome"] == "Tied":
        return ""
    won, lost = ARMS if v["outcome"] == "Improved" else reversed(ARMS)
    gap = v["reader_mm"][lost] - v["reader_mm"][won]
    start = f" The position reader for {v['models'][won]['label']} is"
    if gap <= 0:
        return f"{start} no better on true frames, so it does not explain the lead."
    much = "enough" if gap >= abs(v["delta"]) else "too little"
    return f"{start} also {gap:.1f} mm better on true frames, {much} to explain the whole lead."


def scope(v):
    count = f" and {v['recordings']} validation recordings"
    if "test" in v:
        count = f", {v['recordings']} validation and {v['test']['recordings']} test recordings"
    return f"one task, one camera{count}"


def role(t):
    """What a study is for in a campaign: "try", "repeat" or nothing."""
    return (t["research"].get("campaign") or {}).get("role")


def finding(v, role=None):
    v = current(v)
    text = f"{claim(v)}{readers(v)} Limited to {scope(v)}."
    if role == "repeat":
        text = f"Repeat with new seeds on new recordings. {text}"
        if "test" in v:
            text += f" On the test recordings alone: {claim(v['test'])}"
    elif v["outcome"] != "Tied":
        text += " It has not been repeated on new recordings, so it is not confirmed."
    return text


def scripted(t, kind, _):
    """Fixed rules applied to the measured values. No model is called."""
    r = t["research"]
    v = r["verified"]
    encoders = v["compare"] == "encoder"
    first, second = (v["models"][k] for k in ARMS)
    pairs = dict(zip(r["config"]["seeds"], v["differences"], strict=True))
    if kind is research.Analysis:
        limits = f"The evidence covers {scope(v)}. Predictions for edited actions have not been checked in the simulator."
        if encoders:
            limits += f" {reading(v)}"
        return kind(summary=f"{claim(v)} {misled(v)}", limitation=limits)
    if kind is negotiation.Challenge:
        # The seed that fits the claim least is the hardest one for it to survive.
        sign = -1 if v["outcome"] == "Declined" else 1
        seed = min(pairs, key=lambda s: sign * pairs[s])
        size = f"{abs(pairs[seed]):.1f} mm"
        if sign * pairs[seed] <= 0:
            other = second if sign > 0 else first
            return kind(
                seed=seed,
                concern="variation",
                summary=f"Seed {seed} favored the model {other['words']} by {size}. Can the claim stand when a training run disagrees?",
            )
        if encoders:
            return kind(
                seed=seed,
                concern="interpretation",
                summary=f"Seed {seed} has the smallest lead, {size}. {reading(v)} How much of the lead comes from reading positions instead of predicting?",
            )
        return kind(
            seed=seed,
            concern="generalization",
            summary=f"Seed {seed} has the smallest lead, {size}. Every seed was scored on the same {v['recordings']} recordings of one task. What can be claimed beyond them?",
        )
    if kind is negotiation.Response:
        seed = r["negotiation"]["challenge"]["seed"]
        clear = v["outcome"] != "Tied"
        ahead = (second if v["outcome"] == "Declined" else first)["label"]
        if v["compare"] == "actions":
            meaning = (
                "This shows the model uses the robot's actions here. It does not show better planning, other tasks or other cameras."
                if v["outcome"] == "Improved"
                else "This does not show that the model uses the robot's actions."
            )
        elif clear:
            meaning = f"This favors {ahead} here. It does not show better planning, other tasks or other cameras."
        else:
            meaning = "This does not show that either setting is better."
        return kind(
            seed=seed,
            position="amend",
            outcome=v["outcome"],
            summary=f"Nothing beyond {scope(v)}. I limit the claim to those. {meaning}{readers(v)}",
        )
    if kind is negotiation.Resolution:
        return kind(
            seed=r["negotiation"]["challenge"]["seed"],
            decision="accept",
            summary="The limited claim matches the recomputed result. Other tasks, cameras and planning remain open.",
        )
    status = "The test recordings stay sealed, so this is a development result."
    if "test" in v:
        status = "The test recordings were opened once, after the repeat held."
    return Verdict(
        summary=f"Accepted for {scope(v)} only. The controller recomputed the errors and the decision from the saved paths, and both matched. {status}",
        decision="accept",
        next_experiment=following(v, role(t)),
    )


def following(v, role=None):
    if role == "try":
        return "None for now. When every try is done, the campaign repeats the best one on new recordings."
    if role == "repeat":
        return "None for now. The campaign decides by the rules that were fixed before it started."
    if v["synthetic"]:
        return "Run the same study on real robot recordings. Practice data only tests the machinery."
    if v["compare"] == "actions":
        return "Carry out the edited actions in the simulator from the same starting moments and compare each outcome with the prediction. Do this before using the model for planning."
    if v["outcome"] == "Tied":
        return f"Keep {v['models']['baseline']['label']}. A clear answer needs more recordings or another task."
    ahead = "baseline" if v["outcome"] == "Declined" else "candidate"
    return f"Repeat the comparison on a second task before relying on {v['models'][ahead]['label']}."


def source():
    """Hash of every file that checks a result."""
    names = (
        "study.py",
        "negotiation.py",
        "world.py",
        "world_review.py",
        "world_study.py",
        "openings.py",
        "rules.py",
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
    first, second = export.models
    encoders = " and ".join(export.encoders.values())
    asked = question(export.compare, first.label, second.label)
    if export.compare == "actions":
        asked = (
            "Does the V-JEPA 2 world model use the robot's actions to predict the bowl?"
        )
    return e.create(
        Objective(objective=asked, demo="training", dollars=0),
        research=dict(
            study=STUDY,
            config={"seeds": export.seeds, "negotiate": True, "configured": False},
            runs=[],
            method=method(encoders, first.words, second.words, export.main),
            team={},
            phase="Verify",
        ),
    )


def numbers(r, v):
    """A table with every training run, and one line that sums it up."""
    first, second = (v["models"][k]["label"] for k in ARMS)
    runs = zip(
        r["config"]["seeds"],
        v["candidate_mm"],
        v["baseline_mm"],
        v["differences"],
        strict=True,
    )
    rows = [
        f"| {seed} | {a:.2f} mm | {b:.2f} mm | {d:+.2f} mm |" for seed, a, b, d in runs
    ]
    return [
        "\n".join(
            [f"| Seed | {first} | {second} | Lead |", "|---|---|---|---|", *rows]
        ),
        f"{v['outcome']}. Mean lead {v['delta']:+.2f} mm, 95% interval {v['interval'][0]:.2f} to {v['interval'][1]:.2f} mm over {v['recordings']} recordings and {v['windows']} windows, {v['horizon']} steps ahead.",
    ]


def report(t, extra=()):
    r = t["research"]
    v = r["verified"]
    opened = []
    if "test" in v:
        opened = ["## Test recordings, opened once", *numbers(r, v["test"])]
    lines = [
        "# " + t["objective"],
        *(["Synthetic test data. Every number is made up."] if v["synthetic"] else []),
        "Scripted offline agents wrote the statements below from fixed rules. No AI model judged this result.",
        r["method"],
        *extra,
        "## Controller measurements",
        *numbers(r, v),
        f"On true frames the position reader is off by {v['reader_mm']['candidate']:.2f} mm for the first and {v['reader_mm']['baseline']:.2f} mm for the second. No forecast can look better than that.",
        *opened,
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
    if not same(measure(), t["research"]["verified"]):
        raise ValueError("Measurements changed")
    return papers(e, t, world.folder())


def papers(e, t, folder):
    """Report, evidence and manifest of a result whose measurements were just repeated."""
    r = t["research"]
    negotiation.verify(e, t)
    manifest = (folder / "manifest.json").read_bytes()
    if verification.digest(manifest) != r["verified"]["manifest"]:
        raise ValueError("Forecasts changed")
    return {
        "report.md": t["report"].encode(),
        "evidence.json": json.dumps(r, indent=2, ensure_ascii=False).encode(),
        "manifest.json": manifest,
    }


CONTRACT = study.Contract(
    settings=Strict,
    choices=lambda _: {},
    jobs=lambda _: [],
    about=lambda _: {},
    prepare=lambda *_: None,
    start=lambda *_: None,
    verify=lambda *_: measure(),
    outcome=lambda _, v: finding(v),
    report=lambda t: report(t),
    script=lambda *a: scripted(*a),
    source=source,
)


async def tick(e, t):
    await study.tick(e, t, CONTRACT)
