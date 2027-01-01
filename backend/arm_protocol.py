"""KineMetis paired MuJoCo study. The exported copy is a standalone replicator."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

BASELINE = [2.5, 2.5]
MASSES = [0.7, 1.4]
SHARED = [[g, g] for g in (1.0, 1.75, 2.5, 3.25, 4.0)]
STAGES = ("screen", "challenge", "correct", "confirm", "replicate")
QUESTION = (
    "Can damping tuning reduce reaching error on both the standard and heavier arm?"
)
RULE = "On each fresh set require at least 2 mm paired mean reduction, a positive 95% bootstrap lower bound, lower mean error at each mass and no loss of settled targets at either mass."


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def design(seed, budget):
    if (
        type(seed) is not int
        or not 0 <= seed <= 2147483647
        or type(budget) is not int
        or not 216 <= budget <= 408
    ):
        raise ValueError("Invalid study budget or seed")
    n = (budget - 120) // 12
    seeds = random.Random(seed).sample(range(2**31), 12 + 2 * n)
    return dict(
        question=QUESTION,
        seed=seed,
        budget=budget,
        baseline=BASELINE,
        masses=MASSES,
        shared=SHARED,
        targets=dict(
            screen=seeds[:6],
            challenge=seeds[:6],
            correct=seeds[6:12],
            confirm=seeds[12 : 12 + n],
            replicate=seeds[12 + n :],
        ),
        outcome="Mean tip error in mm over 101 samples at 20 ms intervals. Positive reduction favors the new controller.",
        search="Rank shared gains by worst mean reduction across both masses. Test half and three-quarter elbow damping at the most robust shoulder gain. Select the strongest nonbaseline alternative by worst mean reduction on new tuning targets. Ties use list order.",
        rule=RULE,
        bootstrap_draws=2000,
    )


def unique(gains):
    result = []
    for pair in gains:
        if pair not in result:
            result.append(pair)
    return result


def best_shared(screen, challenge):
    return max(
        range(len(SHARED)),
        key=lambda i: min(
            screen["scores"][i]["delta"], challenge["scores"][i]["delta"]
        ),
    )


def next_batch(plan, history):
    stage = STAGES[len(history)]
    if stage in ("screen", "challenge"):
        gains = SHARED
        masses = [MASSES[len(history)]]
    elif stage == "correct":
        masses = MASSES
        i = best_shared(*history)
        winner = SHARED[i]
        shoulder = winner[0]
        gains = unique(
            [
                BASELINE,
                history[0]["winner"],
                winner,
                [shoulder, shoulder / 2],
                [shoulder, shoulder * 0.75],
                *SHARED,
            ]
        )[:5]
    else:
        masses = MASSES
        # Both tests are frozen at the tuning decision, even if confirmation fails.
        chosen = history[2]["winner"]
        gains = unique([BASELINE, chosen, [chosen[0], chosen[0]]])
    job = dict(stage=stage, seeds=plan["targets"][stage], masses=masses, gains=gains)
    if sum(x["rollouts"] for x in history) + count(job) > plan["budget"]:
        raise ValueError("Rollout budget exhausted")
    return job


def count(job):
    return len(job["seeds"]) * len(job["masses"]) * len(job["gains"])


def score(record, seed, mass, gains):
    trace = record["trace"]
    if (
        (record["seed"], record["mass"], record["gains"]) != (seed, mass, gains)
        or len(trace) != 101
        or trace[0][:2] != [0, 0]
    ):
        raise ValueError("Unexpected trajectory")
    rng = random.Random(seed)
    a, b = rng.uniform(-1, 1), rng.uniform(0.45, 1.9)
    goal = 0.4 * complex(math.cos(a), math.sin(a)) + 0.3 * complex(
        math.cos(a + b), math.sin(a + b)
    )
    errors = []
    for frame in trace:
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in frame):
            raise ValueError("Invalid frame")
        shoulder, elbow, x, y = frame
        tip = complex(
            0.4 * math.cos(shoulder) + 0.3 * math.cos(shoulder + elbow),
            0.4 * math.sin(shoulder) + 0.3 * math.sin(shoulder + elbow),
        )
        if abs(tip - complex(x, y)) > 1e-6:
            raise ValueError("Tip position disagrees with joint angles")
        errors.append(abs(tip - goal) * 1000)
    return dict(
        seed=seed,
        mass=mass,
        shoulder=gains[0],
        elbow=gains[1],
        mm=mean(errors),
        settled=max(errors[-11:]) <= 20,
    )


def interval(differences, seed, draws):
    # A sampling unit is one target with all masses and both controller outcomes.
    rng = random.Random(seed)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(draws))
    return [samples[int(0.025 * draws)], samples[int(0.975 * draws) - 1]]


def analyze(plan, job, raw):
    data = json.loads(raw)
    if (
        data["job"] != job
        or data["version"] != "3.3.7"
        or len(data["records"]) != count(job)
    ):
        raise ValueError("Batch mismatch")
    records = iter(data["records"])
    scores = []
    rows = []
    for mass in job["masses"]:
        xml = ElementTree.fromstring(data["models"][str(mass)])
        if (
            float(xml.find("./worldbody/body/body/geom").attrib["mass"]) != mass
            or float(xml.find("option").attrib["timestep"]) != 0.002
        ):
            raise ValueError("Unexpected arm configuration")
        for seed in job["seeds"]:
            for gains in job["gains"]:
                rows.append(score(next(records), seed, mass, gains))
    index = {(r["mass"], r["seed"], r["shoulder"], r["elbow"]): r for r in rows}

    def values(mass, g):
        return [index[(mass, s, *g)] for s in job["seeds"]]

    for g in job["gains"]:
        conditions = []
        for mass in job["masses"]:
            base = values(mass, BASELINE)
            test = values(mass, g)
            diffs = [a["mm"] - b["mm"] for a, b in zip(base, test, strict=True)]
            conditions.append(
                dict(
                    mass=mass,
                    mm=mean(x["mm"] for x in test),
                    settled=sum(x["settled"] for x in test),
                    delta=mean(diffs),
                    differences=diffs,
                )
            )
        scores.append(
            dict(
                gains=g,
                conditions=conditions,
                delta=mean(c["delta"] for c in conditions),
                worst=min(c["delta"] for c in conditions),
            )
        )
    stage = job["stage"]
    choices = [
        s for s in scores if s["gains"] != BASELINE or stage in ("screen", "challenge")
    ]
    winner = (
        max(choices, key=lambda s: s["worst"]) if stage in STAGES[:3] else scores[1]
    )
    result = dict(
        stage=stage,
        rollouts=len(rows),
        sha256=digest(raw),
        python=data["python"],
        scores=scores,
        winner=winner["gains"],
    )
    if stage in STAGES[3:]:
        diffs = [
            mean(pair)
            for pair in zip(
                *(c["differences"] for c in winner["conditions"]), strict=True
            )
        ]
        bounds = interval(diffs, job["seeds"][0], plan["bootstrap_draws"])
        reasons = []
        if mean(diffs) < 2:
            reasons.append("mean benefit below 2 mm")
        if bounds[0] <= 0:
            reasons.append("interval includes a nonpositive benefit")
        for a, b in zip(scores[0]["conditions"], winner["conditions"], strict=True):
            if b["delta"] <= 0:
                reasons.append(f"no gain at {b['mass']} kg")
            if b["settled"] < a["settled"]:
                reasons.append(f"fewer settled targets at {b['mass']} kg")
        result.update(
            delta=mean(diffs),
            interval=bounds,
            reasons=reasons,
            passed=not reasons,
            wins=sum(x > 0 for x in diffs),
            n=len(diffs),
        )
    return result, rows


def conclusion(plan, history):
    if [x["stage"] for x in history] != list(STAGES):
        raise ValueError("Incomplete study")
    screen, challenge, correction, confirm, replicate = history
    winner = correction["winner"]
    robust = SHARED[best_shared(screen, challenge)]
    passed = confirm["passed"] and replicate["passed"]
    recommendation = winner if passed else BASELINE
    return dict(
        supported=passed,
        chosen=winner,
        recommendation=recommendation,
        robust=robust,
        rollouts=sum(x["rollouts"] for x in history),
        summary=(
            "Both fresh sets met the decision rule."
            if passed
            else "The proposed change did not meet the rule on both fresh sets."
        )
        + f" Recommended shoulder and elbow damping = {recommendation[0]:g} and {recommendation[1]:g}.",
    )


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def gain(pair):
    return f"{pair[0]:g} / {pair[1]:g}"


def report(plan, history, result):
    lines = [
        "# " + QUESTION,
        "",
        result["summary"],
        "",
        f"Study seed {plan['seed']} · {result['rollouts']} of {plan['budget']} permitted reaches · MuJoCo 3.3.7 · Python {history[0]['python']}",
        "",
        "## Protocol",
        "",
        plan["outcome"],
        "",
        "Each controller starts at rest. Both joints have proportional gain 16 and torque limits of ±8. The distal link weighs 0.7 or 1.4 kg. Each target is generated from one seed. Settling requires remaining within 20 mm throughout the last 200 ms.",
        "",
        plan["rule"],
        "",
        "## Adaptive search",
        "",
        f"On six paired targets the nominal winner was {gain(history[0]['winner'])}. Doubling the distal mass on those same targets favored {gain(history[1]['winner'])}. Gains are listed shoulder / elbow.",
        "",
        f"The best worst-case shared setting was {gain(result['robust'])}. On six new targets the search tested lighter elbow damping and selected {gain(result['chosen'])} as the strongest alternative. This choice was frozen before confirmation.",
        "",
        "| Stage | Damping | Standard arm (mm) | Heavier arm (mm) | Mean reduction (mm) |",
        "|---|---|---:|---:|---:|",
    ]
    for h in history:
        for s in h["scores"]:
            vals = {c["mass"]: f"{c['mm']:.3f}" for c in s["conditions"]}
            lines.append(
                f"| {h['stage']} | {gain(s['gains'])} | {vals.get(0.7, '—')} | {vals.get(1.4, '—')} | {s['delta']:+.3f} |"
            )
    lines += ["", "## Fresh target tests", ""]
    for h in history[3:]:
        lo, hi = h["interval"]
        lines += [
            f"### {h['stage'].capitalize()}",
            "",
            f"Mean reduction {h['delta']:+.3f} mm, paired 95% bootstrap interval [{lo:+.3f}, {hi:+.3f}] mm. Improved on {h['wins']} of {h['n']} target pairs averaged across masses.",
            "",
            "Decision rule met."
            if h["passed"]
            else "Rule failed because of " + ", ".join(h["reasons"]) + ".",
            "",
        ]
        for a, b in zip(
            h["scores"][0]["conditions"], h["scores"][1]["conditions"], strict=True
        ):
            lines += [
                f"- {a['mass']} kg · {a['mm']:.3f} → {b['mm']:.3f} mm · settled targets {a['settled']} → {b['settled']} of {h['n']}"
            ]
        if result["chosen"][0] != result["chosen"][1]:
            ablation = next(
                s for s in h["scores"] if s["gains"] == [result["chosen"][0]] * 2
            )
            lines += [
                "",
                f"Elbow ablation. Compared with equal damping at the same shoulder gain, the split setting reduced error by {h['delta'] - ablation['delta']:+.3f} mm.",
            ]
        lines += [""]
    lines += [
        "## Interpretation limits",
        "",
        "Each interval uses 2,000 paired bootstrap samples of whole targets with both masses kept together. Samples within a trajectory are dependent. The two fresh sets are disjoint draws from the same target distribution. This is a zero-gravity planar simulator without contact, sensor noise or latency. Results do not establish physical robot performance.",
        "",
        "A follow-up could vary actuator delay while keeping these gains frozen. See protocol.json for the target seeds and metrics.csv for each rollout.",
    ]
    return "\n".join(lines) + "\n"


def standalone():
    parser = argparse.ArgumentParser(
        description="Run a new local study in a unique output directory."
    )
    parser.add_argument(
        "--seed", type=int, help="Use a new seed instead of the archived seed"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    archived = json.loads((root / "protocol.json").read_bytes())
    plan = design(
        archived["seed"] if args.seed is None else args.seed, archived["budget"]
    )
    if args.seed is None and plan != archived:
        raise ValueError("Archived protocol changed")
    out = Path(tempfile.mkdtemp(prefix="replication-", dir=root))
    print("Output", out, flush=True)
    (out / "protocol.json").write_text(json.dumps(plan, indent=2))
    history = []
    metrics = []
    for stage in STAGES:
        job = next_batch(plan, history)
        (out / f"{stage}-intent.json").write_text(json.dumps(job, indent=2))
        cmd = [
            sys.executable,
            "-I",
            str(root / "runner.py"),
            "--batch",
            json.dumps(job),
        ]
        run = subprocess.run(cmd, cwd=out, check=True, capture_output=True, timeout=60)
        raw = (out / f"{stage}.json").read_bytes()
        if digest(raw) != json.loads(run.stdout)["sha256"]:
            raise ValueError("Invalid batch digest")
        result, rows = analyze(plan, job, raw)
        history.append(result)
        metrics.extend(dict(stage=stage, **r) for r in rows)
        print(stage, result["winner"], flush=True)
    verdict = conclusion(plan, history)
    (out / "metrics.csv").write_bytes(csv_bytes(metrics))
    (out / "report.md").write_text(report(plan, history, verdict), encoding="utf8")
    (out / "results.json").write_text(
        json.dumps(dict(history=history, result=verdict), indent=2)
    )
    print(verdict["summary"])
    if args.seed is None:
        expected = json.loads((root / "results.json").read_bytes())
        if verdict != expected["result"] or any(
            abs(a["delta"] - b["delta"]) > 1e-5
            for a, b in zip(history[3:], expected["history"][3:], strict=True)
        ):
            raise SystemExit(
                "Result differed from the archive. Inspect the new report."
            )
        identical = all(
            a["sha256"] == b["sha256"]
            for a, b in zip(history, expected["history"], strict=True)
        )
        print(
            "Matched decision and both held-out mean reductions. Identical raw batches =",
            identical,
        )


if __name__ == "__main__":
    standalone()
