"""Replay GridWorld checkpoints and validate fixed CartPole evaluation records."""

import hashlib
import json
import math
from statistics import mean, pstdev

from pydantic import StrictInt

from . import tools
from .messages import Strict
from .settings import ROOT

WALL = {2, 8, 14, 20}
STARTS = [i for i in range(1, 35) if i not in WALL]


class Holdout(Strict):
    seeds: list[StrictInt]
    selected_step: StrictInt
    selected: list[StrictInt]
    final: list[StrictInt]


def cartpole(root, r):
    cfg = r["config"]
    records = r["metrics"]
    if len(records) != cfg["rounds"] or len(r["checkpoints"]) != len(records):
        raise ValueError("Incomplete training")
    for i, (m, cp) in enumerate(zip(records, r["checkpoints"]), 1):
        expected = f"ppo-{cfg['seed']}/policy-{i * 2048}.zip"
        path = tools.existing_file(root, expected)
        if (
            m["step"] != i * 2048
            or cp["step"] != m["step"]
            or m["checkpoint"] != expected
            or cp["path"] != expected
            or not path
            or path.stat().st_size > 32_000_000
            or digest(path.read_bytes()) != cp["sha256"]
            or m["evaluation_seeds"]
            != list(range(cfg["seed"] + 1000, cfg["seed"] + 1005))
            or len(m["seed_means"]) != 5
            or not all(1 <= x <= 500 for x in m["seed_means"])
            or m["evaluation"] != mean(m["seed_means"])
        ):
            raise ValueError("Validation mismatch")
    selected = max(records, key=lambda m: m["evaluation"])
    h = Holdout.model_validate(records[-1]["holdout"])
    if (
        h.seeds != list(range(2**32 - 25, 2**32))
        or h.selected_step != selected["step"]
        or len(h.final) != 25
        or len(h.selected) != 25
        or any(not 1 <= x <= 500 for x in h.final + h.selected)
        or (h.selected_step == records[-1]["step"] and h.selected != h.final)
    ):
        raise ValueError("Invalid held-out evaluation")
    diffs = [a - b for a, b in zip(h.selected, h.final)]
    return dict(
        selected_step=h.selected_step,
        selected=mean(h.selected),
        final=mean(h.final),
        delta=mean(diffs),
        deviation=pstdev(diffs),
        episodes=len(diffs),
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rollout(q, start):
    state = start
    trace = [state]
    for step in range(60):
        action = max(range(4), key=q[state].__getitem__)
        y, x = divmod(state, 6)
        dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[action]
        x += dx
        y += dy
        if 0 <= x < 6 and 0 <= y < 6 and 6 * y + x not in WALL:
            state = 6 * y + x
        trace.append(state)
        if state == 35:
            return 20 - step, trace
    return -60, trace


def inspect_run(root, record, arm, seed, alpha, episodes, source):
    cfg = record["config"]
    key = record["id"]
    if (
        record["state"] != "COMPLETED"
        or record.get("exit") != 0
        or cfg["mode"] != "grid"
        or cfg["seed"] != seed
        or cfg["alpha"] != alpha
        or cfg["episodes"] != episodes
        or record["source"] != source
        or digest(
            tools.read(tools.path(root, f"runs/{key}/source.py"), 1000000).encode()
        )
        != source
    ):
        raise ValueError("Run mismatch")
    rows = []
    for step in (episodes // 2, episodes):
        path = f"runs/{key}/q-{step}.json"
        (cp,) = [
            c for c in record["checkpoints"] if c["step"] == step and c["path"] == path
        ]
        (sample,) = [
            m
            for m in record["metrics"]
            if m["step"] == step and m.get("checkpoint") == path
        ]
        with tools.path(root, path).open("rb") as f:
            raw = f.read(50001)
        if len(raw) > 50000 or digest(raw) != cp.get("sha256"):
            raise ValueError("Changed policy")
        q = json.loads(raw)
        if (
            not isinstance(q, list)
            or len(q) != 36
            or not all(
                isinstance(row, list)
                and len(row) == 4
                and all(type(x) in (int, float) and math.isfinite(x) for x in row)
                for row in q
            )
        ):
            raise ValueError("Invalid policy")
        score, trace = rollout(q, 0)
        if sample["evaluation"] != score or sample["success"] is not (trace[-1] == 35):
            raise ValueError("Evaluation mismatch")
        rows.append(
            dict(path=path, sha256=cp["sha256"], step=step, score=score, trace=trace)
        )
    scores = [rollout(q, start)[0] for start in STARTS]
    return dict(
        id=key,
        arm=arm,
        seed=seed,
        alpha=alpha,
        final=rows[-1],
        best=max(rows, key=lambda x: x["score"]),
        alternate=mean(scores),
        goals=sum(x != -60 for x in scores),
        scores=scores,
    )


def verify(e, t):
    r = t["research"]
    cfg = r["config"]
    seeds = cfg["seeds"]
    results = t["results"][r.get("offset", 0) :]
    if len(results) != 2 * len(seeds):
        raise ValueError("Incomplete comparison")
    rows = []
    for i, result in enumerate(results):
        run = e.experiments.records[result["id"]]
        arm = ("baseline", "candidate")[i % 2]
        if run["task"] != t["id"] or run["id"] != r["runs"][i]:
            raise ValueError("Unexpected run")
        rows.append(
            inspect_run(
                e.s.folder(t),
                run,
                arm,
                seeds[i // 2],
                cfg[arm],
                cfg["episodes"],
                r["source"],
            )
        )
    a, b = rows[::2], rows[1::2]
    diffs = [y["alternate"] - x["alternate"] for x, y in zip(a, b)]
    effect = mean(diffs)
    return dict(
        rows=rows,
        starts=STARTS,
        baseline=mean(x["alternate"] for x in a),
        candidate=mean(y["alternate"] for y in b),
        delta=effect,
        differences=diffs,
        deviation=pstdev(diffs),
        outcome="Improved"
        if effect > 1e-9
        else "Declined"
        if effect < -1e-9
        else "Tied",
    )


def trainer_hash():
    return digest((ROOT / "examples/gridworld.py").read_bytes())


def verify_history(e, t):
    """Recheck every earlier screening pair before relying on the winner."""
    r = t["research"]
    offset = 0
    for stage in r.get("previous", []):
        end = offset + len(stage["runs"])
        past = dict(
            t,
            results=t["results"][offset:end],
            research=dict(stage, source=r["source"]),
        )
        if verify(e, past) != stage["verified"]:
            raise ValueError("Screening evidence changed")
        offset = end
    if offset != r.get("offset", 0):
        raise ValueError("Inconsistent comparison history")


def required_run(e, t, observed):
    requirement = t["evaluation"]
    mode = requirement["mode"]
    missing = dict(
        passed=False,
        summary=f"Run a {mode} experiment this revision with a final numeric evaluation.",
    )
    latest = next((x for x in reversed(observed) if x["tool"] == "metrics"), None)
    if not latest:
        return missing
    run = e.experiments.records.get(latest.get("id"))
    if (
        not run
        or run["task"] != t["id"]
        or run["state"] != "COMPLETED"
        or run.get("exit") != 0
        or not run["metrics"]
    ):
        return missing
    cfg = run["config"]
    value = run["metrics"][-1].get("evaluation")
    if (
        cfg["mode"] != mode
        or type(value) not in (int, float)
        or not -1e308 <= value <= 1e308
    ):
        return missing
    if mode == "grid":
        try:
            result = inspect_run(
                e.s.folder(t),
                run,
                "grid",
                cfg["seed"],
                cfg["alpha"],
                cfg["episodes"],
                trainer_hash(),
            )
            if value != result["final"]["score"]:
                return missing
        except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError):
            return dict(
                passed=False,
                summary="GridWorld replay failed. Inspect the saved policies and rerun.",
            )
    floor = requirement.get("minimum")
    passed = floor is None or value >= floor
    method = "Independent replay" if mode == "grid" else "Process-reported metric"
    return dict(
        passed=passed,
        run=run["id"],
        evaluation=value,
        minimum=floor,
        summary=f"{method} · {value}"
        + (f" · required minimum {floor}" if floor is not None else ""),
    )
