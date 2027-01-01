"""Controller-owned queue for fixed simulation recipes. No model or arbitrary argv."""

import time
from statistics import mean, pstdev

from pydantic import Field, model_validator

from . import runtime
from .experiments import Spec
from .messages import Objective, Strict
from .store import clean, uid


class Study(Strict):
    config: Spec
    seeds: list[int] = Field(min_length=2, max_length=12)

    @model_validator(mode="after")
    def valid(self):
        if (
            len(set(self.seeds)) != len(self.seeds)
            or min(self.seeds) < 0
            or max(self.seeds) > 2**32 - 2000
        ):
            raise ValueError("Use distinct non-negative seeds")
        return self


def check(spec):
    if spec.mode not in ("grid", "cartpole") or spec.argv:
        raise ValueError("Only fixed simulations can be queued")
    if spec.mode == "cartpole" and (
        not runtime.rl_available() or spec.seed > 2**32 - 2000
    ):
        raise ValueError("CartPole environment unavailable or invalid seed")


def enqueue(e, spec, study=None):
    check(spec)
    if spec.mode == "cartpole":
        spec = spec.model_copy(
            update={
                "dataset": "CartPole-v1",
                "episodes": spec.rounds * 2048,
                "alpha": 0.0003,
                "delay": 0,
            }
        )
    key = uid()
    t = e.create(
        Objective(
            objective=f"Simulation · {spec.name} · seed {spec.seed}", demo="training"
        ),
        standalone=True,
    )
    t.update(experiment=key, study=study)
    r = clean(
        dict(
            id=key,
            task=t["id"],
            agent="human",
            study=study,
            config=spec.model_dump(),
            state="QUEUED",
            start=time.time(),
            metrics=[],
            checkpoints=[],
            source=None,
            log="",
            gpu=None,
        )
    )
    e.experiments.records[key] = r
    e.s.put("experiment", r)
    e.move(t, "QUEUED", "human")
    return key


def create(e, body):
    check(body.config)
    key = uid()
    jobs = [
        enqueue(e, body.config.model_copy(update={"seed": seed}), key)
        for seed in body.seeds
    ]
    e.s.log(
        None,
        "human",
        "study",
        "Seed study queued",
        correlation=key,
        seeds=body.seeds,
        experiments=jobs,
    )
    return {"id": key, "experiments": jobs}


def dispatch(e):
    queue = sorted(
        (r for r in e.experiments.records.values() if r["state"] == "QUEUED"),
        key=lambda r: r["start"],
    )
    for r in queue:
        if len(e.experiments.jobs) >= e.config["concurrency"]:
            break
        t = e.s.tasks[r["task"]]
        if t["state"] == "CANCELLED":
            e.experiments.cancel(r["id"])
            continue
        if t["state"] != "QUEUED":
            continue
        try:
            spec = Spec.model_validate(r["config"])
            check(spec)
            # Commit intent before touching the workspace. Only undispatched QUEUED jobs are safe to resume.
            t.update(active=True, call=r["id"])
            e.move(t, "WAITING_FOR_TOOL")
            e.experiments.start(t, spec, key=r["id"])
            t.update(active=False, call=None)
            e.s.log(t, "system", "dispatched", spec.name, correlation=r["id"])
        except Exception as exc:
            t.update(active=False, error=type(exc).__name__)
            r.update(state="FAILED", end=time.time(), error=t["error"])
            e.experiments.save(t, r, "Simulation launch failed")
            e.move(t, "FAILED")


def summaries(e):
    groups = {}
    for r in e.experiments.records.values():
        if r.get("study"):
            groups.setdefault(r["study"], []).append(r)
    out = []
    for key, jobs in groups.items():
        ordered = sorted(jobs, key=lambda x: x["config"]["seed"])
        rows = []
        for r in ordered:
            last = r["metrics"][-1] if r["metrics"] else {}
            best = max(
                (
                    m["evaluation"]
                    for m in r["metrics"]
                    if m.get("checkpoint") and type(m.get("evaluation")) in (float, int)
                ),
                default=None,
            )
            rows.append(
                dict(
                    id=r["id"],
                    seed=r["config"]["seed"],
                    state=r["state"],
                    evaluation=last.get("evaluation"),
                    best=best,
                    holdout=r.get("holdout"),
                    success=last.get("success"),
                )
            )
        scored = [
            r
            for r in rows
            if r["state"] == "COMPLETED" and isinstance(r["evaluation"], (float, int))
        ]
        values = [r["evaluation"] for r in scored]
        winners = [r["best"] for r in scored if r["best"] is not None]
        paired = [r["holdout"]["delta"] for r in scored if r["holdout"]]
        out.append(
            dict(
                id=key,
                name=jobs[0]["config"]["name"],
                mode=jobs[0]["config"]["mode"],
                start=min(r["start"] for r in jobs),
                runs=rows,
                scored=len(values),
                mean=mean(values) if values else None,
                stdev=pstdev(values) if values else None,
                best_mean=mean(winners) if winners else None,
                holdout=dict(count=len(paired), mean=mean(paired), stdev=pstdev(paired))
                if paired
                else None,
                successes=sum(bool(r["success"]) for r in scored),
            )
        )
    return sorted(out, key=lambda r: r["start"], reverse=True)
