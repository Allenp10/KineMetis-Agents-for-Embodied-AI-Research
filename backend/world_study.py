"""The world model study: does training on the robot's real actions beat shuffled ones?

Supplies the parts that `study` needs. The jobs check the data, train both models for three
seeds, score them, recheck every error with separate code and write the forecasts. They run one
at a time in the Linux environment, from a copy of the code made when the plan was approved.
The measurements are then recomputed here from the saved paths.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from worldmodel import code_digest, sources
from worldmodel.datasets import DATASETS

from . import benchmarks, study, world, world_review
from .lifecycle import DONE
from .messages import Objective, Strict
from .verification import digest

STUDY = "world_study"
ARMS = {"real": "real actions", "shuffled": "shuffled actions"}


class Settings(Strict):
    data: Literal["table_center", "practice", "practice_random"]
    seeds: list[int] = Field(min_length=3, max_length=3)
    updates: int = Field(ge=100, le=4000)
    gpu_minutes: int = Field(ge=0, le=720)

    @model_validator(mode="after")
    def sensible(self):
        if len(set(self.seeds)) != 3 or any(not 0 <= s <= 9999 for s in self.seeds):
            raise ValueError("Use three different seeds from 0 to 9999.")
        gpu = DATASETS[self.data].device == "cuda"
        if gpu and self.gpu_minutes < 10:
            raise ValueError("Set a GPU limit of at least 10 minutes.")
        if not gpu and self.gpu_minutes:
            raise ValueError("Practice data does not use the GPU.")
        return self


class Request(Strict):
    """What the operator asks for. Approval of GPU time is part of each request."""

    data: Literal["table_center", "practice", "practice_random"] = "table_center"
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2], max_length=3)
    updates: int | None = None
    gpu_minutes: int = 0
    allow_gpu: bool = False

    def settings(self):
        chosen = self.model_dump(exclude={"allow_gpu"})
        chosen["updates"] = self.updates or DATASETS[self.data].updates
        try:
            return Settings.model_validate(chosen)
        except ValidationError as problem:
            first = problem.errors()[0]
            where = " ".join(str(p) for p in first["loc"])
            text = first["msg"].removeprefix("Value error, ")
            raise ValueError(f"{where}: {text}" if where else text) from None


def jobs(config):
    """Every job in order. Files named here are the only ones a job may report."""
    about = DATASETS[config["data"]]
    gpu = about.device == "cuda"
    scoring = about.seconds_per_scoring

    def job(id, stage, label, outputs, uses_gpu=False, estimate=5, **more):
        return dict(
            id=id,
            stage=stage,
            label=label,
            outputs=outputs,
            gpu=uses_gpu and gpu,
            estimate=round(estimate),
            **more,
        )

    made = [job("check", "check", "Check the recordings", ["manifest.json"])]
    for seed in config["seeds"]:
        for arm, text in ARMS.items():
            made.append(
                job(
                    f"train-{arm}-{seed}",
                    "train",
                    f"Train on {text}, seed {seed}",
                    [f"{arm}-{seed}.pt"],
                    True,
                    config["updates"] * about.seconds_per_update,
                    arm=arm,
                    seed=seed,
                )
            )
        made.append(
            job(
                f"forecast-{seed}",
                "forecast",
                f"Score both models, seed {seed}",
                [f"forecasts-{seed}.npz", f"forecasts-{seed}.json"],
                True,
                scoring,
                seed=seed,
            )
        )
    return [
        *made,
        job("score", "score", "Combine the three seeds", ["seeds.json"]),
        job(
            "recheck",
            "recheck",
            "Recheck every error with separate code",
            ["seeds.json", "seeds-checked.json"],
            estimate=scoring / 2,
        ),
        job(
            "export",
            "export",
            "Write the forecasts",
            ["forecasts-manifest.json"],
            True,
            scoring,
        ),
    ]


def seconds(config):
    """Estimated time as a fixed part and a part that grows with every training update.

    Counts GPU jobs, or all jobs if the data does not use the GPU.
    """
    about = DATASETS[config["data"]]
    counted = [j for j in jobs(config) if j["gpu"] or about.device != "cuda"]
    each = len(config["seeds"]) * len(ARMS) * about.seconds_per_update
    return sum(j["estimate"] for j in counted) - each * config["updates"], each


def files(r):
    """Every recorded output of the finished jobs."""
    return {name: sha for run in r["runs"] for name, sha in run["files"].items()}


def prepare(e, t):
    """Copy the research code into the task, so later edits cannot change a running study."""
    target = e.s.folder(t) / "code" / "worldmodel"
    shutil.rmtree(target.parent, ignore_errors=True)
    target.mkdir(parents=True)
    for path in sources():
        (target / path.name).write_bytes(path.read_bytes())
    t["research"]["code"] = code_digest(target)


def start(e, t, job, name):
    """The command for one job, and everything the job is told."""
    r = t["research"]
    root = e.s.folder(t)
    made = files(r)
    order = dict(
        study=t["id"],
        stage=job["stage"],
        data=r["config"]["data"],
        seeds=r["config"]["seeds"],
        updates=r["config"]["updates"],
        arm=job.get("arm"),
        seed=job.get("seed"),
        code=r["code"],
        manifest=made.pop("manifest.json", None),
        inputs=made,
        resume=job["checkpoint"],
    )
    runner = root / "code/worldmodel/run.sh"
    base = os.getenv("KINEMETIS_WM")
    if os.name != "nt":
        base = base or str(Path.home() / "kinemetis-wm")
    argv = [
        "/usr/bin/env",
        *([f"KINEMETIS_WM={base}"] if base else []),
        "/bin/sh",
        benchmarks.wsl_path(runner) if os.name == "nt" else str(runner),
        "worldmodel.job",
        f"jobs/{name}",
    ]
    return benchmarks.linux(root, argv), order


def verify(e, t):
    """Recompute the result and tie it to what the jobs recorded."""
    r = t["research"]
    root = e.s.folder(t)
    made = files(r)
    place = root / "forecasts"
    v = world_review.measure(place)
    export, _ = world.read(place)
    about = DATASETS[r["config"]["data"]]
    saved = {n: (root / n).read_bytes() for n in ("seeds.json", "seeds-checked.json")}
    orders = [
        digest((root / "jobs" / name).read_bytes()) == sha
        for job in r["jobs"]
        for name, sha in job["orders"].items()
    ]
    if not (
        all(job["status"] == "done" for job in r["jobs"])
        and all(orders)
        and code_digest(root / "code/worldmodel") == r["code"]
        and v["manifest"] == made["forecasts-manifest.json"]
        and all(digest(raw) == made[name] for name, raw in saved.items())
        and json.loads(saved["seeds-checked.json"])["seeds_sha256"]
        == export.hashes["results"]
        == made["seeds.json"]
        and export.seeds == r["config"]["seeds"]
        and export.synthetic == about.synthetic
        and all(
            export.hashes[f"{arm}-{seed}"] == made[f"{arm}-{seed}.pt"]
            for arm in ARMS
            for seed in export.seeds
        )
    ):
        raise ValueError("The result does not match the recorded jobs.")
    return v


def scripted(t, kind, data):
    """Fixed rules for the plan. The review of the result uses the same rules as before."""
    r = t["research"]
    config = r["config"]
    about = DATASETS[config["data"]]
    limit, need = config["gpu_minutes"], r["estimate"]
    if kind is study.Proposal:
        return kind(
            summary=f"Train two small world models for each of three seeds on “{about.label}”, {config['updates']:,} updates each. One learns from the robot's real actions and one from shuffled actions. Everything else is the same.",
            hypothesis=f"The model trained on real actions predicts the moving bowl more accurately, {world_review.MAIN} steps ahead, in every seed.",
        )
    if kind is study.Question:
        if need > limit:
            return kind(
                concern="cost",
                summary=f"Six models with {config['updates']:,} updates need about {need} GPU minutes. The limit is {limit}. What can be cut without making the comparison unfair?",
            )
        return kind(
            concern="refutation",
            summary="Which result would show that the idea is wrong?",
        )
    if kind is study.Answer:
        if r["plan"]["question"]["concern"] == "cost":
            fixed, each = seconds(config)
            fits = int((0.9 * limit * 60 - fixed) / each) // 50 * 50
            if fits < 100:
                return kind(
                    position="escalate",
                    summary=f"Even the shortest useful training does not fit into {limit} GPU minutes.",
                )
            return kind(
                position="amend",
                changes={"updates": fits},
                summary=f"I cut every model to {fits:,} updates. Both versions lose the same amount, so the comparison stays fair. Shorter training may leave both models weaker.",
            )
        return kind(
            position="defend",
            summary="The study reports no improvement if any seed favors the shuffled model, or if the 95% range of the average lead includes zero. Both rules are fixed before training.",
        )
    if kind is study.Approval:
        if need > limit:
            return kind(
                decision="escalate",
                summary=f"The plan still needs about {need} GPU minutes and the limit is {limit}.",
            )
        return kind(
            decision="approve",
            summary="Both versions are treated the same and the rule for success is fixed in advance. Run it.",
        )
    return world_review.scripted(t, kind, data)


def report(t):
    r = t["research"]
    plan, config = r["plan"], r["config"]
    facts = r["jobs"][0]["facts"]
    total = sum(job["seconds"] for job in r["jobs"]) / 60
    seeds = ", ".join(str(s) for s in config["seeds"])
    rows = [
        f"| {job['label']} | {job['seconds'] / 60:.1f} min | {job['attempts']} |"
        for job in r["jobs"]
    ]
    return world_review.report(
        t,
        [
            "## Plan",
            f"Engineer · {plan['proposal']['summary']}",
            f"Hypothesis · {plan['proposal']['hypothesis']}",
            f"Supervisor · {plan['question']['summary']}",
            f"Engineer · {plan['answer']['position']} · {plan['answer']['summary']}",
            f"Supervisor · {plan['approval']['decision']} · {plan['approval']['summary']}",
            "## Jobs",
            "\n".join(["| Job | Time | Attempts |", "|---|---|---|", *rows]),
            f"{total:.0f} minutes in total. Seeds {seeds}. {config['updates']:,} updates per model. "
            f"{facts['training']} training and {facts['validation']} validation recordings. "
            f"Python {facts['python']} · PyTorch {facts['torch']} · research code SHA-256 {r['code']}",
        ],
    )


CONTRACT = study.Contract(
    settings=Settings,
    choices=("updates",),
    jobs=jobs,
    prepare=prepare,
    start=lambda *a: start(*a),
    verify=lambda *a: verify(*a),
    outcome=world_review.finding,
    report=report,
    script=lambda *a: scripted(*a),
    source=world_review.source,
)


async def tick(e, t):
    await study.tick(e, t, CONTRACT)


def available():
    return os.name != "nt" or bool(shutil.which("wsl.exe"))


def options():
    """The choices on the dashboard, with what it needs to show the plan's own estimate."""
    made = []
    for key, about in DATASETS.items():
        config = dict(data=key, seeds=[0, 1, 2], updates=about.updates)
        fixed, each = seconds(config)
        made.append(
            dict(
                id=key,
                label=about.label,
                synthetic=about.synthetic,
                gpu=about.device == "cuda",
                updates=about.updates,
                fixed_seconds=round(fixed),
                seconds_per_update=each,
            )
        )
    return made


def allowed(e, request):
    """The settings of a request that may start now. Raises ValueError with the reason if not."""
    settings = request.settings()
    if DATASETS[settings.data].device == "cuda" and not request.allow_gpu:
        raise ValueError("Approve the GPU time for this study first.")
    if not available():
        raise ValueError("Studies need Ubuntu in WSL.")
    if any(
        t.get("research", {}).get("study") == STUDY
        and t["state"] not in DONE | {"WAITING_FOR_HUMAN"}
        for t in e.s.tasks.values()
    ):
        raise ValueError("A study is already open. Finish or cancel it first.")
    return settings


def create(e, request):
    """Queue one study. Everything after this happens without another command."""
    settings = allowed(e, request)
    about = DATASETS[settings.data]
    method = world_review.METHOD
    if about.synthetic:
        method = method.replace("V-JEPA 2 features", "made-up features")
    return e.create(
        Objective(
            objective=("Practice. " if about.synthetic else "")
            + "Does training on the robot's real actions help a world model predict the bowl?",
            demo="training",
            dollars=0,
        ),
        research=dict(
            study=STUDY,
            method=method,
            team={},
            **study.begin(CONTRACT, settings),
        ),
    )


def place(e, key):
    """Folder with the forecasts of a finished study. Raises KeyError for anything else."""
    t = e.s.tasks[key]
    if t.get("research", {}).get("study") != STUDY or t["state"] != "COMPLETED":
        raise KeyError(key)
    return e.s.folder(t) / "forecasts"


def bundle_files(e, t):
    """Everything needed to check the study, after repeating every check."""
    if verify(e, t) != t["research"]["verified"]:
        raise ValueError("Measurements changed")
    root = e.s.folder(t)
    made = world_review.bundle_files(e, t, root / "forecasts")
    for path in (
        root / "seeds.json",
        root / "seeds-checked.json",
        *sorted((root / "jobs").glob("*.json")),
        *sorted((root / "code/worldmodel").iterdir()),
    ):
        made[path.relative_to(root).as_posix()] = path.read_bytes()
    return made
