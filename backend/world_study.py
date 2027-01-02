"""The world model study: does one version of a model predict better than another?

The versions differ in exactly one setting: real against shuffled actions, or two encoders, two
histories, two training lengths or two amounts of data. Supplies the parts that `study` needs.
The jobs check the data, make a position reader for each encoder, train both versions for three
seeds, score them, recheck every error with separate code and write the forecasts. They run one
at a time in the Linux environment, from a copy of the code made when the plan was approved.
The measurements are then recomputed here from the saved paths.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from worldmodel import code_digest, sources
from worldmodel.datasets import DATASETS, ENCODERS, describe

from . import benchmarks, study, world, world_review
from .lifecycle import DONE
from .messages import Objective, Strict
from .verification import digest

STUDY = "world_study"
ARMS = world_review.ARMS
Data = Literal["table_center", "practice", "practice_random"]
Setting = Literal["encoder", "history", "updates", "recordings"]
SHARED = ("encoder", "history", "updates", "recordings")
Value = int | Annotated[str, Field(max_length=20)]
NAMES = {
    "encoder": "encoder",
    "history": "number of past frames",
    "updates": "number of updates",
    "recordings": "number of training recordings",
}


class Settings(Strict):
    """One comparison. The baseline has the shared settings, and the candidate changes one."""

    data: Data
    compare: Literal["actions"] | Setting
    candidate: Value | None  # the candidate's value of the compared setting
    encoder: str = Field(max_length=20)
    history: int
    updates: int
    recordings: int
    seeds: list[int] = Field(min_length=3, max_length=3)
    gpu_minutes: int = Field(ge=0, le=720)
    open: list[Setting] = Field(max_length=4)  # left to the agents

    @model_validator(mode="after")
    def sensible(self):
        about = DATASETS[self.data]
        if len(set(self.seeds)) != 3 or any(not 0 <= s <= 9999 for s in self.seeds):
            raise ValueError("Use three different seeds from 0 to 9999.")
        limits = about.limits()
        used = {k: getattr(self, k) for k in SHARED}
        if (self.compare == "actions") != (self.candidate is None):
            raise ValueError("Choose what the new version should use.")
        if self.compare in self.open:
            raise ValueError("The agents cannot change what you compare.")
        pairs = list(used.items())
        if self.candidate is not None:
            pairs.append((self.compare, self.candidate))
            if self.candidate == used[self.compare]:
                raise ValueError("The two versions are the same.")
        for key, value in pairs:
            if value in limits[key]:
                continue
            allowed = limits[key]
            if isinstance(allowed, range):
                words = f"from {allowed[0]:,} to {allowed[-1]:,}"
            else:
                words = "one of " + ", ".join(ENCODERS[k].label for k in allowed)
            raise ValueError(f"The {NAMES[key]} must be {words}.")
        gpu = about.device == "cuda"
        if gpu and self.gpu_minutes < 10:
            raise ValueError("Set a GPU limit of at least 10 minutes.")
        if not gpu and self.gpu_minutes:
            raise ValueError("Practice data does not use the GPU.")
        return self


class Request(Strict):
    """What the operator asks for. Settings left out are up to the agents, within limits.

    Approval of GPU time is part of each request.
    """

    data: Data = "table_center"
    compare: Literal["actions"] | Setting = "actions"
    candidate: Value | None = None
    encoder: str | None = Field(default=None, max_length=20)
    history: int | None = None
    updates: int | None = None
    recordings: int | None = None
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2], max_length=3)
    gpu_minutes: int = 0
    allow_gpu: bool = False

    def settings(self):
        chosen = self.model_dump(exclude={"allow_gpu"})
        about = DATASETS[self.data]
        usual = {
            "encoder": about.encoders[0],
            "history": about.history,
            "updates": about.updates,
            "recordings": about.training,
        }
        chosen["open"] = [k for k in SHARED if chosen[k] is None and k != self.compare]
        chosen |= {k: v for k, v in usual.items() if chosen[k] is None}
        if self.compare != "encoder" and str(self.candidate).isdecimal():
            chosen["candidate"] = int(self.candidate)
        try:
            return Settings.model_validate(chosen)
        except ValidationError as problem:
            first = problem.errors()[0]
            where = " ".join(str(p) for p in first["loc"])
            text = first["msg"].removeprefix("Value error, ")
            raise ValueError(f"{where}: {text}" if where else text) from None


def choices(settings):
    """What the agents may still decide: every setting left open, and shorter training.

    Shorter training is always theirs, because the operator's GPU limit comes first.
    """
    limits = DATASETS[settings["data"]].limits()
    allowed = {k: limits[k] for k in settings["open"]}
    if settings["compare"] != "updates" and "updates" not in allowed:
        allowed["updates"] = range(limits["updates"][0], settings["updates"] + 1)
    return allowed


def versions(config):
    """Every setting of both versions. They differ in the compared one only."""
    base = {"actions": "real"} | {k: config[k] for k in SHARED}
    if config["compare"] == "actions":
        return {"candidate": base, "baseline": base | {"actions": "shuffled"}}
    return {
        "candidate": base | {config["compare"]: config["candidate"]},
        "baseline": base,
    }


def main(config):
    """Steps ahead for the main measure. Fixed for each comparison before any was scored."""
    return 10 if config["compare"] == "actions" else 25


def first(config):
    """First frame that a model may start from. Both versions start at the same moments."""
    return max(3, *(v["history"] for v in versions(config).values())) - 1


def words(config):
    """Labels and sentence parts for the candidate and the baseline."""
    return [describe(config["compare"], v) for v in versions(config).values()]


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

    both = versions(config)
    made = [job("check", "check", "Check the recordings", ["data.json"])]
    for encoder in dict.fromkeys(v["encoder"] for v in both.values()):
        made.append(
            job(
                f"reader-{encoder}",
                "reader",
                f"Make the position reader for {ENCODERS[encoder].label}",
                [f"reader-{encoder}.pt"],
                True,
                about.seconds_per_reader,
                encoder=encoder,
            )
        )
    joined = "on" if config["compare"] in ("actions", "recordings") else "with"
    for seed in config["seeds"]:
        for (arm, version), (label, _) in zip(both.items(), words(config), strict=True):
            label = label if config["compare"] == "encoder" else label.lower()
            made.append(
                job(
                    f"train-{arm}-{seed}",
                    "train",
                    f"Train {joined} {label}, seed {seed}",
                    [f"{arm}-{seed}.pt"],
                    True,
                    version["updates"] * about.seconds_per_update * load(version),
                    steps=version["updates"],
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
            2 * scoring,
        ),
    ]


def load(version):
    """Training time relative to three past frames. A model reads all of them at once."""
    return version["history"] / 3


def seconds(config):
    """Estimated time as a fixed part and a part that grows with every shared update.

    Counts GPU jobs, or all jobs if the data does not use the GPU.
    """
    about = DATASETS[config["data"]]

    def total(updates):
        made = jobs(config | {"updates": updates})
        return sum(j["estimate"] for j in made if j["gpu"] or about.device != "cuda")

    each = (total(10_000) - total(0)) / 10_000
    return total(0), each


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
        compare=r["config"]["compare"],
        versions=versions(r["config"]),
        first=first(r["config"]),
        main=main(r["config"]),
        arm=job.get("arm"),
        seed=job.get("seed"),
        encoder=job.get("encoder"),
        code=r["code"],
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
    # The first studies only compared actions, and named their models after them.
    old = "compare" not in r["config"]
    named = {k: k for k in ARMS} if not old else {v: k for k, v in world.OLD.items()}
    settings = {
        m.id: m.model_dump(exclude={"id", "label", "words"}) for m in export.models
    }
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
            export.hashes[f"{arm}-{seed}"] == made[f"{named[arm]}-{seed}.pt"]
            for arm in ARMS
            for seed in export.seeds
        )
        and old == (export.format == 1)
        and (
            old
            or (
                settings == versions(r["config"])
                and export.compare == r["config"]["compare"]
                and export.main == main(r["config"])
                and {r.first_start for r in export.recordings} == {first(r["config"])}
            )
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
    (_, new), (_, usual) = words(config)
    if kind is study.Proposal:
        return kind(
            summary=f"Train two small world models for each of three seeds on “{about.label}”: the model {new} and the one {usual}. Everything else is the same: {alike(config)}.",
            hypothesis=f"The model {new} predicts the moving bowl more accurately than the one {usual}, {main(config)} steps ahead, in every seed.",
        )
    if kind is study.Question:
        if need > limit:
            return kind(
                concern="cost",
                summary=f"The six models need about {need} GPU minutes and the limit is {limit}. What can be cut without making the comparison unfair?",
            )
        return kind(
            concern="refutation",
            summary="Which result would show that the idea is wrong?",
        )
    if kind is study.Answer:
        if r["plan"]["question"]["concern"] == "cost":
            fixed, each = seconds(config)
            fits = int((0.9 * limit * 60 - fixed) / each) // 50 * 50 if each else 0
            if config["compare"] == "updates" or fits < 100:
                return kind(
                    position="escalate",
                    summary=f"I cannot fit this comparison into {limit} GPU minutes without changing what you asked for.",
                )
            return kind(
                position="amend",
                changes={"updates": fits},
                summary=f"I cut every model to {fits:,} updates. Both versions lose the same amount, so the comparison stays fair. Shorter training may leave both models weaker.",
            )
        return kind(
            position="defend",
            summary=f"The idea fails if any seed favors the model {usual}, or if the 95% range of the average lead includes zero. Both rules are fixed before training.",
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


def alike(config):
    """The settings that both versions share."""
    parts = {
        "encoder": ENCODERS[config["encoder"]].label,
        "history": f"{config['history']} past frame" + "s" * (config["history"] != 1),
        "updates": f"{config['updates']:,} updates",
        "recordings": f"{config['recordings']} training recordings",
    }
    return ", ".join(v for k, v in parts.items() if k != config["compare"])


def about(config):
    return {"models": [label for label, _ in words(config)], "shared": alike(config)}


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
            f"{total:.0f} minutes in total. Seeds {seeds}. Both versions used {alike(config)}. "
            f"Prepared data: {facts['training']} training and {facts['validation']} validation recordings. "
            f"Python {facts['python']} · PyTorch {facts['torch']} · research code SHA-256 {r['code']}",
        ],
    )


CONTRACT = study.Contract(
    settings=Settings,
    choices=choices,
    jobs=jobs,
    about=about,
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
    """The choices on the dashboard."""
    made = []
    for key, about in DATASETS.items():
        limits = about.limits()
        made.append(
            dict(
                id=key,
                label=about.label,
                synthetic=about.synthetic,
                gpu=about.device == "cuda",
                encoders=[dict(id=k, label=ENCODERS[k].label) for k in about.encoders],
                usual=dict(
                    encoder=about.encoders[0],
                    history=about.history,
                    updates=about.updates,
                    recordings=about.training,
                ),
                limits={k: [v[0], v[-1]] for k, v in limits.items() if k != "encoder"},
            )
        )
    return made


def preview(request):
    """What a request would run, before anything starts. Raises ValueError if it cannot."""
    about = DATASETS[request.data]
    gpu = about.device == "cuda"
    # The form asks for the time first and for the limit after that.
    asked = request.model_copy(update={"gpu_minutes": 720 if gpu else 0})
    config = asked.settings().model_dump()
    fixed, each = seconds(config)
    need = round((fixed + each * config["updates"]) / 60)
    (one, _), (two, _) = words(config)
    return dict(
        question=world_review.question(config["compare"], one, two),
        models=[one, two],
        shared=alike(config),
        open=config["open"],
        main=main(config),
        jobs=len(jobs(config)),
        minutes=need,
        # A hot GPU needs longer breaks than the estimate assumes.
        suggested=min(720, -(-need * 4 // 30) * 10) if gpu else 0,
    )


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
    config = settings.model_dump()
    about = DATASETS[settings.data]
    (one, new), (two, usual) = words(config)
    used = dict.fromkeys(v["encoder"] for v in versions(config).values())
    encoders = " and ".join(ENCODERS[k].label for k in used)
    return e.create(
        Objective(
            objective=("Practice. " if about.synthetic else "")
            + world_review.question(config["compare"], one, two),
            demo="training",
            dollars=0,
        ),
        research=dict(
            study=STUDY,
            method=world_review.method(encoders, new, usual, main(config)),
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
    if not world_review.same(verify(e, t), t["research"]["verified"]):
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
