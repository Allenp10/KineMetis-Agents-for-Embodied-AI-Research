"""One study that the controller runs by itself, from an agreed plan to a saved finding.

A study type supplies five things: the settings it allows, the jobs to run, a verifier, an
outcome and a report. This file supplies the rest. The agents agree on a plan, the controller
runs one job at a time, and both agents review the result after the controller recomputes it.

Only one kind of uncertain work continues without the operator: training that was interrupted,
from a checkpoint whose hash this controller recorded. Everything else waits.
"""

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from . import benchmarks, memory, negotiation, process, research
from .lifecycle import STOP
from .messages import Strict
from .store import uid
from .verification import digest

RESUMES = 3  # automatic resumes of one job before the operator is asked
GPU_FREE = 4608  # MiB that a GPU job needs
SPARE = 60  # seconds of GPU time below which no job is started
PATIENCE = 1800  # seconds allowed for a job that does not use the GPU
MEMORY = 8192  # MiB, for systems where the job is a direct child process


@dataclass(frozen=True)
class Contract:
    settings: type[Strict]  # everything the operator may choose
    choices: Callable  # settings -> the values that agents may still give each of them
    jobs: Callable  # settings -> jobs in order, with an estimated time for each
    about: Callable  # settings -> words that the dashboard shows for them
    prepare: Callable  # (e, t) -> fix the code that the jobs will run
    start: Callable  # (e, t, job, file name) -> command and contents of the job file
    verify: Callable  # (e, t) -> measurements, or ValueError if anything differs
    outcome: Callable  # (t, measurements) -> one sentence
    report: Callable  # t -> Markdown
    script: Callable  # (t, message type, data) -> reply of the scripted agents
    source: Callable  # hash of the checking code
    # (e, t, measurements) -> further jobs that the result calls for. Anything it writes must be
    # its last step, because the next log entry commits it together with the jobs.
    more: Callable = lambda *_: []


Changes = dict[str, int | Annotated[str, Field(max_length=20)]]


class Proposal(Strict):
    """Propose the study within the operator's settings. State what it tests. Use changes only for the settings left to you, with the values listed in choices."""

    summary: str = Field(min_length=1, max_length=800)
    hypothesis: str = Field(min_length=1, max_length=500)
    changes: Changes = Field(default_factory=dict, max_length=4)


class Question(Strict):
    """Challenge the plan before anything runs. Ask about its cost or about what would refute it."""

    concern: Literal["cost", "refutation"]
    summary: str = Field(min_length=1, max_length=700)


class Answer(Strict):
    """Answer the question. Defend the plan, amend it through changes, or hand it to the operator."""

    position: Literal["defend", "amend", "escalate"]
    changes: Changes = Field(default_factory=dict, max_length=4)
    summary: str = Field(min_length=1, max_length=700)


class Approval(Strict):
    """Approve the plan as amended or hand it to the operator. Approval cannot change a limit."""

    decision: Literal["approve", "escalate"]
    summary: str = Field(min_length=1, max_length=700)


class Verdict(Strict):
    """Review the analysis against the measured evidence. Negative and tied results are valid."""

    summary: str = Field(min_length=1, max_length=800)
    decision: Literal["accept", "escalate"]
    next_experiment: str = Field(min_length=1, max_length=500)


PLAN = {
    "Propose": ("worker", Proposal, "proposal", "Question"),
    "Question": ("supervisor", Question, "question", "Answer"),
    "Answer": ("worker", Answer, "answer", "Approve"),
    "Approve": ("supervisor", Approval, "approval", "Run"),
}
REVIEW = {
    "Analyze": ("worker", research.Analysis, "analysis", "Challenge"),
    "Review": ("supervisor", Verdict, "assessment", "Publish"),
}

Count = Annotated[int, Field(ge=0, le=10_000_000)]
Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, Field(pattern=r"^(test/)?[a-z0-9][a-z0-9.-]{0,60}$")]
Fact = Annotated[str, Field(pattern=r"^[\w.+-]{1,40}$")] | Count
# Why a job ended early. Some can be put right and tried again. The rest block the finding.
WAIT = {
    "memory": "the computer or the GPU ran out of memory. Close other programs, then resume.",
    "hot": "the GPU stayed too hot. Let it cool, then resume.",
    "busy": "another job still holds the files or the GPU. Wait a moment, then resume.",
    "unprepared": "one of the encoders has not been run on these recordings yet. Prepare it, then resume.",
    "environment": "the Linux world model environment did not start. Check the setup, then resume.",
    "slow": "it took too long and was stopped. Resume to run it again.",
}
BLOCK = {
    "changed": "a saved file or number did not match its record, so there is no finding. Start a new study.",
    "diverged": "training produced invalid numbers, so there is no finding. Start a new study.",
    "sealed": "these test recordings may not be opened, so there is no finding.",
    "code": "it failed, so there is no finding. The details are in the study log on this computer.",
}


class Progress(Strict):
    step: Count
    steps: Count


class Cooling(Strict):
    gpu_c: Count


class Checkpoint(Strict):
    step: Count
    sha256: Sha


class Done(Strict):
    files: dict[Name, Sha] = Field(max_length=10)
    facts: dict[Name, Fact] = Field(max_length=10)


class Failed(Strict):
    reason: Literal[
        "memory",
        "hot",
        "busy",
        "unprepared",
        "environment",
        "changed",
        "diverged",
        "sealed",
        "code",
    ]


LINES = {
    "km.progress": Progress,
    "km.cooling": Cooling,
    "km.checkpoint": Checkpoint,
    "km.done": Done,
    "km.failed": Failed,
}


class Watch:
    """Reads the lines a job prints. Only numbers, hashes and fixed words get through."""

    def __init__(self, e, t, job):
        self.e, self.t, self.job = e, t, job
        self.done = None
        self.reason = ""

    def __call__(self, text, stream):
        # Any line shows that the job is alive, including its heartbeat.
        self.t["updated"] = time.time()
        if stream != "stdout":
            return
        for line in text.splitlines():
            kind, _, body = line.partition(" ")
            if kind not in LINES:
                continue
            try:
                value = LINES[kind].model_validate_json(body)
            except ValidationError:
                continue
            if kind == "km.progress":
                self.job["progress"] = value.model_dump()
            elif kind == "km.cooling":
                self.job["progress"] = (self.job["progress"] or {}) | value.model_dump()
            elif kind == "km.checkpoint":
                self.job["checkpoint"] = value.model_dump()
                self.e.s.log(
                    self.t,
                    "system",
                    "checkpoint",
                    f"{self.job['label']} · step {value.step}",
                    job=self.job["id"],
                    sha256=value.sha256,
                )
            elif kind == "km.done":
                self.done = value
            else:
                self.reason = value.reason


def minutes(jobs):
    """Estimated GPU minutes."""
    return round(sum(j["estimate"] for j in jobs if j["gpu"]) / 60)


def queued(job):
    return job | dict(
        status="queued",
        attempts=0,
        resumes=0,
        checkpoint=None,
        progress=None,
        seconds=0,
        orders={},
    )


def begin(contract, settings):
    """The part of a task record that every planned study starts with."""
    chosen = settings.model_dump()
    return dict(
        config=chosen | {"negotiate": True, "configured": False},
        requested=chosen,
        choices={k: shown(v) for k, v in contract.choices(chosen).items()},
        estimate=minutes(contract.jobs(chosen)),
        about=contract.about(chosen),
        granted=chosen["gpu_minutes"] * 60,
        plan={},
        jobs=[],
        runs=[],
        waiting="",
        phase="Propose",
    )


def shown(values):
    """Allowed values, in a form that fits in a record."""
    if isinstance(values, range):
        return {"from": values[0], "to": values[-1]}
    return list(values)


def amend(r, contract, changes):
    """Apply an agent's changes. Only settings left to the agents may change, within limits."""
    allowed = contract.choices(r["requested"])
    if any(k not in allowed or v not in allowed[k] for k, v in changes.items()):
        raise ValueError("Outside the operator's limits")
    chosen = {k: r["config"][k] for k in r["requested"]} | changes
    chosen = contract.settings.model_validate(chosen).model_dump()
    r["config"] |= chosen
    r["estimate"] = minutes(contract.jobs(chosen))
    r["about"] = contract.about(chosen)


async def plan(e, t, contract):
    """Engineer proposes, supervisor questions, engineer answers, supervisor approves."""
    r = t["research"]
    role, kind, field, following = PLAN[r["phase"]]
    said = await research.message(e, t, kind, role, contract.script)
    try:
        changes = said.get("changes", {})
        if changes and said.get("position", "amend") != "amend":
            raise ValueError("Changes without an amendment")
        amend(r, contract, changes)
    except ValueError:
        return research.stop(
            e, t, "An agent asked for settings outside your limits. Nothing ran."
        )
    r["plan"][field] = said
    if "escalate" in (said.get("position"), said.get("decision")):
        return research.stop(
            e,
            t,
            "The agents did not agree on a plan. Nothing ran. Read their reasons, then start a new study.",
        )
    if field != "approval":
        r["phase"] = following
        return e.move(t, "PLANNING", role)
    # The supervisor's approval is not enough. The plan must also fit the operator's limit.
    limit = r["config"]["gpu_minutes"]
    if r["estimate"] > limit:
        return research.stop(
            e,
            t,
            f"The plan needs about {r['estimate']} GPU minutes and the limit is {limit}. Nothing ran.",
        )
    contract.prepare(e, t)
    r["jobs"] = [queued(job) for job in contract.jobs(r["config"])]
    r["phase"] = following
    agreed = {k: r[k] for k in ("config", "plan", "code")}
    e.s.log(
        t,
        "system",
        "plan",
        "Plan agreed",
        config=r["config"],
        code=r["code"],
        sha256=digest(json.dumps(agreed, sort_keys=True).encode()),
    )
    e.move(t, "RUNNING", role)


def pause(e, t, reason):
    t.update(active=False, call=None, resume="RUNNING", gate=reason)
    e.move(t, "PAUSED")


def recover(t):
    """After a restart, leave a running study to its own rules. True if it was one."""
    r = t.get("research") or {}
    if t["state"] != "RUNNING" or r.get("phase") != "Run" or not r.get("jobs"):
        return False
    for job in r["jobs"]:
        if job["status"] == "running":
            job["status"] = "interrupted"
    t.update(active=False, call=None)
    return True


async def work(e, t, contract):
    """Start the next job if it may run now. One job per call."""
    r = t["research"]
    if t.get("pause"):
        return
    job = next((j for j in r["jobs"] if j["status"] != "done"), None)
    if not job:
        r["phase"] = "Verify"
        return e.move(t, "RUNNING")
    stopped = job["status"] == "interrupted"
    if stopped and (not job["checkpoint"] or job["resumes"] >= RESUMES):
        job["status"] = "waiting"
        then = "continue from its checkpoint" if job["checkpoint"] else "run it again"
        return pause(
            e, t, f"{job['label']} stopped before it finished. Resume to {then}."
        )
    limit = PATIENCE
    if job["gpu"]:
        if r.pop("spent", False):
            # Only the operator's Resume leads back here after the limit was reached.
            r["granted"] += r["config"]["gpu_minutes"] * 60
        limit = r["granted"] - (e.meter.summary(t["id"])["gpu_seconds"] or 0)
        if limit < SPARE:
            return spent(e, t)
        if reason := benchmarks.gpu_reason(e, GPU_FREE):
            t["updated"] = time.time()
            if r["waiting"] != reason:
                r["waiting"] = reason
                e.s.log(t, "system", "capacity", reason)
            return
    job["resumes"] = job["resumes"] + 1 if stopped else 0
    await launch(e, t, contract, job, limit)


def spent(e, t):
    r = t["research"]
    r["spent"] = True
    limit = r["config"]["gpu_minutes"]
    pause(
        e,
        t,
        f"The limit of {limit} GPU minutes is used up. Resume to allow {limit} more, or cancel.",
    )


async def launch(e, t, contract, job, limit):
    r = t["research"]
    folder = e.s.folder(t) / "jobs"
    folder.mkdir(exist_ok=True)
    job["attempts"] += 1
    while (path := folder / f"{job['id']}-{job['attempts']}.json").exists():
        # Written just before a crash, so it was never started. Keep it and use the next number.
        job["attempts"] += 1
    argv, order = contract.start(e, t, job, path.name)
    raw = json.dumps(order, indent=1).encode()
    with path.open("xb") as f:
        f.write(raw)
    job["orders"][path.name] = digest(raw)
    began = time.time()
    job.update(status="running", started=began, progress=None)
    r["waiting"] = ""
    t.update(active=True, call=uid())
    # The intent is on disk and in the journal before the job exists.
    e.s.log(
        t,
        "system",
        "intent",
        job["label"],
        job=job["id"],
        attempt=job["attempts"],
        sha256=digest(raw),
        checkpoint=job["checkpoint"],
    )
    watch = Watch(e, t, job)
    try:
        with e.meter.track(t, job["stage"], job["id"], gpu=job["gpu"]) as span:
            reason = await execute(e, t, argv, watch, job, limit)
            if reason:
                span.outcome = "interrupted" if reason == "interrupted" else "failed"
    except asyncio.CancelledError:
        t.update(active=False, call=None)
        job.update(progress=None, seconds=job["seconds"] + time.time() - began)
        if t["state"] == "CANCELLED":
            job["status"] = "cancelled"
        elif t.get("pause"):
            job["status"] = "waiting"
            then = (
                "continues from the last checkpoint"
                if job["checkpoint"]
                else "starts this job again"
            )
            t.update(resume="RUNNING", pause=False, gate=f"Paused. Resume {then}.")
            e.move(t, "PAUSED", "human")
        else:
            # The controller is closing. The next start decides what may continue.
            job["status"] = "interrupted"
            e.s.log(t, "system", "interrupted", job["label"], job=job["id"])
        raise
    t.update(active=False, call=None)
    job.update(progress=None, seconds=job["seconds"] + time.time() - began)
    if t["state"] == "CANCELLED":
        return
    if not reason:
        job.update(status="done", files=watch.done.files, facts=watch.done.facts)
        r["runs"].append(dict(id=job["id"], files=job["files"]))
    elif reason == "interrupted":
        job["status"] = "interrupted"
    else:
        job["status"] = "failed" if reason in BLOCK else "waiting"
    e.s.log(
        t,
        "system",
        "job",
        f"{job['label']} {'finished' if not reason else 'stopped'}",
        job=job["id"],
        status="failed" if reason else "ok",
        reason=reason or None,
        files=job.get("files"),
        duration=time.time() - began,
    )
    if reason == "limit":
        spent(e, t)
    elif reason in BLOCK:
        research.stop(e, t, f"{job['label']}: {BLOCK[reason]}")
    elif reason in WAIT:
        pause(e, t, f"{job['label']}: {WAIT[reason]}")


async def execute(e, t, argv, watch, job, limit):
    """Run the job and return why it did not finish, or nothing."""
    try:
        result = await process.run(
            e,
            t,
            argv,
            emit=watch,
            internal=True,
            timeout=limit,
            quiet=True,
            memory=MEMORY,
        )
    except TimeoutError:
        return "limit" if job["gpu"] else "slow"
    except MemoryError:
        return "memory"
    except OSError:
        return "environment"
    except RuntimeError:
        return "code"
    if watch.reason:
        return watch.reason
    if not watch.done and result["exit"]:
        return "interrupted"
    if result["exit"] or not watch.done or set(watch.done.files) != set(job["outputs"]):
        return "code"


async def tick(e, t, contract):
    r = t["research"]
    phase = r["phase"]
    if phase in PLAN:
        return await plan(e, t, contract)
    if phase == "Run":
        return await work(e, t, contract)
    if phase == "Verify":
        # Recorded here because this is the code that produces the numbers below.
        r["verifier"] = contract.source()
    elif r["verifier"] != contract.source():
        return research.stop(e, t, "The checking code changed. Start again.")
    if phase in ("Verify", "Publish"):
        return await check(e, t, contract)
    if phase in negotiation.PHASES:
        role, kind = negotiation.PHASES[phase]
        result = await research.message(e, t, kind, role, contract.script)
        try:
            return negotiation.record(e, t, phase, result)
        except (ValueError, KeyError, IndexError, TypeError):
            return research.stop(
                e,
                t,
                "A statement does not match the active seed or turn. Inspect the recorded evidence.",
            )
    role, kind, field, following = REVIEW[phase]
    r[field] = await research.message(e, t, kind, role, contract.script)
    if r[field].get("decision") == "escalate":
        return research.stop(
            e, t, "Supervisor requested review. Inspect the evidence and assessment."
        )
    r["phase"] = following
    e.move(t, "WAITING_FOR_REVIEW", role)


async def check(e, t, contract):
    """Recompute the result before the agents see it, and again before it is published."""
    r = t["research"]
    try:
        v = await asyncio.to_thread(contract.verify, e, t)
        if r["phase"] == "Publish":
            if v != r["verified"]:
                raise ValueError
            negotiation.verify(e, t)
    except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError):
        return research.stop(
            e,
            t,
            "The recheck did not match the saved result, so nothing was published. Inspect the forecasts, then start again.",
        )
    if t["state"] in STOP:
        return
    said = contract.outcome(t, v)
    if r["phase"] == "Verify":
        more = [queued(job) for job in contract.more(e, t, v)]
        r.update(verified=v, phase="Run" if more else "Analyze")
        if more:
            r["jobs"] += more
        e.s.log(t, "system", "verified", said, more=[job["id"] for job in more])
        return e.move(t, "RUNNING")
    r["finding"] = said
    t["report"] = contract.report(t)
    # Made-up results are labelled and never become shared knowledge. A campaign speaks for its
    # studies, because one try says little.
    if not v["synthetic"] and not r.get("campaign"):
        memory.save(
            e.s,
            t,
            f"{t['objective']} {r['finding']}",
            "shared",
            t["id"],
            key=t["id"],
        )
    r["phase"] = "Complete"
    e.move(t, "COMPLETED")
