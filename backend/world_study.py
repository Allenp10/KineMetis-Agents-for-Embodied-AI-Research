"""A world model study from proposal to finding, run by the existing scheduler.

Agents propose, challenge and interpret. The controller freezes the plan, launches fixed jobs,
checks every file, and alone decides what the numbers show.
"""

import asyncio
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field, model_validator

from . import benchmarks, evidence, memory, negotiation, process, remote, tools
from .messages import Objective, Strict
from .research import permit, profiles
from .security import provider_allowed
from .settings import ROOT
from .store import clean, uid

CODE = ROOT / "worldmodel"
ARMS = ("real", "shuffled")
PARTS = ("bowl_moving", "bowl_still", "arm")
HORIZONS = ("1", "5", "10", "25")
COLUMNS = (
    "real_mm",
    "shuffled_mm",
    "wrong_actions_mm",
    "stays_still_mm",
    "reader_on_true_future_mm",
    "difference_mm",
)
STOPPED = 75
MIN_FREE = 4600
MAX_RESTARTS = 5
MEMORY_MB = 12000
LEASE_SECONDS = 5
QUESTION = (
    "Does the world model use the robot's actions to predict where the bowl goes?"
)
METHOD = (
    "Train one model on real actions and one on shuffled actions per seed, with the same "
    "starting weights, batches and updates. Main measure: bowl error at 10 steps over windows "
    "where the bowl moves. Improved means the real-action model is better in every seed and the "
    "95% interval of its average lead, resampling whole recordings, excludes zero. "
    "Lead is shuffled minus real error in mm, so positive favors real actions. "
    "Development recordings only. The test recordings stay sealed."
)


class Request(Strict):
    practice: bool = True
    confirm: bool = False
    seeds: list[int] = Field(
        default_factory=lambda: [0, 1, 2], min_length=3, max_length=3
    )
    updates: int | None = Field(None, ge=20, le=10000)
    minutes: int | None = Field(None, ge=1, le=720)
    configured: bool = False
    dollars: float = Field(0, ge=0, le=1000)
    budget: int = Field(100000, ge=1, le=1000000)

    @model_validator(mode="after")
    def valid(self):
        if len(set(self.seeds)) != 3 or not 0 <= min(self.seeds) <= max(self.seeds) <= (
            2**31 - 1
        ):
            raise ValueError("Use three different seeds")
        if self.updates is None:
            self.updates = 200 if self.practice else 2000
        if self.minutes is None:
            self.minutes = 60 if self.practice else 240
        return self


class Proposal(Strict):
    """Propose the study before anything runs. State a falsifiable hypothesis. Choose updates, the training length, from allowed_updates. Your choice is what runs."""

    summary: str = Field(min_length=1, max_length=800)
    hypothesis: str = Field(min_length=1, max_length=500)
    expected: Literal["Improved", "Declined", "Tied"]
    updates: int = Field(ge=1, strict=True)


class Scrutiny(Strict):
    """Challenge the proposal before any training time is spent. Look for leakage, a missing control or a question the measure cannot answer. Accept, ask for one specific revision, or escalate."""

    summary: str = Field(min_length=1, max_length=800)
    decision: Literal["accept", "revise", "escalate"]


class Reading(Strict):
    """Interpret the checked result. outcome and lead_mm must repeat the measurements. Cite only supplied mm values."""

    summary: str = Field(min_length=1, max_length=900)
    outcome: Literal["Improved", "Declined", "Tied"]
    lead_mm: float
    limitation: str = Field(min_length=1, max_length=500)


class Verdict(Strict):
    """Judge the interpretation after the debate. A negative or unclear result is valid. Cite only supplied mm values."""

    summary: str = Field(min_length=1, max_length=800)
    decision: Literal["accept", "escalate"]
    next_question: str = Field(min_length=1, max_length=500)


TALK = {
    "Propose": ("worker", Proposal),
    "Scrutinize": ("supervisor", Scrutiny),
    "Analyze": ("worker", Reading),
    **negotiation.PHASES,
    "Review": ("supervisor", Verdict),
}


def capabilities():
    python = os.getenv("KINEMETIS_WORLD_PYTHON", "")
    data = os.getenv("KINEMETIS_WORLD_DATA", "")
    ready = PurePosixPath(python).is_absolute()
    real = ready and PurePosixPath(data).is_absolute()
    return dict(
        practice=ready,
        gpu=real and os.getenv("KINEMETIS_ALLOW_WORLD") == "1",
        configured=real,
    )


def file_hash(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def code_hash():
    total = hashlib.sha256()
    for path in sorted(CODE.glob("*.py")):
        total.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return total.hexdigest()


def create(e, spec):
    caps = capabilities()
    if not caps["practice"]:
        raise ValueError("World model environment not configured")
    if not spec.practice and not (caps["gpu"] and spec.confirm):
        raise PermissionError
    permit(e, spec.configured, spec.dollars)
    config = spec.model_dump(exclude={"dollars", "budget", "confirm"})
    # The debate is part of every world model study, whoever starts it.
    config["negotiate"] = True
    return e.create(
        Objective(
            objective=("Practice with made-up data · " if spec.practice else "")
            + QUESTION,
            demo="training",
            budget=spec.budget,
            dollars=spec.dollars,
        ),
        world=dict(
            config=config,
            method=METHOD,
            phase="Propose",
            allowed_updates=[max(20, spec.updates // 4), spec.updates],
            team=profiles(e) if spec.configured else {},
            runs=[],
            jobs=[],
            files={},
            spent=0.0,
            revisions=[],
        ),
    )


def jobs(config):
    steps = [("make", None, None)] if config["practice"] else []
    steps.append(("inspect", None, None))
    for seed in config["seeds"]:
        steps += [("train", arm, seed) for arm in ARMS] + [("forecast", None, seed)]
    steps += [("combine", None, None), ("recheck", None, None)]
    return [
        dict(stage=stage, arm=arm, seed=seed, state="waiting", restarts=0, seconds=0.0)
        for stage, arm, seed in steps
    ]


def outputs(job):
    """Files a finished job must leave behind, relative to the study folder."""
    return {
        "make": ["data/manifest.json"],
        "inspect": ["data.json"],
        "train": [f"{job['arm']}-{job['seed']}.pt"],
        "forecast": [
            f"forecasts-{job['seed']}.npz",
            f"forecasts-{job['seed']}.json",
        ],
        "combine": ["seeds.json"],
        "recheck": ["recheck.json"],
    }[job["stage"]]


def label(job):
    return {
        "make": "Making practice data",
        "inspect": "Checking the recordings",
        "train": f"Training on {job['arm']} actions, seed {job['seed']}",
        "forecast": f"Forecasting, seed {job['seed']}",
        "combine": "Applying the three-seed rule",
        "recheck": "Recomputing every number separately",
    }[job["stage"]]


def study_folder(e, t):
    folder = e.s.folder(t) / "study"
    folder.mkdir(exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("Workspace link")
    return folder


def freeze(e, t):
    """Write the plan once. Nothing an agent says later can change it."""
    w = t["world"]
    cfg = w["config"]
    plan = dict(
        study=t["id"],
        question=QUESTION,
        hypothesis=w["proposal"]["hypothesis"],
        synthetic=cfg["practice"],
        device="cpu" if cfg["practice"] else "cuda",
        data="study/data" if cfg["practice"] else os.environ["KINEMETIS_WORLD_DATA"],
        seeds=cfg["seeds"],
        updates=w["proposal"]["updates"],
        save_every=50 if cfg["practice"] else 250,
        code_sha256=code_hash(),
    )
    folder = study_folder(e, t)
    (folder / "study.json").write_text(json.dumps(plan, indent=1), encoding="utf8")
    w.update(
        plan=plan,
        files={"study.json": file_hash(folder / "study.json")},
        jobs=jobs(cfg),
        phase="Work",
    )
    e.s.log(t, "system", "frozen", "Plan fixed before training", plan=plan)
    e.move(t, "RUNNING")


def check_files(folder, files):
    for name, sha in files.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or file_hash(path) != sha:
            raise ValueError(f"{name} changed or is missing.")


def checked(folder, config, files):
    """Compare the reported numbers with the separate recomputation and decide the outcome."""
    check_files(folder, files)
    report = json.loads((folder / "seeds.json").read_text())
    again = json.loads((folder / "recheck.json").read_text())
    if (
        again["mismatches"]
        or again["seeds_sha256"] != files["seeds.json"]
        or report["seeds"] != config["seeds"]
        or again["seeds"] != config["seeds"]
    ):
        raise ValueError("The recheck does not match the report.")
    for horizon in HORIZONS:
        for part in PARTS:
            a, b = (x["horizons"][horizon][part] for x in (report, again))
            if a["windows"] != b["windows"] or not b["windows"]:
                raise ValueError("Scored windows differ.")
            for column in COLUMNS:
                if len(a[column]) != 3 or any(
                    not abs(x - y) <= 0.0056
                    for x, y in zip(a[column], b[column], strict=True)
                ):
                    raise ValueError("A reported number was not reproduced.")
            if any(
                not abs(d - (x - y)) <= 0.0021
                for d, x, y in zip(
                    b["difference_mm"], b["real_mm"], b["shuffled_mm"], strict=True
                )
            ):
                raise ValueError("Differences do not add up.")
    main = again["horizons"]["10"]["bowl_moving"]
    gaps, (low, high) = main["difference_mm"], main["interval_over_demonstrations"]
    if not all(math.isfinite(v) for v in (*gaps, low, high)):
        raise ValueError("A number is missing.")
    wins = all(g < 0 for g in gaps) and high < 0
    if (
        not wins
        == report["uses_actions_across_seeds"]
        == (again["uses_actions_across_seeds"])
    ):
        raise ValueError("The decision was not reproduced.")
    loses = all(g > 0 for g in gaps) and low > 0
    return dict(
        outcome="Improved" if wins else "Declined" if loses else "Tied",
        differences=[round(-g, 3) for g in gaps],
        delta=round(-main["mean_difference_mm"], 3),
        interval=[round(-high, 3), round(-low, 3)],
        horizons=again["horizons"],
        recordings=json.loads((folder / "data.json").read_text())["recordings"],
    )


def numbers(v):
    """Every mm value an agent may cite."""
    found = [5.0]  # the movement that counts a window as moving
    for parts in v["horizons"].values():
        for row in parts.values():
            for column in COLUMNS:
                found += [*row[column], sum(row[column]) / 3]
            found += [row["mean_difference_mm"], *row["interval_over_demonstrations"]]
    return found


def uncited(text, allowed):
    """mm values in the text that match no checked number at the precision written."""
    bad = []
    for raw in re.findall(r"(\d+(?:\.\d+)?)\s*(?:mm\b|millimet)", text):
        room = 0.5 * 10 ** -len(raw.partition(".")[2]) + 1e-6
        if not any(abs(float(raw) - abs(v)) <= room for v in allowed):
            bad.append(raw)
    return bad


def supported(w, kind, reply):
    """Refuse statements that contradict the checked numbers."""
    if kind in (Proposal, Scrutiny):
        return None
    v = w["verified"]
    if kind is Reading and (
        reply["outcome"] != v["outcome"] or abs(reply["lead_mm"] - v["delta"]) > 0.0501
    ):
        return "The interpretation contradicts the checked result."
    text = " ".join(x for x in reply.values() if isinstance(x, str))
    if bad := uncited(text, numbers(v)):
        return f"A statement cites {bad[0]} mm, which is not a checked number."
    return None


def lead(v):
    low, high = v["interval"]
    return f"{v['delta']:+.1f} mm (95% range {low:+.1f} to {high:+.1f} mm)"


MEANING = {
    "Improved": "The model trained on real actions was clearly better.",
    "Declined": "The model trained on real actions was clearly worse.",
    "Tied": "There was no clear difference.",
}


def scripted(t, kind, _):
    """Fixed replies for offline use. They repeat measurements and add no judgement."""
    w = t["world"]
    if kind is Proposal:
        return Proposal(
            summary="Compare models trained on real and shuffled actions, with three seeds each.",
            hypothesis="Training on real actions lowers bowl error at 10 steps while the bowl moves.",
            expected="Improved",
            updates=w["allowed_updates"][1],
        )
    if kind is Scrutiny:
        return Scrutiny(
            summary="The shuffled control shares weights, batches and updates, so only the actions differ. The rule is fixed before training.",
            decision="accept",
        )
    v = w["verified"]
    pairs = dict(zip(w["config"]["seeds"], v["differences"], strict=True))
    if kind is Reading:
        return Reading(
            summary=f"{MEANING[v['outcome']]} Its average lead at 10 steps was {lead(v)}.",
            outcome=v["outcome"],
            lead_mm=v["delta"],
            limitation="One task and one camera. The seeds share the same recordings, so they test training randomness only.",
        )
    if kind is negotiation.Challenge:
        seed = max(pairs, key=lambda s: abs(pairs[s] - v["delta"]))
        return negotiation.Challenge(
            seed=seed,
            concern="variation",
            summary=f"Seed {seed} is furthest from the average, with a lead of {pairs[seed]:+.1f} mm. Does the conclusion depend on it?",
        )
    if kind is Verdict:
        return Verdict(
            summary="The claim matches the checked numbers and stays within one task.",
            decision="accept",
            next_question="Does the result hold on recordings of another task?",
        )
    seed = w["negotiation"]["challenge"]["seed"]
    if kind is negotiation.Response:
        return negotiation.Response(
            seed=seed,
            position="amend",
            outcome=v["outcome"],
            summary=f"The rule uses all three seeds, not seed {seed} alone. The average lead was {lead(v)}. This covers these recordings only.",
        )
    return negotiation.Resolution(
        seed=seed,
        decision="accept",
        summary="The amended claim is limited to the recordings that were scored.",
    )


def halt(e, t, reason, *, retry=False):
    """Hand the study to the operator. retry means the same step may safely be asked again."""
    t["world"]["retry"] = t["state"] if retry else None
    t.update(active=False, call=None, pause=False, gate=reason)
    e.move(t, "WAITING_FOR_HUMAN")


def control(e, t, cmd):
    """Operator retry of one failed step. Returns False if it is not allowed."""
    w = t["world"]
    if cmd != "retry" or t["state"] != "WAITING_FOR_HUMAN" or not w.get("retry"):
        return False
    state = w.pop("retry")
    for job in w["jobs"]:
        if job["state"] != "done":
            job.update(state="waiting", restarts=0)
    t.update(gate="", active=False, call=None, error=None)
    e.move(t, state, "human")
    return True


def recover(e, t):
    """After a restart. Returns True if the study may go on without a person."""
    w = t["world"]
    if w["phase"] == "Work":
        for job in w["jobs"]:
            if job["state"] == "running":
                job["state"] = "interrupted"
    elif w["config"]["configured"]:
        # A model request may have been sent and billed.
        t["gate"] = "A model request was interrupted. Retry to ask it again."
        w["retry"] = t["state"]
        return False
    t.update(active=False, call=None)
    e.s.log(t, "system", "recovery", "Study continues after a restart")
    return True


async def talk(e, t, role, kind):
    w = t["world"]
    data = {
        k: w[k]
        for k in (
            "method",
            "allowed_updates",
            "proposal",
            "scrutiny",
            "revisions",
            "plan",
            "analysis",
            "negotiation",
        )
        if k in w
    }
    data["made_up_data"] = w["config"]["practice"]
    data["seeds"] = w["config"]["seeds"]
    if "verified" in w:
        data["measurements"] = w["verified"]
    t.update(active=True, call=uid())
    e.s.log(t, role, "request", kind.__name__, specialty=kind.__name__)
    if w["config"]["configured"]:
        reply = await remote.generate(e, t, role, kind, data, scripted)
    else:
        reply = scripted(t, kind, data)
        e.s.log(
            t,
            role,
            "response",
            reply.summary,
            output=reply.model_dump(),
            provider="mock",
        )
    t.update(active=False, call=None)
    return reply.model_dump()


def command(job, root):
    argv = [
        "/usr/bin/env",
        "-i",
        # The second folder holds nvidia-smi under WSL.
        "PATH=/usr/bin:/bin:/usr/lib/wsl/lib",
        os.environ["KINEMETIS_WORLD_PYTHON"],
        "-I",
        "-u",
    ]
    script = str(CODE / "study.py")
    argv.append(benchmarks.wsl_path(script) if os.name == "nt" else script)
    argv += [job["stage"], "study"]
    if job["arm"]:
        argv += ["--arm", job["arm"]]
    if job["seed"] is not None:
        argv += ["--seed", str(job["seed"])]
    if os.name == "nt":
        wsl = str(Path(os.environ["SystemRoot"]) / "System32/wsl.exe")
        where = benchmarks.wsl_path(root)
        return [wsl, "-d", "Ubuntu", "--cd", where, "--exec", *argv]
    return argv


async def keep_lease(t, path):
    """Renew until the operator pauses. The job stops itself when this ends."""
    count = 0
    while not t.get("pause"):
        count += 1
        part = path.with_name("lease.part")
        try:
            part.write_text(str(count))
            part.replace(path)
        except OSError:
            # A reader on Windows can briefly block the swap. The next one will do.
            pass
        for _ in range(LEASE_SECONDS * 4):
            await asyncio.sleep(0.25)
            if t.get("pause"):
                break
    path.unlink(missing_ok=True)


async def work(e, t):
    w = t["world"]
    job = next((j for j in w["jobs"] if j["state"] != "done"), None)
    folder = study_folder(e, t)
    if job is None:
        w["phase"] = "Check"
        return e.move(t, "RUNNING")
    gpu = not w["config"]["practice"]
    if gpu and not capabilities()["gpu"] or not capabilities()["practice"]:
        return halt(e, t, "World model jobs are disabled on this server.", retry=True)
    if await asyncio.to_thread(code_hash) != w["plan"]["code_sha256"]:
        return halt(e, t, "The world model code changed. Start a new study.")
    try:
        await asyncio.to_thread(check_files, folder, w["files"])
    except (ValueError, OSError) as problem:
        return halt(e, t, f"Evidence check failed. {problem}")
    left = w["config"]["minutes"] * 60 - w["spent"]
    if left <= 0:
        return halt(e, t, "The time limit for this study was reached.")
    if job["restarts"] > MAX_RESTARTS:
        return halt(e, t, "This step kept being interrupted.", retry=True)
    if gpu and (reason := benchmarks.gpu_reason(e, MIN_FREE, t)):
        if w.get("waiting") != reason:
            w["waiting"] = reason
            e.s.log(t, "system", "capacity", reason)
        return
    w.pop("waiting", None)
    if job["state"] in ("interrupted", "running"):
        job["restarts"] += 1
    job["state"] = "running"
    w.update(progress=None, problem=None)
    t.update(active=True, call=uid())
    w["runs"].append(t["call"])
    e.s.log(t, "system", "intent", label(job), job=job)
    lease = folder / "lease"
    begun, before = time.monotonic(), (w["spent"], job["seconds"])

    def tally():
        seconds = time.monotonic() - begun
        w["spent"], job["seconds"] = before[0] + seconds, before[1] + seconds

    def emit(text, stream):
        for line in text.splitlines() if stream == "stdout" else ():
            if line.startswith("km.problem "):
                w["problem"] = clean(line[11:311])
            elif line.startswith("km.progress "):
                try:
                    found = json.loads(line[12:])
                    w["progress"] = {k: int(found[k]) for k in ("done", "of")}
                except (ValueError, KeyError, TypeError):
                    continue
                tally()
                t["updated"] = time.time()
                with e.s.db:
                    e.s.put("task", t)

    renew = asyncio.create_task(keep_lease(t, lease))
    result = None
    try:
        with e.meter.track(t, "world " + job["stage"], gpu=gpu):
            result = await process.run(
                e,
                t,
                command(job, e.s.folder(t)),
                emit=emit,
                internal=True,
                timeout=left,
                memory=MEMORY_MB,
            )
    except TimeoutError:
        pass
    except (RuntimeError, MemoryError, OSError) as problem:
        w["problem"] = type(problem).__name__
        result = {"exit": -1, "stderr": ""}
    finally:
        renew.cancel()
        await asyncio.gather(renew, return_exceptions=True)
        lease.unlink(missing_ok=True)
        tally()
        t.update(active=False, call=None)
    if t["state"] == "CANCELLED":
        return
    if result is None:
        job["state"] = "waiting"
        return halt(e, t, "The time limit for this study was reached.")
    if result["exit"] == STOPPED:
        # A pause is not a failure. Anything else counts towards the restart limit.
        job["state"] = "waiting" if t.get("pause") else "interrupted"
        e.s.log(t, "system", "interrupted", label(job) + " stopped and can continue")
        return
    found = {}
    if result["exit"] == 0:
        try:
            for name in outputs(job):
                found[name] = await asyncio.to_thread(file_hash, folder / name)
            if job["stage"] == "forecast":
                used = json.loads((folder / outputs(job)[1]).read_text())
                for arm, sha in used["checkpoints_sha256"].items():
                    if w["files"][f"{arm}-{job['seed']}.pt"] != sha:
                        raise ValueError
        except (OSError, ValueError, KeyError):
            found = {}
    if not found:
        job["state"] = "failed"
        last = (result["stderr"].strip().splitlines() or [""])[-1][:300]
        why = w["problem"] or last or "No reason was given."
        return halt(e, t, f"{label(job)} failed. {why}", retry=True)
    w["files"].update(found)
    w["progress"] = None
    job["state"] = "done"
    e.s.log(t, "system", "finished", label(job), files=found)


def prove(e, t):
    """Recheck all evidence from disk. Raises ValueError if anything changed."""
    w = t["world"]
    v = checked(study_folder(e, t), w["config"], w["files"])
    if "verified" in w:
        if v != w["verified"]:
            raise ValueError("The checked numbers changed.")
        negotiation.verify(e, t)
    return v


ERRORS = (ValueError, KeyError, TypeError, OSError, IndexError, ArithmeticError)


async def tick(e, t):
    w = t["world"]
    phase = w["phase"]
    if phase == "Work":
        return await work(e, t)
    if phase == "Check":
        try:
            v = await asyncio.to_thread(
                checked, study_folder(e, t), w["config"], w["files"]
            )
        except ERRORS as problem:
            return halt(e, t, f"The result could not be checked. {problem}")
        w.update(verified=v, phase="Analyze")
        e.s.log(t, "system", "verified", MEANING[v["outcome"]] + " " + lead(v))
        return
    if phase == "Publish":
        try:
            if prove(e, t) != w["verified"]:
                raise ValueError
        except ERRORS as problem:
            return halt(e, t, f"Evidence changed before publication. {problem}")
        t["report"] = report(t)
        if not w["config"]["practice"]:
            text = f"{QUESTION} {MEANING[w['verified']['outcome']]} Lead {lead(w['verified'])}."
            memory.save(e.s, t, text, "shared", t["id"], key=t["id"])
        w["phase"] = "Complete"
        return e.move(t, "COMPLETED")
    role, kind = TALK[phase]
    if w["config"]["configured"]:
        if profiles(e) != w["team"]:
            return halt(e, t, "Model selection changed. Start a new study.")
        provider = w["team"][role]["provider"]
        if not provider_allowed(provider, w["team"][role]["url"]) or (
            provider in ("openai", "deepseek") and not remote.credential(e, provider)
        ):
            return halt(e, t, "Reconnect the model provider, then retry.", retry=True)
    reply = await talk(e, t, role, kind)
    if t["state"] == "CANCELLED":
        return
    if problem := supported(w, kind, reply):
        return halt(e, t, problem, retry=True)
    if phase in negotiation.PHASES:
        try:
            return negotiation.record(e, t, phase, reply)
        except ERRORS:
            return halt(e, t, "A debate statement does not match the active seed.")
    if phase == "Propose":
        low, high = w["allowed_updates"]
        if not low <= reply["updates"] <= high:
            return halt(
                e, t, "The proposed training length is out of range.", retry=True
            )
        w.update(proposal=reply, phase="Scrutinize")
        return e.move(t, "PLANNING", role)
    if phase == "Scrutinize":
        w["scrutiny"] = reply
        if reply["decision"] == "accept":
            return freeze(e, t)
        if reply["decision"] == "revise" and not w["revisions"]:
            w["revisions"].append({"proposal": w["proposal"], "scrutiny": reply})
            w["phase"] = "Propose"
            return e.move(t, "PLANNING", role)
        return halt(e, t, "The supervisor did not accept the proposal.")
    if phase == "Analyze":
        w.update(analysis=reply, phase="Challenge")
        return e.move(t, "WAITING_FOR_REVIEW", role)
    w["verdict"] = reply
    if reply["decision"] == "escalate":
        return halt(e, t, "The supervisor asked for a person to review the result.")
    w["phase"] = "Publish"
    e.move(t, "WAITING_FOR_REVIEW", role)


def report(t):
    w = t["world"]
    v, plan = w["verified"], w["plan"]
    practice = w["config"]["practice"]
    lines = [
        "# " + QUESTION,
        *(
            [
                "**Practice study. Every recording is made up, so this says nothing about robots or V-JEPA 2.**"
            ]
            if practice
            else ["Development result. The test recordings stayed sealed."]
        ),
        f"**{MEANING[v['outcome']]}** Average lead at 10 steps while the bowl moves: {lead(v)}.",
        "Hypothesis, written before training · " + w["proposal"]["hypothesis"],
        "## Bowl error while it moves",
    ]
    table = [
        "| Steps ahead | Real actions | Shuffled actions | Lead | Bowl stays still | Position reader alone | Windows |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in HORIZONS:
        row = v["horizons"][h]["bowl_moving"]
        mean = {c: sum(row[c]) / 3 for c in COLUMNS}
        table.append(
            f"| {h} | {mean['real_mm']:.1f} mm | {mean['shuffled_mm']:.1f} mm "
            f"| {-row['mean_difference_mm']:+.1f} mm | {mean['stays_still_mm']:.1f} mm "
            f"| {mean['reader_on_true_future_mm']:.1f} mm | {row['windows']} |"
        )
    seeds = ", ".join(
        f"seed {s}: {d:+.1f} mm"
        for s, d in zip(w["config"]["seeds"], v["differences"], strict=True)
    )
    lines += [
        "\n".join(table),
        f"Lead by seed · {seeds}. Errors are per axis, on {v['recordings']['validation']} validation recordings.",
        "## Engineer",
        w["analysis"]["summary"],
        w["analysis"]["limitation"],
        *negotiation.report(w),
        "## Supervisor",
        w["verdict"]["summary"],
        "## Suggested next question",
        w["verdict"]["next_question"],
        "## Evidence",
        "Every number above was recomputed from the saved forecasts by code that shares nothing with training. Feature errors are not reported, because they cannot be recomputed from the saved files.",
        f"{plan['updates']} updates per model · {w['spent'] / 60:.0f} minutes of jobs · models {'scripted offline' if not w['team'] else w['team']}",
        "\n".join(
            ["| File | SHA-256 |", "|---|---|"]
            + [f"| {name} | `{sha}` |" for name, sha in w["files"].items()]
            + [f"| worldmodel code | `{plan['code_sha256']}` |"]
        ),
    ]
    return clean("\n\n".join(lines))


def finding(t):
    """The published result and debate, for a client that cannot read files."""
    w = t["world"]
    v = w["verified"]
    return clean(
        dict(
            question=QUESTION,
            made_up_data=w["config"]["practice"],
            outcome=v["outcome"],
            meaning=MEANING[v["outcome"]],
            lead_mm=v["delta"],
            interval_mm=v["interval"],
            lead_by_seed_mm=dict(
                zip(map(str, w["config"]["seeds"]), v["differences"], strict=True)
            ),
            validation_recordings=v["recordings"]["validation"],
            hypothesis=w["proposal"]["hypothesis"],
            interpretation=w["analysis"]["summary"],
            limitation=w["analysis"]["limitation"],
            debate=w["negotiation"]["turns"],
            challenge=w["negotiation"]["challenge"]["summary"],
            verdict=w["verdict"]["summary"],
            next_question=w["verdict"]["next_question"],
        )
    )


def bundle(e, t):
    """Everything needed to recheck the numbers. Weights stay out because of their size."""
    w = t.get("world")
    if not w or t["state"] != "COMPLETED" or w["phase"] != "Complete":
        raise ValueError("No completed study")
    prove(e, t)
    root = e.s.folder(t)
    files = {
        "report.md": t["report"].encode(),
        "evidence.json": json.dumps(w, indent=2, ensure_ascii=False).encode(),
    }
    for name, sha in w["files"].items():
        if name.endswith(".pt"):
            continue
        raw = tools.path(root, "study/" + name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("File changed")
        files[name] = raw
    return evidence.archive_bytes(files)
