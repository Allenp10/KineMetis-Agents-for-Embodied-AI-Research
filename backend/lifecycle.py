"""Operator commands and controller-side checks of supervisor decisions."""

from . import tools, verification, world_study
from .messages import Review
from .store import clean

DONE = {"COMPLETED", "CANCELLED", "FAILED"}
STOP = DONE | {"WAITING_FOR_HUMAN", "PAUSED", "BUDGET_EXCEEDED"}


def control(engine, t, cmd, msg=""):
    st = t["state"]
    if t.get("benchmark") and cmd != "cancel":
        raise ValueError("Fixed benchmarks only support cancellation")
    if t.get("world"):
        if cmd == "retry":
            if not world_study.control(engine, t, cmd):
                raise ValueError("This step cannot be retried")
            return engine.s.log(t, "human", "instruction", cmd)
        if cmd not in ("pause", "resume", "cancel"):
            raise ValueError("World model studies are fixed after launch")
    if t.get("research") and cmd not in ("pause", "resume", "cancel"):
        raise ValueError("Research protocols are fixed after launch")
    if cmd == "instruct" and isinstance(msg, str) and len(msg) <= 6000 and msg.strip():
        t["instructions"].append(clean(msg))
    elif cmd == "cancel" and st not in DONE:
        engine.move(t, "CANCELLED", "human")
        engine.experiments.cancel(t.get("experiment"))
        if t["id"] in engine.jobs:
            engine.jobs[t["id"]].cancel()
    elif cmd == "pause" and st not in STOP and not t.get("standalone"):
        t["pause"] = True
        if not t["active"]:
            t.update(resume=st, pause=False)
            engine.move(t, "PAUSED", "human")
    elif cmd == "resume" and st in ("PAUSED", "BUDGET_EXCEEDED"):
        if t["resume"] in (
            "PLANNING",
            "RUNNING",
            "WAITING_FOR_REVIEW",
            "REVISION_REQUESTED",
        ):
            t["gate"] = ""
        engine.move(t, t["resume"], "human")
    elif cmd == "approve" and st == "WAITING_FOR_HUMAN" and t["gate"] == "tool":
        t.update(grant=t["call"], gate="")
        engine.move(t, "WAITING_FOR_TOOL", "human")
    elif (
        cmd == "retry"
        and not t.get("standalone")
        and st in ("FAILED", "WAITING_FOR_HUMAN")
    ):
        t.update(
            gate="",
            baseline=len(t["results"]),
            round=0,
            step=0,
            call=None,
            active=False,
            pause=False,
            error=None,
        )
        for key in (
            "review",
            "plan",
            "progress",
            "submission",
            "pending",
            "grant",
            "resume",
            "recovery",
            "counter",
            "revision_direction",
        ):
            t.pop(key, None)
        engine.move(t, "CREATED", "human")
    elif (
        cmd == "revise"
        and st == "WAITING_FOR_HUMAN"
        and t.get("review", {}).get("decision") == "revise"
        and t["review"].get("human")
        and t["gate"] != "tool"
        and t["gate"] == t["review"]["summary"]
        and t.get("plan")
        and not t.get("experiment")
        and not t.get("active")
        and t["round"] < engine.config["max_reviews"]
    ):
        t.update(
            round=t["round"] + 1,
            step=0,
            baseline=len(t["results"]),
            gate="",
            call=None,
            pause=False,
        )
        for k in ("pending", "grant", "recovery"):
            t.pop(k, None)
        engine.move(t, "REVISION_REQUESTED", "human")
    elif cmd == "override" and st == "WAITING_FOR_HUMAN" and not t.get("evaluation"):
        engine.finish(t, "Human override")
    else:
        raise ValueError("Invalid transition")
    engine.s.log(t, "human", "instruction", msg or cmd)


def review(engine, t, v: Review):
    t["review"] = v.model_dump()
    engine.s.log(t, "supervisor", "review", v.decision, review=v.model_dump())
    recovery = t.get("recovery")
    missing = []
    if t.get("objective"):
        missing = tools.file_checklist(engine.s.folder(t), t["objective"]).get(
            "missing", []
        )
        if missing:
            feedback = "Prepare missing or empty files: " + ", ".join(missing)
            t["review"]["controller_feedback"] = feedback
            engine.s.log(t, "system", "revision", feedback)
    observed = t["results"][t.get("baseline", 0) :]
    check = None
    if t.get("evaluation"):
        check = verification.required_run(engine, t, observed)
        t["verification"] = check
        engine.s.log(t, "system", "verification", check["summary"], check=check)
        if not check["passed"]:
            t["review"]["controller_feedback"] = " ".join(
                filter(None, [t["review"].get("controller_feedback"), check["summary"]])
            )
    exits = [r["exit"] for r in observed if "exit" in r]
    # A directory listing, a memory note or a launch alone cannot demonstrate work.
    substantive = any(
        (r["tool"] in ("write", "edit", "rollback") and r.get("file"))
        or (
            r["tool"] in ("read", "paper", "documentation", "literature")
            and r.get("text")
        )
        or (r["tool"] == "search" and r.get("hits"))
        or (r["tool"] == "metrics" and r.get("state") == "COMPLETED" and r.get("last"))
        or (r["tool"] != "metrics" and r.get("exit") == 0)
        for r in observed
    )
    if not substantive and t.get("objective") and not missing:
        substantive = bool(tools.evidence(engine, t).get("checkpoint"))
    if engine.config["supervisor"]["provider"] == "mock" and (
        t["criteria"] or engine.config["worker"]["provider"] != "mock"
    ):
        t["gate"] = (
            "The offline reviewer cannot verify custom acceptance criteria or a live worker."
        )
        engine.move(t, "WAITING_FOR_HUMAN")
    elif v.human or v.decision == "escalate":
        t["gate"] = v.summary
        engine.move(t, "WAITING_FOR_HUMAN")
    elif recovery and v.decision != "revise":
        t["gate"] = (
            "Worker generation failed. The supervisor did not supply a revision. Inspect the saved files."
        )
        engine.move(t, "WAITING_FOR_HUMAN")
    elif (
        v.decision == "approve"
        and not missing
        and v.evidence
        and observed
        and substantive
        and (not check or check["passed"])
        and (not exits or exits[-1] == 0)
        and all(v.criteria.get(k) for k in t["plan"]["criteria"])
    ):
        engine.finish(t, v.summary)
    elif t["round"] >= engine.config["max_reviews"]:
        t["gate"] = "Review limit"
        engine.move(t, "WAITING_FOR_HUMAN")
    else:
        t.pop("recovery", None)
        t.update(round=t["round"] + 1, step=0, baseline=len(t["results"]))
        engine.move(t, "REVISION_REQUESTED", "supervisor")
