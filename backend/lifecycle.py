"""Operator commands and controller-side checks of supervisor decisions."""

from .messages import Review
from .store import clean

DONE = {"COMPLETED", "CANCELLED", "FAILED"}
STOP = DONE | {"WAITING_FOR_HUMAN", "PAUSED", "BUDGET_EXCEEDED"}


def control(engine, t, cmd, msg=""):
    st = t["state"]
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
        if t["resume"] in ("PLANNING", "RUNNING", "WAITING_FOR_REVIEW"):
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
            round=0,
            step=0,
            call=None,
            active=False,
            pause=False,
            error=None,
        )
        t.pop("review", None)
        t.pop("plan", None)
        engine.move(t, "CREATED", "human")
    elif cmd == "override" and st == "WAITING_FOR_HUMAN":
        engine.finish(t, "Human override")
    else:
        raise ValueError("Invalid transition")
    engine.s.log(t, "human", "instruction", msg or cmd)


def review(engine, t, v: Review):
    t["review"] = v.model_dump()
    engine.s.log(t, "supervisor", "review", v.decision, review=v.model_dump())
    observed = t["results"][t.get("baseline", 0) :]
    exits = [r["exit"] for r in observed if "exit" in r]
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
    elif (
        v.decision == "approve"
        and v.evidence
        and observed
        and (not exits or exits[-1] == 0)
        and all(v.criteria.get(k) for k in t["plan"]["criteria"])
    ):
        engine.finish(t, v.summary)
    elif t["round"] >= engine.config["max_reviews"]:
        t["gate"] = "Review limit"
        engine.move(t, "WAITING_FOR_HUMAN")
    else:
        t.update(round=t["round"] + 1, step=0, baseline=len(t["results"]))
        engine.move(t, "REVISION_REQUESTED", "supervisor")
