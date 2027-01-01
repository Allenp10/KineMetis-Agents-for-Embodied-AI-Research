from . import negotiation
from .messages import Action, Plan, Review


def mock(t, kind, evidence):
    if kind is negotiation.RevisionAnswer:
        refs = negotiation.references(t)
        return negotiation.RevisionAnswer(
            position="counter",
            result_id=refs[-1]["result_id"] if refs else None,
            summary="Rebuild the complete route and validate it from the start instead of appending a step.",
        )
    if kind is negotiation.RevisionRuling:
        return negotiation.RevisionRuling(
            decision="adopt",
            summary="Rebuild the route. The original destination check must still pass.",
        )
    if t["demo"] == "training":
        if kind == Plan:
            return Plan(
                steps=["Launch seeded GridWorld training", "Evaluate greedy policy"],
                criteria=["Reach the goal with a saved policy"],
                summary="Train and evaluate a tabular Q-learning policy.",
            )
        if kind == Action:
            return (
                Action(summary="Train a policy in GridWorld", tool="grid")
                if not t["step"]
                else Action(summary="Submit evaluation and checkpoints", tool="submit")
            )
        last = t["results"][-1]
        ok = bool(
            last.get("last")
            and last["last"][-1].get("success")
            and last.get("checkpoints")
        )
        return Review(
            decision="approve" if ok else "escalate",
            criteria={k: ok for k in t["plan"]["criteria"]},
            evidence=["Captured evaluation and checkpoint metadata"],
            problems=[] if ok else ["No successful evaluation"],
            changes=[],
            next_action="Review policy",
            confidence=1,
            human=not ok,
            summary="Goal reached with a saved policy."
            if ok
            else "Check training output.",
        )
    if kind == Plan:
        return Plan(
            steps=[
                "Inspect workspace",
                "Write a grid navigation route",
                "Validate the destination",
            ],
            criteria=["A legal route reaches (3, 3)"],
            summary="Assign a 4 × 4 navigation smoke test to the worker.",
        )
    if kind == Review:
        ok = evidence["passed"]
        return Review(
            decision="approve" if ok else "revise",
            criteria={k: ok for k in t["plan"]["criteria"]},
            evidence=["route.txt", "Validator exit code"],
            problems=[] if ok else ["Goal not reached"],
            changes=[] if ok else ["Complete the last step"],
            next_action="Archive" if ok else "Retry route",
            confidence=1,
            human=False,
            summary="Verified the route and terminal result."
            if ok
            else "Destination missed. Correct the route and rerun.",
        )
    route = "RRRDDD" if t["demo"] != "revision" or t["round"] else "RRRDD"
    return [
        Action(summary="Inspect the task workspace", tool="list"),
        Action(
            summary="Write navigation policy trace",
            tool="write",
            args={"path": "route.txt", "text": route},
        ),
        Action(summary="Check every move and destination", tool="validate"),
        Action(summary="Submit route and validation log for review", tool="submit"),
    ][min(t["step"], 3)]
