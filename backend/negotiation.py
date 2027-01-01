"""Evidence-bound exchanges for a single verified comparison."""

import hashlib
import json
from typing import Literal

from pydantic import Field

from .messages import Strict


class Statement(Strict):
    seed: int = Field(ge=0, le=2147483647, strict=True)
    summary: str = Field(min_length=1, max_length=700)


class Challenge(Statement):
    """Challenge the analysis using one measured training seed. Specify the concern and a concrete question in summary."""

    concern: Literal["variation", "interpretation", "generalization"]


class Response(Statement):
    """Answer the challenge on the same seed. State the full comparison outcome and defend or amend the interpretation. Use only the measured evidence."""

    position: Literal["defend", "amend", "escalate"]
    outcome: Literal["Improved", "Declined", "Tied"]


class Resolution(Statement):
    """Use the same seed. Accept the answer, request a specific revision in summary or escalate. A second unresolved revision ends review."""

    decision: Literal["accept", "revise", "escalate"]


PHASES = {
    "Challenge": ("supervisor", Challenge),
    "Respond": ("worker", Response),
    "Resolve": ("supervisor", Resolution),
}


def scripted(r, kind):
    v = r["verified"]
    pairs = list(zip(r["config"]["seeds"], v["differences"], strict=True))
    seed, difference = max(pairs, key=lambda p: abs(p[1] - v["delta"]))
    if kind is Challenge:
        return Challenge(
            seed=seed,
            concern="variation",
            summary=f"Seed {seed} changed by {difference:+.3f}. Does the average justify expecting a gain on new seeds?",
        )
    seed = r["negotiation"]["challenge"]["seed"]
    if kind is Response:
        return Response(
            seed=seed,
            position="amend",
            outcome=v["outcome"],
            summary=f"Seed {seed} changed by {dict(pairs)[seed]:+.3f}. The paired mean changed by {v['delta']:+.3f} across {len(pairs)} training seeds. This describes the measured seeds only.",
        )
    return Resolution(
        seed=seed,
        decision="accept",
        summary="The amended claim is limited to the measured training seeds. Generalization remains open.",
    )


def fingerprint(r):
    data = {k: r[k] for k in ("config", "runs", "verified", "analysis", "negotiation")}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def study_of(t):
    return t.get("research") or t["world"]


def record(e, t, phase, result):
    r = study_of(t)
    role, kind = PHASES[phase]
    msg = kind.model_validate(result)
    thread = r.setdefault("negotiation", dict(turns=[], status="open"))
    turns = thread["turns"]
    if thread["status"] != "open":
        raise ValueError
    if phase == "Challenge":
        if "challenge" in thread or msg.seed not in r["config"]["seeds"]:
            raise ValueError
        thread["challenge"] = msg.model_dump()
        idx = r["config"]["seeds"].index(msg.seed)
        thread["difference"] = r["verified"]["differences"][idx]
        next_phase = "Respond"
    elif msg.seed != thread["challenge"]["seed"]:
        raise ValueError
    elif phase == "Respond":
        if len(turns) >= 2 or (
            turns and turns[-1]["resolution"]["decision"] != "revise"
        ):
            raise ValueError
        turns.append({"response": msg.model_dump()})
        if msg.position == "escalate":
            thread["status"] = "escalated"
        next_phase = "Resolve"
    else:
        if not turns or "resolution" in turns[-1]:
            raise ValueError
        turn = turns[-1]
        turn["resolution"] = msg.model_dump()
        next_phase = "Respond"
        if msg.decision == "accept":
            if turn["response"]["outcome"] != r["verified"]["outcome"]:
                thread["status"] = "contradicted"
            else:
                thread["status"] = "accepted"
                next_phase = "Review"
        elif msg.decision == "escalate" or len(turns) >= 2:
            thread["status"] = "escalated"
    # Persist the next phase with the statement, so restart cannot repeat this turn.
    stopped = thread["status"] in ("escalated", "contradicted")
    if stopped:
        t["gate"] = (
            "Accepted direction contradicts the verified paired mean."
            if thread["status"] == "contradicted"
            else "Negotiation unresolved. Inspect the challenge and responses."
        )
        e.move(t, "WAITING_FOR_HUMAN")
    else:
        r["phase"] = next_phase
    e.s.log(
        t,
        role,
        "negotiation",
        phase,
        turn=len(turns),
        status=thread["status"],
        statement=msg.model_dump(),
        agreement=fingerprint(r) if thread["status"] == "accepted" else None,
    )
    if not stopped:
        e.move(t, "WAITING_FOR_REVIEW", role)


def verify(e, t):
    r = study_of(t)
    for study in [*r.get("previous", []), r]:
        if study["config"].get("negotiate", False) != r.get(
            "original", r["config"]
        ).get("negotiate", False):
            raise ValueError
        if not study["config"].get("negotiate"):
            continue
        if study.get("negotiation", {}).get("status") != "accepted":
            raise ValueError
        if not e.s.db.execute(
            """SELECT 1 FROM journal WHERE json_extract(body,'$.task')=?
             AND json_extract(body,'$.type')='negotiation' AND json_extract(body,'$.agreement')=? LIMIT 1""",
            (t["id"], fingerprint(study)),
        ).fetchone():
            raise ValueError("Agreement changed")


def report(study):
    n = study.get("negotiation")
    if not n:
        return []
    lines = [
        "## Evidence negotiation",
        f"Seed {n['challenge']['seed']} · paired change {n['difference']:+.3f}",
        "Supervisor · " + n["challenge"]["summary"],
    ]
    for turn in n["turns"]:
        a, b = turn["response"], turn["resolution"]
        lines.extend(
            [
                f"Engineer · {a['position']} · {a['summary']}",
                f"Supervisor · {b['decision']} · {b['summary']}",
            ]
        )
    return lines


class RevisionAnswer(Strict):
    """Answer the supervisor revision. Acknowledge it, counter with a concrete alternative, or escalate. Cite a supplied result_id when available. Preserve every acceptance criterion."""

    summary: str = Field(min_length=1, max_length=600)
    position: Literal["accept", "counter", "escalate"]
    result_id: str | None = Field(None, pattern=r"^[0-9a-f]{12}$")


class RevisionRuling(Strict):
    """Adopt the alternate method, maintain the requested method or escalate. This never approves work or tools. Give a short public direction in summary."""

    summary: str = Field(min_length=1, max_length=600)
    decision: Literal["adopt", "maintain", "escalate"]


REVISION_TYPES = (RevisionAnswer, RevisionRuling)


def references(t):
    end = t.get("baseline", 0)
    return [
        dict(result_id=r["id"], tool=r["tool"], exit=r.get("exit"), file=r.get("file"))
        for r in t["results"][max(0, end - 6) : end]
        if r.get("id")
    ]


def revise(e, t, msg):
    if isinstance(msg, RevisionAnswer):
        ids = {x["result_id"] for x in references(t)}
        if (ids or msg.result_id is not None) and msg.result_id not in ids:
            t["gate"] = (
                "Revision answer does not cite an available result. Inspect the exchange."
            )
            return e.move(t, "WAITING_FOR_HUMAN")
        item = {
            "round": t["round"],
            "request": t["review"]["summary"],
            "answer": msg.model_dump(),
        }
        t.setdefault("exchanges", []).append(item)
        role = "worker"
        if msg.position == "counter":
            t["counter"] = item["answer"]
            e.s.log(t, role, "negotiation", "Counterproposal", exchange=item)
            return
        escalate = msg.position == "escalate"
    else:
        item = t["exchanges"][-1]
        if (
            item["round"] != t["round"]
            or item["answer"] != t.pop("counter")
            or "ruling" in item
        ):
            raise ValueError
        item["ruling"] = msg.model_dump()
        role = "supervisor"
        escalate = msg.decision == "escalate"
    t["revision_direction"] = item
    if escalate:
        t["gate"] = "Revision disagreement needs operator review."
    # Save the disposition and transition together before the next scheduler step.
    e.move(t, "WAITING_FOR_HUMAN" if escalate else "RUNNING", role)
    e.s.log(t, role, "negotiation", "Revision disposition", exchange=item)
