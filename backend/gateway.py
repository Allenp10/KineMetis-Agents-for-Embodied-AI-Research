"""Narrow controller interface for the local MCP process."""

import sqlite3
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import Field

from . import arm_study, research, world_study
from .messages import Strict


class Grant(Strict):
    grant_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{8,64}$")
    protocol: Literal["reach", "grid", "world-practice", "world"]


def summary(t):
    # Never send free-form prompts, evidence files, model output or credentials.
    row = {k: t[k] for k in ("id", "state", "tokens", "cost", "created")}
    b = t.get("benchmark", {})
    row["protocol"] = b.get("config", {}).get("mode") or (
        "grid" if t.get("research") else "world" if t.get("world") else "task"
    )
    if w := t.get("world"):
        done = sum(j["state"] == "done" for j in w["jobs"])
        row.update(
            made_up_data=w["config"]["practice"],
            phase=w["phase"],
            jobs={"done": done, "of": len(w["jobs"])},
            negotiation=w.get("negotiation", {}).get("status"),
        )
    if t["state"] == "COMPLETED":
        if row["protocol"] == "reach_study":
            row["result"] = {
                k: b["result"][k]
                for k in ("supported", "chosen", "recommendation", "rollouts")
            }
            row["result"]["tests"] = [
                {k: h[k] for k in ("stage", "delta", "interval", "passed", "n")}
                for h in b["history"][3:]
            ]
        elif w:
            v = w["verified"]
            row["result"] = {
                "outcome": v["outcome"],
                "lead_mm": v["delta"],
                "interval_mm": v["interval"],
            }
        elif t.get("research", {}).get("verified"):
            row["negotiation"] = t["research"].get("negotiation", {}).get("status")
            v = t["research"]["verified"]
            row["result"] = {
                k: v[k] for k in ("baseline", "candidate", "delta", "deviation")
            }
    return row


def finding(t):
    """A completed study's result and debate. The text was written by the agents."""
    if t["state"] != "COMPLETED":
        raise HTTPException(409, "No published finding yet")
    if t.get("world"):
        return world_study.finding(t)
    r = t.get("research")
    if not r or not r.get("verified"):
        raise HTTPException(404, "This task has no finding")
    v = r["verified"]
    thread = r.get("negotiation", {})
    return dict(
        question=t["objective"],
        outcome=v["outcome"],
        measurements={k: v[k] for k in ("baseline", "candidate", "delta", "deviation")},
        hypothesis=r["protocol"]["hypothesis"],
        interpretation=r["analysis"]["summary"],
        limitation=r["analysis"]["limitation"],
        challenge=thread.get("challenge", {}).get("summary"),
        debate=thread.get("turns", []),
        verdict=r["assessment"]["summary"],
        next_question=r["assessment"]["next_experiment"],
    )


def submit(e, spec):
    if spec.protocol.startswith("world"):
        # Refuse before using up the grant.
        caps = world_study.capabilities()
        if not caps["practice" if spec.protocol == "world-practice" else "gpu"]:
            raise HTTPException(409, "World model studies are not set up here.")
    # Consume the operator's one-use grant before dispatch, including on crash.
    try:
        with e.s.db:
            e.s.db.execute(
                "INSERT INTO simulation_grants(id,protocol,created) VALUES(?,?,?)",
                (spec.grant_id, spec.protocol, time.time()),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(
            409, "Grant already used. Inspect the task history."
        ) from None
    e.s.log(
        None,
        "human",
        "intent",
        "Run one preauthorized study via MCP",
        protocol=spec.protocol,
        correlation=spec.grant_id,
    )
    if spec.protocol == "reach":
        t = arm_study.enqueue(e, arm_study.Request())
    elif spec.protocol == "grid":
        t = research.create(e, research.Round(negotiate=True))
    else:
        # The operator chose this protocol in the launch options. That is the GPU approval.
        practice = spec.protocol == "world-practice"
        t = world_study.create(
            e, world_study.Request(practice=practice, confirm=not practice)
        )
    e.s.db.execute(
        "UPDATE simulation_grants SET task=? WHERE id=?", (t["id"], spec.grant_id)
    )
    e.s.log(t, "system", "mcp.submitted", "Queued study", correlation=spec.grant_id)
    return summary(t)
