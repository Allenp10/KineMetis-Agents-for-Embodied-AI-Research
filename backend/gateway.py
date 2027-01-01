"""Narrow controller interface for the local MCP process."""

import sqlite3
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import Field

from . import arm_study, research
from .messages import Strict


class Grant(Strict):
    grant_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{8,64}$")
    protocol: Literal["reach", "grid"]


def summary(t):
    # Never send free-form prompts, evidence files, model output or credentials.
    row = {k: t[k] for k in ("id", "state", "tokens", "cost", "created")}
    b = t.get("benchmark", {})
    row["protocol"] = b.get("config", {}).get("mode") or (
        t["research"].get("study", "grid") if t.get("research") else "task"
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
        elif t.get("research", {}).get("verified"):
            row["negotiation"] = t["research"].get("negotiation", {}).get("status")
            v = t["research"]["verified"]
            row["result"] = {
                k: v[k]
                for k in ("baseline", "candidate", "delta", "deviation")
                if k in v
            }
    return row


def submit(e, spec):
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
        "Run one offline study via MCP",
        protocol=spec.protocol,
        correlation=spec.grant_id,
    )
    if spec.protocol == "reach":
        t = arm_study.enqueue(e, arm_study.Request())
    else:
        t = research.create(e, research.Round())
    e.s.db.execute(
        "UPDATE simulation_grants SET task=? WHERE id=?", (t["id"], spec.grant_id)
    )
    e.s.log(
        t, "system", "mcp.submitted", "Queued offline study", correlation=spec.grant_id
    )
    return summary(t)
