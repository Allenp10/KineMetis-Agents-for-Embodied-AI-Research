"""Narrow controller interface for the local MCP process."""

import sqlite3
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import Field, model_validator

from . import arm_study, research, world_review, world_study
from .messages import Strict


class Grant(Strict):
    grant_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{8,64}$")
    protocol: Literal["reach", "grid", "world_study"]
    # The operator fixes these for a world model study. The agent cannot send any.
    data: Literal["table_center", "practice", "practice_random"] | None = None
    updates: int | None = None
    gpu_minutes: int = 0

    @model_validator(mode="after")
    def complete(self):
        if self.protocol == "world_study":
            self.request().settings()
        elif self.data or self.updates or self.gpu_minutes:
            raise ValueError("Only world model studies take these options")
        return self

    def request(self):
        if not self.data:
            raise ValueError("Choose the data")
        return world_study.Request(
            data=self.data,
            updates=self.updates,
            gpu_minutes=self.gpu_minutes,
            allow_gpu=self.gpu_minutes > 0,
        )


def summary(t):
    # Never send free-form prompts, evidence files, model output or credentials.
    row = {k: t[k] for k in ("id", "state", "tokens", "cost", "created")}
    b = t.get("benchmark", {})
    row["protocol"] = b.get("config", {}).get("mode") or (
        t["research"].get("study", "grid") if t.get("research") else "task"
    )
    if row["protocol"] == world_study.STUDY:
        row["study"] = progress(t)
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
                for k in ("baseline", "candidate", "delta", "deviation", "interval")
                if k in v
            }
            if row["protocol"] in (world_review.STUDY, world_study.STUDY):
                # Written by the controller from the measurements, not by an agent.
                row["result"] |= {"outcome": v["outcome"], "synthetic": v["synthetic"]}
                row["finding"] = world_review.finding(v)
    return row


def progress(t):
    """Where a study is, in fixed words and numbers."""
    r = t["research"]
    jobs = r["jobs"]
    now = next((j for j in jobs if j["status"] != "done"), None)
    used = sum(j["seconds"] for j in jobs if j["gpu"])
    if now and now["status"] == "running" and now["gpu"]:
        used += time.time() - now["started"]
    return dict(
        phase=r["phase"],
        data=r["config"]["data"],
        seeds=r["config"]["seeds"],
        updates=r["config"]["updates"],
        jobs_done=sum(j["status"] == "done" for j in jobs),
        jobs=len(jobs),
        job=now["label"] if now else None,
        step=now["progress"] if now else None,
        gpu_minutes_used=round(used / 60, 1),
        gpu_minutes_limit=round(r["granted"] / 60),
        # Gates of this study type are fixed sentences written by the controller.
        note=t["gate"] or r["waiting"],
    )


def submit(e, spec):
    if spec.protocol == "world_study":
        try:
            world_study.allowed(e, spec.request())
        except ValueError as problem:
            # Nothing started, so the grant stays usable.
            raise HTTPException(409, str(problem)) from None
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
    elif spec.protocol == "world_study":
        t = world_study.create(e, spec.request())
    else:
        t = research.create(e, research.Round())
    e.s.db.execute(
        "UPDATE simulation_grants SET task=? WHERE id=?", (t["id"], spec.grant_id)
    )
    e.s.log(
        t, "system", "mcp.submitted", "Queued offline study", correlation=spec.grant_id
    )
    return summary(t)
