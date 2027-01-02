"""Narrow controller interface for the local MCP process."""

import sqlite3
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import Field, model_validator

from . import arm_study, research, world_review, world_study
from . import campaign as campaigns
from .messages import Strict


class Grant(Strict):
    grant_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{8,64}$")
    protocol: Literal["reach", "grid", "world_study", "world_campaign"]
    # The operator fixes everything about these two. The agent cannot send any of it.
    study: world_study.Request | None = None
    campaign: campaigns.Request | None = None

    @model_validator(mode="after")
    def complete(self):
        needed = {"world_study": self.study, "world_campaign": self.campaign}
        if any((self.protocol == k) != bool(v) for k, v in needed.items()):
            raise ValueError(
                "World model studies and campaigns need their own options, and nothing else has any"
            )
        if self.study:
            self.study.settings()
        return self


def summary(t):
    # Never send free-form prompts, evidence files, model output or credentials.
    row = {k: t[k] for k in ("id", "state", "tokens", "cost", "created")}
    b = t.get("benchmark", {})
    row["protocol"] = b.get("config", {}).get("mode") or (
        t["research"].get("study", "grid") if t.get("research") else "task"
    )
    if row["protocol"] == world_study.STUDY:
        row["study"] = progress(t)
    if row["protocol"] == campaigns.STUDY:
        row["campaign"] = campaigns.progress(t)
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
        elif row["protocol"] == campaigns.STUDY:
            row["finding"] = t["research"]["finding"]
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
                row["result"] |= {
                    k: v[k] for k in ("outcome", "horizon", "synthetic") if k in v
                }
                row["finding"] = world_review.finding(v, world_review.role(t))
    return row


def progress(t):
    """Where a study is, in fixed words and numbers."""
    r = t["research"]
    jobs = r["jobs"]
    now = next((j for j in jobs if j["status"] != "done"), None)
    about = r.get("about", {})  # The first studies did not save this.
    used = sum(j["seconds"] for j in jobs if j["gpu"])
    if now and now["status"] == "running" and now["gpu"]:
        used += time.time() - now["started"]
    return dict(
        phase=r["phase"],
        data=r["config"]["data"],
        models=about.get("models"),
        shared=about.get("shared"),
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
    try:
        if spec.protocol == "world_study":
            world_study.allowed(e, spec.study)
        elif spec.protocol == "world_campaign":
            campaigns.allowed(e, spec.campaign)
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
        t = world_study.create(e, spec.study)
    elif spec.protocol == "world_campaign":
        t = campaigns.create(e, spec.campaign)
    else:
        t = research.create(e, research.Round())
    e.s.db.execute(
        "UPDATE simulation_grants SET task=? WHERE id=?", (t["id"], spec.grant_id)
    )
    e.s.log(
        t, "system", "mcp.submitted", "Queued offline study", correlation=spec.grant_id
    )
    return summary(t)
