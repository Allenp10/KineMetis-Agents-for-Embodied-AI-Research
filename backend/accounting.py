import json
import time

from pydantic import Field

from .messages import Strict
from .settings import Limits, Settings


class Change(Strict):
    project: Limits | None = None
    daily: Limits | None = None
    worker: Limits | None = None
    supervisor: Limits | None = None


class TaskChange(Strict):
    tokens: int | None = Field(None, ge=1, strict=True)
    dollars: float | None = Field(None, ge=0, strict=True)


def measure(raw, prompt, answer, rates):
    # A malformed usage block must not release the reserved amount or give credit.
    if not isinstance(raw, dict):
        raw = {}

    def count(value, default=None):
        return value if type(value) is int and 0 <= value <= 10**12 else default

    def details(primary, alternate):
        values = raw.get(primary) or raw.get(alternate)
        return values if isinstance(values, dict) else {}

    i = count(raw.get("input_tokens", raw.get("prompt_tokens")))
    o = count(raw.get("output_tokens", raw.get("completion_tokens")))
    estimated = i is None or o is None
    if i is None:
        i = (len(prompt.encode()) + 2) // 3
    if o is None:
        o = (len(answer.encode()) + 2) // 3
    cached = min(
        i,
        count(
            raw.get("prompt_cache_hit_tokens")
            or details("input_tokens_details", "prompt_tokens_details").get(
                "cached_tokens"
            ),
            0,
        ),
    )
    reasoning = count(
        details("output_tokens_details", "completion_tokens_details").get(
            "reasoning_tokens"
        ),
        0,
    )
    cost = ((i - cached) * rates[0] + cached * rates[1] + o * rates[2]) / 1e6
    return dict(
        input=i,
        output=o,
        cached=cached,
        reasoning=reasoning,
        tokens=max(count(raw.get("total_tokens"), 0), i + o),
        cost=cost,
        estimated=estimated,
    )


def balances(e, task=None):
    """All accounting reads run synchronously on the scheduler event loop."""
    day = int(time.time() // 86400) * 86400
    cfg = e.config
    limits = {
        "project": {"tokens": cfg["project_tokens"], "dollars": cfg["project_dollars"]},
        **cfg["limits"],
    }
    if task:
        limits["task"] = {"tokens": task["budget"], "dollars": task["dollars"]}
    out = {
        scope: {
            key: dict(limit=value, used=0, reserved=0) for key, value in cap.items()
        }
        for scope, cap in limits.items()
    }

    def add(scope, tokens, cost, kind="used"):
        out[scope]["tokens"][kind] += tokens
        out[scope]["dollars"][kind] += cost

    for t in e.s.tasks.values():
        add("project", t["tokens"], t["cost"])
    if task:
        add("task", task["tokens"], task["cost"])
    for role, today, tokens, cost in e.s.db.execute(
        """
        SELECT json_extract(data,'$.agent'), json_extract(data,'$.at')>=?,
               SUM(json_extract(data,'$.tokens')), SUM(json_extract(data,'$.cost'))
        FROM records WHERE kind='usage' GROUP BY 1,2
    """,
        (day,),
    ):
        if role in ("worker", "supervisor"):
            add(role, tokens or 0, cost or 0)
        if today:
            add("daily", tokens or 0, cost or 0)
    for key, h in e.holds.items():
        for scope in ("project", "daily", h["agent"]):
            add(scope, h["tokens"], h["cost"], "reserved")
        if task and key == task["id"]:
            add("task", h["tokens"], h["cost"], "reserved")
    for scope in out.values():
        for b in scope.values():
            b["remaining"] = (
                None if b["limit"] is None else b["limit"] - b["used"] - b["reserved"]
            )
    return dict(day_start_utc=day, revision=cfg["budget_revision"], scopes=out)


def check(e, t, role, amount=0, cost=0):
    totals = balances(e, t)["scopes"]
    for name in ("task", "project", "daily", role):
        for key, n in (("tokens", amount), ("dollars", cost)):
            b = totals[name][key]
            if b["limit"] is None:
                continue
            if n > b["remaining"]:
                t["gate"] = f"{name} {key} limit exceeded"
                e.s.log(
                    t,
                    "system",
                    "budget.blocked",
                    t["gate"],
                    scope=name,
                    metric=key,
                    requested=n,
                    remaining=b["remaining"],
                )
                raise OverflowError
            if n and b["remaining"] - n <= b["limit"] * 0.2:
                e.s.log(t, "system", "warning", f"Approaching {name} {key} limit")


def reserve(e, t, amount, cost, role):
    check(e, t, role, amount, cost)
    e.holds[t["id"]] = dict(tokens=amount, cost=cost, agent=role)


def update(e, change):
    cfg = Settings.model_validate(e.config)
    changes = change.model_dump(exclude_unset=True)
    if not changes:
        raise ValueError
    for scope, values in changes.items():
        if not values:
            raise ValueError
        for key, value in values.items():
            if scope == "project":
                if value is None:
                    raise ValueError
                setattr(cfg, "project_" + key, value)
            else:
                setattr(getattr(cfg.limits, scope), key, value)
    cfg.budget_revision += 1
    raw = Settings.model_validate(cfg.model_dump()).model_dump(mode="json")
    e.s.put("settings", {"id": "main", "value": raw})
    e.s.log(
        None,
        "human",
        "budget.changed",
        "Updated spending limits",
        changes=changes,
        revision=cfg.budget_revision,
    )
    e.config = raw
    return balances(e)


def audit(s, limit):
    changes = [
        dict(id=i, **json.loads(raw))
        for i, raw in s.db.execute(
            """
        SELECT seq, body FROM journal WHERE json_extract(body,'$.type') IN
        ('budget.changed','budget.blocked') ORDER BY seq DESC LIMIT ?
    """,
            (limit,),
        )
    ]
    fields = (
        "id",
        "agent",
        "task",
        "at",
        "model",
        "tokens",
        "cost",
        "estimated",
        "retry",
    )
    rows = [
        json.loads(raw)
        for (raw,) in s.db.execute(
            "SELECT data FROM records WHERE kind='usage' ORDER BY rowid DESC LIMIT ?",
            (limit,),
        )
    ]
    return dict(events=changes, usage=[{k: r.get(k) for k in fields} for r in rows])
