import json
import re
import time
from typing import Literal, Protocol

from pydantic import Field, field_validator

from .messages import Strict
from .store import clean, uid

Scope = Literal["worker", "supervisor", "shared", "project"]
Origin = Literal["all", "operator", "task"]


class Note(Strict):
    id: str | None = Field(None, max_length=128)
    scope: Scope
    text: str = Field(min_length=1, max_length=8000)
    reference: str | None = Field(None, max_length=128)

    @field_validator("text")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Blank note")
        return value.strip()


def lookup(s, key):
    row = s.db.execute(
        "SELECT data FROM records WHERE kind='memory' AND id=?", (key,)
    ).fetchone()
    if not row:
        raise ValueError("Unknown note")
    return json.loads(row[0])


def edit(s, note):
    reference = note.reference
    if note.id is not None:
        old = lookup(s, note.id)
        if old["source"] != "operator":
            raise ValueError("Use a linked note for a task result")
        reference = old.get("reference")
    if reference is not None and lookup(s, reference)["source"] == "operator":
        raise ValueError("Only task summaries may be referenced")
    return save(
        s, None, note.text, note.scope, "operator", key=note.id, reference=reference
    )


def page(s, query="", scope=None, origin="all", offset=0, limit=24):
    sql = "SELECT data FROM records WHERE kind='memory'"
    params = []
    if scope:
        sql += " AND json_extract(data,'$.scope')=?"
        params.append(scope)
    if origin != "all":
        sql += (
            " AND json_extract(data,'$.source')"
            + ("=" if origin == "operator" else "!=")
            + "'operator'"
        )
    for term in query.lower().split()[:12]:
        sql += " AND instr(lower(json_extract(data,'$.text')||' '||json_extract(data,'$.source')||' '||id),?)>0"
        params.append(term)
    sql += " ORDER BY json_extract(data,'$.at') DESC,id DESC LIMIT ? OFFSET ?"
    rows = [json.loads(r[0]) for r in s.db.execute(sql, (*params, limit + 1, offset))]
    return {"items": rows[:limit], "more": len(rows) > limit}


class Ranker(Protocol):
    def score(self, query: str, text: str) -> float: ...


class Keywords:
    def score(self, query, text):
        words = set(re.findall(r"\w{3,}", query.lower()))
        terms = set(re.findall(r"\w{3,}", text.lower()))
        return len(words & terms)


def recall(s, t, role, ranker=None):
    ranker = ranker or Keywords()
    notes = [
        m
        for m in s.all("memory")
        if m["scope"] in ("project", "shared", role) and m["text"]
    ]
    ranked = sorted(
        ((ranker.score(t["objective"], m["text"][:800]), m) for m in notes),
        key=lambda pair: pair[0],
        reverse=True,
    )
    return [
        dict(id=m["id"], text=m["text"][:800], source=m["source"])
        for score, m in ranked[:4]
        if score > 0
    ]


def save(s, t, text, scope, source, key=None, reference=None):
    if scope not in ("worker", "supervisor", "shared", "project"):
        raise ValueError
    m = clean(
        dict(
            id=key or uid(),
            scope=scope,
            reference=reference,
            source_task=lookup(s, reference)["source"] if reference else None,
            source=source,
            text=text[:8000],
            at=time.time(),
        )
    )
    s.put("memory", m)
    s.log(
        t,
        "human" if source == "operator" else "system",
        "memory",
        "Memory saved",
        note=m,
    )
    return m
