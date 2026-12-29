import re
import time
from typing import Protocol

from .store import clean, uid


class Ranker(Protocol):
    def score(self, query: str, text: str) -> float: ...


class Keywords:
    def score(self, query, text):
        words = set(re.findall(r"\w{3,}", query.lower()))
        return sum(w in text.lower() for w in words)


def recall(s, t, role, ranker=None):
    ranker = ranker or Keywords()
    notes = [
        m
        for m in s.all("memory")
        if m["scope"] in ("project", "shared", role) and m["text"]
    ]
    notes.sort(key=lambda m: ranker.score(t["objective"], m["text"]), reverse=True)
    return [dict(text=m["text"][:800], source=m["source"]) for m in notes[:4]]


def save(s, t, text, scope, source, key=None):
    if scope not in ("worker", "supervisor", "shared", "project"):
        raise ValueError
    m = clean(
        dict(
            id=key or uid(),
            scope=scope,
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
