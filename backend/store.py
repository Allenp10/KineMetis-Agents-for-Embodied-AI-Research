import json
import logging
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path


def uid():
    return uuid.uuid4().hex[:12]


log = logging.getLogger("uvicorn.error")

SENSITIVE = re.compile(
    r"(?i)(?:km_[\w-]{43}|sk-[\w-]{8,}|gh[pousr]_[\w]{20,}|github_pat_[\w]{20,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{32,}|xox[baprs]-[\w-]{10,}"
    r"|(?:bearer|basic)\s+[a-z0-9_+./=-]{8,}"
    r"|(?:api[_-]?key|password|secret|access_token|refresh_token|client_secret)"
    r"""['"]?\s*[:=]\s*['"]?[^'"\s,;]+"""
    r"|[a-z][a-z0-9+.-]{0,20}://[^/\s:@]+:[^/\s@]+@"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z))"
)


def clean(x, secrets=None):
    if secrets is None:
        secrets = tuple(
            v
            for k, v in os.environ.items()
            if len(v) >= 6 and re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I)
        )
    if isinstance(x, dict):
        return {
            clean(k, secrets): clean(v, secrets)
            for k, v in x.items()
            if k.lower()
            not in (
                "authorization",
                "password",
                "api_key",
                "apikey",
                "access_token",
                "refresh_token",
                "private_key",
                "client_secret",
                "cookie",
                "set-cookie",
                "reasoning_content",
                "chain_of_thought",
            )
        }
    if isinstance(x, list):
        return [clean(v, secrets) for v in x]
    if not isinstance(x, str):
        return x
    for v in secrets:
        x = x.replace(v, "[redacted]")
    return SENSITIVE.sub("[redacted]", x)


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(exist_ok=True, parents=True)
        self.session = uid()
        self.level = "INFO"
        self.db = sqlite3.connect(self.root / "control.db", check_same_thread=False)
        self.db.execute("pragma journal_mode=wal")
        for f in sorted(Path(__file__).with_name("migrations").glob("*.sql")):
            version = int(f.stem)
            if version > self.db.execute("pragma user_version").fetchone()[0]:
                self.db.executescript(
                    f"BEGIN;\n{f.read_text()}\nPRAGMA user_version={version}; COMMIT;"
                )
        self.tasks = {t["id"]: t for t in self.all("task")}

    def all(self, kind):
        return [
            json.loads(r[0])
            for r in self.db.execute(
                "select data from records where kind=? order by rowid desc", (kind,)
            )
        ]

    def put(self, kind, obj):
        self.db.execute(
            "insert or replace into records values(?,?,?)",
            (kind, obj["id"], json.dumps(clean(obj))),
        )

    def log(self, t, agent, kind, message, **data):
        event = clean(
            dict(
                at=time.time(),
                session=self.session,
                project=self.root.name,
                task=t["id"] if t else None,
                agent=agent,
                type=kind,
                message=message,
                correlation=data.pop("correlation", None)
                or (t or {}).get("call")
                or uid(),
                **data,
            )
        )
        with self.db:
            if t:
                t["updated"] = event["at"]
                if kind != "warning":
                    t.pop("stalled", None)
                self.put("task", t)
            row = self.db.execute(
                "insert into journal(body) values(?)", (json.dumps(event),)
            )
        severity = (
            logging.ERROR
            if "error" in kind
            else logging.WARNING
            if kind in ("warning", "retry", "interrupted")
            else logging.INFO
        )
        if severity >= getattr(logging, self.level):
            log.log(
                severity,
                json.dumps(
                    dict(
                        id=row.lastrowid,
                        **{
                            k: event[k]
                            for k in ("session", "task", "agent", "type", "correlation")
                        },
                    )
                ),
            )

    def events(self, after=0, limit=500, task=None, latest=False):
        sql = "select seq,body from journal where seq>?"
        args = [after]
        if task:
            sql += " and json_extract(body,'$.task')=?"
            args.append(task)
        if latest:
            sql += " order by seq desc"
        rows = [
            dict(id=i, **json.loads(x))
            for i, x in self.db.execute(sql + " limit ?", (*args, limit))
        ]
        return rows[::-1] if latest else rows

    def folder(self, t):
        p = self.root / "work" / t["id"]
        p.mkdir(parents=True, exist_ok=True)
        if p.resolve() != p:
            raise ValueError("Workspace link")
        return p
