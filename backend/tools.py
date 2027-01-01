import asyncio
import difflib
import os
import re
from urllib.parse import urlsplit

import httpx

from . import memory
from .process import run
from .security import host_enabled
from .store import clean

registry = {}
COMMANDS = frozenset(
    {
        "command",
        "python",
        "pytest",
        "lint",
        "format",
        "venv",
        "packages",
        "git",
        "experiment",
    }
)


def plugin(name, signature, approval=False):
    def register(handler):
        registry[name] = (signature, approval, handler)
        return handler

    return register


def enabled(e, name):
    if name in e.config["disabled"]:
        return False
    mode = e.config["execution"]
    return (
        name not in COMMANDS or mode == "docker" or (mode == "host" and host_enabled())
    )


def catalog(e):
    return {
        **{k: v[0] for k, v in registry.items() if enabled(e, k)},
        "submit": "{}",
    }


def gate(e, t, a):
    if a.tool not in registry or not enabled(e, a.tool):
        raise PermissionError
    return (
        registry[a.tool][1]
        or a.tool in e.config["require_approval"]
        or (a.tool == "validate" and t["approval"])
        or (
            a.tool == "write"
            and path(e.s.folder(t), a.args["path"]).exists()
            and (
                a.args.get("path") not in t["changed"]
                or read(path(e.s.folder(t), a.args["path"]), 250001)
                != t.get("backups", {}).get(a.args["path"], {}).get("after")
            )
        )
    )


async def execute(e, t, a):
    if gate(e, t, a) and (not t.get("call") or t.get("grant") != t["call"]):
        raise PermissionError
    return await registry[a.tool][2](e, t, e.s.folder(t), a.tool, **a.args)


def validate_name(name: str) -> None:
    if (
        not name
        or "\x00" in name
        or "\\" in name
        or ":" in name
        or name.startswith("/")
        or any(
            not p
            or p.startswith(".")
            or p.endswith((" ", "."))
            or re.match(r"(?i)^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", p)
            for p in name.split("/")
        )
    ):
        raise ValueError("Restricted path")


def path(root, name):
    validate_name(name)
    p = root / name
    if (
        not p.resolve().is_relative_to(root)
        or p.resolve() != p
        or p.is_symlink()
        or (p.exists() and p.stat().st_nlink > 1 and p.is_file())
    ):
        raise ValueError("Restricted link")
    return p


def existing_file(root, name: str):
    """Select exact on-disk entries for previews and downloads, one level at a time."""
    validate_name(name)
    current = root
    for part in name.split("/"):
        if not current.is_dir():
            return None
        entry = next((p for p in current.iterdir() if p.name == part), None)
        if entry is None:
            return None
        current = path(root, entry.relative_to(root).as_posix())
    return current if current.is_file() else None


def files(root):
    out = []
    for base, dirs, names in os.walk(root):
        dirs[:] = [
            x
            for x in dirs
            if not x.startswith(".") and x not in ("node_modules", "__pycache__")
        ]
        for n in names:
            try:
                f = (root / base / n).relative_to(root).as_posix()
                if path(root, f).is_file():
                    out.append(f)
                if len(out) >= 1000:
                    return out
            except (ValueError, OSError):
                continue
    return sorted(out)


def read(p, n=100000):
    if not p.is_file():
        raise ValueError
    with p.open("rb") as f:
        return f.read(n).decode(errors="replace")


def file_checklist(root, objective: str) -> dict:
    """Recognize only an explicit list of simple filenames in the operator's objective."""
    lines = iter(objective.splitlines())
    for line in lines:
        if line.strip().lower() in {
            "deliverables:",
            "create the following deliverables:",
            "required files:",
        }:
            break
    else:
        return {}
    names = []
    for line in lines:
        if not line.strip():
            break
        match = re.fullmatch(
            r"[-*]\s+([a-zA-Z0-9_][\w.-]{0,100}\.[a-zA-Z0-9]+)", line.strip()
        )
        if not match or len(names) >= 20:
            return {}
        names.append(match.group(1))
    if not names:
        return {}
    present, missing = [], []
    for name in dict.fromkeys(names):
        try:
            p = path(root, name)
            ready = p.is_file() and bool(read(p, 250000).strip())
        except (OSError, ValueError):
            ready = False
        (present if ready else missing).append(name)
    return {"present": present, "missing": missing}


def evidence(e, t):
    root = e.s.folder(t)
    snapshots = {}
    for name in t["changed"][-10:]:
        p = path(root, name)
        if p.is_file():
            snapshots[name] = read(p, 4000)
    route = snapshots.get("route.txt", "")
    results = t["results"][t.get("baseline", 0) :]
    checklist = file_checklist(root, t["objective"])
    # A retry may resume an otherwise empty workspace only if every saved
    # artifact still matches a confirmed write from this task, byte for byte.
    checkpoint = []
    if checklist.get("present") and not t.get("source"):
        names = checklist["present"]
        written = {r.get("file") for r in t["results"] if r["tool"] == "write"}
        if set(names) == set(files(root)) and all(
            name in written
            and read(path(root, name), 250001)
            == t.get("backups", {}).get(name, {}).get("after")
            for name in names
        ):
            checkpoint = names
    summaries = [
        dict(
            tool=r["tool"],
            exit=r.get("exit"),
            file=r.get("file"),
            excerpt=str(r.get("stdout", r.get("text", "")))[-300:],
        )
        for r in results[:-6]
    ]
    return dict(
        **({"checkpoint": checkpoint} if checkpoint else {}),
        **({"deliverables": checklist} if checklist else {}),
        recent=[
            {
                k: v
                for k, v in r.items()
                if k
                not in ("args", "diff", "stdout", "stderr", "text", "hits", "files")
            }
            for r in results[-6:]
        ],
        latest_result=results[-1] if results else None,
        files=snapshots,
        results=results[-6:-1][::-1],
        passed=bool(results)
        and results[-1].get("exit") == 0
        and sorted(route) == sorted("RRRDDD"),
        earlier=summaries,
        dependencies=[e.s.tasks[k].get("report", "")[:1200] for k in t["dependencies"]],
    )


@plugin("list", "{}")
@plugin("search", "{query: string}")
@plugin("read", "{path: string, offset?: int}")
@plugin("paper", "{path: PDF, page?: int}", True)
async def inspect_file(e, t, root, name, **kw):
    if name == "list":
        return dict(files=files(root))
    if name == "search":
        hits = []
        for f in files(root):
            q = kw["query"].lower()
            if q in f.lower():
                hits.append(f)
            for i, line in enumerate(read(path(root, f), 50000).splitlines()):
                if q in line.lower():
                    hits.append(f"{f}:{i + 1} {line[:200]}")
                if len(hits) >= 100:
                    return dict(hits=hits)
        return dict(hits=hits)
    p = path(root, kw["path"])
    if name == "paper":
        from pypdf import PdfReader

        if p.stat().st_size > 25000000:
            raise ValueError
        page = int(kw.get("page", 1))
        text = await asyncio.to_thread(
            lambda: PdfReader(p).pages[page - 1].extract_text()
        )
        return dict(citation=f"{p.name} p.{page}", text=text[:12000])
    with p.open("rb") as f:
        f.seek(int(kw.get("offset", 0)))
        return dict(text=f.read(12000).decode(errors="replace"))


@plugin("write", "{path: string, text: string}")
@plugin("edit", "{path: string, old: string, new: string}", True)
@plugin("rollback", "{path: string}", True)
async def modify(e, t, root, name, **kw):
    f = kw["path"]
    p = path(root, f)
    if p.exists() and p.stat().st_size > 250000:
        raise ValueError
    old = read(p, 250001) if p.exists() else None
    if old is not None and (clean(old) != old or "\ufffd" in old):
        raise PermissionError
    new = kw.get("text")
    if name == "edit":
        if not old or not kw["old"] or old.count(kw["old"]) != 1:
            raise ValueError
        new = old.replace(kw["old"], kw["new"])
    if name == "rollback":
        saved = t["backups"][f]
        if old != saved["after"]:
            raise PermissionError
        new = saved["before"]
    if new is not None and (not isinstance(new, str) or len(new.encode()) > 250000):
        raise ValueError
    diff = "".join(
        difflib.unified_diff(
            (old or "").splitlines(True),
            (new or "").splitlines(True),
            "a/" + f,
            "b/" + f,
        )
    )
    t.setdefault("backups", {})[f] = dict(before=old, after=new)
    e.s.log(t, "worker", "diff", f, diff=diff)
    if new is None:
        if name != "rollback":
            raise ValueError
        p.unlink()
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(new.encode())
    t["changed"].append(f)
    return dict(file=f, diff=diff[:4000])


@plugin("validate", "{} navigation fixture only")
@plugin("command", "{argv: string[]}", True)
@plugin("python", "{args: string[]}", True)
@plugin("pytest", "{args?: string[]}", True)
@plugin("lint", "{}", True)
@plugin("format", "{}", True)
@plugin("venv", "{}", True)
@plugin("packages", "{}", True)
@plugin(
    "git", "{operation: init|status|log|diff|patch|branch|commit, value?: string}", True
)
async def terminal(e, t, root, name, **kw):
    args = kw.get("args", [])
    if name == "validate":
        p = path(root, "route.txt")
        if not p.is_file() or p.stat().st_size > 100:
            raise ValueError
    argv = {
        "command": kw.get("argv"),
        "validate": [
            "python",
            "-I",
            "-S",
            "-c",
            "s=open('route.txt').read(); print('route:',s); assert sorted(s)==sorted('RRRDDD'), 'Goal missed'",
        ],
        "python": ["python", *args],
        "pytest": ["python", "-m", "pytest", *args],
        "lint": ["python", "-m", "ruff", "check", "."],
        "format": ["python", "-m", "ruff", "format", "."],
        "venv": ["python", "-m", "venv", ".venv"],
        "packages": ["python", "-m", "pip", "list"],
    }.get(name)
    if name == "git":
        op = kw["operation"]
        v = kw.get("value", "")
        if op == "branch" and not re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_-]{0,70}", v):
            raise ValueError
        if op != "init" and not (root / ".git").is_dir():
            raise PermissionError
        argv = [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            *{
                "init": ["init"],
                "status": ["status", "--short"],
                "log": ["log", "-20", "--oneline"],
                "diff": ["diff", "--no-ext-diff"],
                "patch": ["diff", "HEAD", "--no-ext-diff"],
                "branch": ["switch", "-c", v],
                "commit": ["commit", "-am", v],
            }[op],
        ]
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(x, str) for x in argv)
    ):
        raise ValueError
    return dict(argv=argv, **await run(e, t, argv, internal=name == "validate"))


@plugin("remember", "{text: string}")
async def note(e, t, root, name, text):
    return memory.save(e.s, t, text, "worker", t["id"])


@plugin("documentation", "{url: https URL}", True)
@plugin("literature", "{query: string}", True)
async def research(e, t, root, name, url="", query=""):
    if name == "literature":
        url = "https://api.openalex.org/works"
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or u.hostname not in os.getenv("RESEARCH_HOSTS", "").split(",")
        or u.username
        or u.password
        or u.port
    ):
        raise PermissionError
    async with httpx.AsyncClient(timeout=20, trust_env=False) as c:
        async with c.stream(
            "GET", url, params={"search": query, "per_page": 5} if query else None
        ) as r:
            r.raise_for_status()
            data = b""
            async for b in r.aiter_bytes():
                data += b
                if len(data) > 500000:
                    break
            citation = str(r.url)
            memory.save(e.s, t, citation, "shared", t["id"])
            return dict(citation=citation, text=data[:12000].decode(errors="replace"))
