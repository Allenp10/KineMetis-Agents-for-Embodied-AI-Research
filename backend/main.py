import asyncio
import json
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from . import experiments, memory, projects, runtime, security, studies, tools
from .engine import Engine
from .lifecycle import STOP
from .messages import Objective
from .settings import Agent, Settings
from .store import Store, clean

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def create_app(root=None, delay=0.35):
    @asynccontextmanager
    async def lifespan(app):
        nonlocal s, e, token
        directory = Path(root or os.getenv("DATA_DIR", ROOT / ".data"))
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        token = security.operator_token(directory)
        lock = sqlite3.connect(directory / "scheduler.lock", timeout=0)
        lock.execute("begin exclusive")
        s = Store(directory)
        e = Engine(s, delay)
        runner = asyncio.create_task(e.run())
        metrics = asyncio.create_task(experiments.monitor(e))
        try:
            yield
        finally:
            runner.cancel()
            metrics.cancel()
            await asyncio.gather(runner, metrics, return_exceptions=True)
            await e.experiments.close()
            s.db.close()
            lock.close()

    s = e = None
    token = ""
    app = FastAPI(
        title="KineMetis",
        docs_url=None,
        redoc_url=None,
        description="Agents for embodied AI research",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def guard(request: Request, call_next):
        h = request.headers
        if (
            not re.fullmatch(
                r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", h.get("host", "")
            )
            or len(h.getlist("host")) != 1
            or len(h.getlist("origin")) > 1
            or (
                h.get("sec-fetch-site") in ("cross-site", "same-site")
                and not (
                    request.method == "GET"
                    and request.url.path in ("/", "/docs")
                    and h.get("sec-fetch-mode") == "navigate"
                )
            )
            or (h.get("origin") and h["origin"] != "http://" + h["host"])
            or (request.method != "GET" and h.get("x-control") != "1")
        ):
            return JSONResponse({"detail": "Local requests only"}, 403)
        if len(h.getlist("authorization")) != 1 or not security.authorized(
            h.get("authorization", ""), token
        ):
            return JSONResponse(
                {"detail": "Operator sign-in required"},
                401,
                headers={
                    "WWW-Authenticate": 'Basic realm="KineMetis"',
                    "Cache-Control": "no-store",
                },
            )
        response = await call_next(request)
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
            )
        return response

    @app.exception_handler(RequestValidationError)
    async def malformed(req, exc):
        return JSONResponse(
            {
                "detail": "Invalid fields: "
                + clean(", ".join(str(x["loc"][-1]) for x in exc.errors() if x["loc"]))
            },
            422,
        )

    @app.put("/api/settings")
    async def settings(cfg: Settings):
        if cfg.execution == "host" and not security.host_enabled():
            raise HTTPException(403, "Host commands are disabled on this server")
        if any(
            not security.provider_allowed(a.provider, a.url)
            for a in (cfg.worker, cfg.supervisor)
        ):
            raise HTTPException(
                403,
                "Provider blocked by server policy. Check hosted access or the trusted compatible endpoint.",
            )
        raw = cfg.model_dump(mode="json")
        if clean(raw) != raw:
            raise HTTPException(400, "Remove credentials from settings")
        if (
            e.jobs
            or e.experiments.jobs
            or any(t["state"] not in STOP for t in s.tasks.values())
        ):
            raise HTTPException(409, "Pause running tasks first")
        for t in s.tasks.values():
            if t.pop("grant", None):
                s.put("task", t)
        e.config = raw
        s.level = e.config["logging"]
        s.put("settings", {"id": "main", "value": e.config})
        s.log(None, "human", "settings", "Configuration saved")
        return e.config

    @app.exception_handler(ValueError)
    async def invalid(req, exc):
        return JSONResponse({"detail": "Check task state and inputs"}, 400)

    def task(key):
        if key not in s.tasks:
            raise HTTPException(404)
        return s.tasks[key]

    @app.get("/api/runtime")
    async def local_capabilities():
        return await runtime.capabilities()

    @app.get("/api/state")
    async def state():
        return dict(
            sources=list(projects.available()),
            cartpole=runtime.rl_available(),
            studies=studies.summaries(e),
            tasks=sorted(s.tasks.values(), key=lambda t: t["created"]),
            events=s.events(latest=True, limit=120),
            health=e.health,
            experiments=list(e.experiments.records.values()),
            config=e.config,
            usage=s.all("usage"),
            memory=s.all("memory"),
            tools=e.catalog(),
            capabilities={
                role: Agent(**e.config[role]).capabilities
                for role in ["worker", "supervisor"]
            },
        )

    @app.post("/api/tasks")
    async def create(o: Objective):
        return e.create(o)

    @app.post("/api/tasks/{key}/{command}")
    async def control(key: str, command: str, body: dict):
        t = task(key)
        if command == "approve" and (
            not t.get("call") or body.get("call") != t["call"]
        ):
            raise HTTPException(409, "Stale approval. Inspect the pending operation.")
        e.control(t, command, body.get("message", ""))
        return t

    @app.put("/api/memory")
    async def edit_memory(body: dict):
        if (
            not isinstance(body.get("text"), str)
            or not isinstance(body.get("scope"), str)
            or (body.get("id") is not None and not isinstance(body["id"], str))
        ):
            raise ValueError
        return memory.save(
            s, None, body["text"], body["scope"], "operator", body.get("id")
        )

    @app.put("/api/tasks/{key}")
    async def edit(key: str, o: Objective):
        t = task(key)
        if (
            t.get("standalone")
            or t["state"] not in STOP
            or t["state"] in ("COMPLETED", "CANCELLED")
        ):
            raise HTTPException(409, "Pause task first")

        def check(k, seen):
            if k in seen:
                raise ValueError
            node = task(k)
            for d in node["dependencies"] + (
                [node["parent"]] if node["parent"] else []
            ):
                check(d, seen | {k})

        for d in o.dependencies + ([o.parent] if o.parent else []):
            check(d, {key})
        replan = any(
            getattr(o, k) != t[k] for k in ["objective", "criteria", "demo", "assignee"]
        )
        t.update(clean(o.model_dump(exclude={"source"})))
        if replan:
            t.update(
                state="PAUSED", resume="CREATED", step=0, round=0, gate="", call=None
            )
        s.log(t, "human", "edit", "Task updated", values=o.model_dump())
        return t

    @app.get("/api/files/{key}")
    async def files(key: str, name: str = "", download: bool = False):
        t = task(key)
        root = s.folder(t)
        if not name:
            return tools.files(root)
        p = tools.existing_file(root, name)
        if p is None:
            raise HTTPException(404)
        if p.suffix.lower() in (
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".mp4",
            ".webm",
            ".pt",
            ".pth",
            ".zip",
            ".bin",
            ".safetensors",
        ):
            return FileResponse(
                p,
                filename=p.name
                if download
                or p.suffix.lower()
                not in (".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm")
                else None,
                headers={
                    "X-Content-Type-Options": "nosniff",
                    "Content-Security-Policy": "default-src 'none'",
                },
            )
        return PlainTextResponse(
            clean(tools.read(p, 1000000)),
            headers={"Content-Disposition": "attachment"} if download else {},
        )

    @app.post("/api/experiments")
    async def start(spec: experiments.Spec):
        return {"id": studies.enqueue(e, spec)}

    @app.post("/api/studies")
    async def study(body: studies.Study):
        return studies.create(e, body)

    @app.post("/api/experiments/{key}/cancel")
    async def cancel(key: str):
        if e.experiments.records.get(key, {}).get("state") not in ("RUNNING", "QUEUED"):
            raise HTTPException(409)
        e.experiments.cancel(key)
        return {"id": key}

    @app.get("/api/events")
    async def events(after: int = 0, task: str | None = None):
        return s.events(after, 1000, task)

    @app.get("/api/live")
    async def live(request: Request, after: int = 0):
        async def stream():
            cursor = int(request.headers.get("last-event-id", after))
            while True:
                for ev in s.events(cursor):
                    cursor = ev["id"]
                    yield f"id: {cursor}\ndata: {json.dumps(ev)}\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream")

    dist = ROOT / "frontend/dist"
    if dist.exists():

        @app.get("/docs", include_in_schema=False)
        async def api_reference():
            if not (dist / "reference.html").is_file():
                raise HTTPException(
                    503, "Rebuild the dashboard to install the local API reference."
                )
            return FileResponse(dist / "reference.html")

        app.mount("/", StaticFiles(directory=dist, html=True))
    return app


app = create_app()
