import asyncio
import json
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from . import (
    accounting,
    arm_study,
    benchmarks,
    campaign,
    catalog,
    evidence,
    experiments,
    gateway,
    memory,
    projects,
    registry,
    research,
    runtime,
    security,
    studies,
    tools,
    world,
    world_review,
    world_study,
)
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
        if cfg.budget_revision != e.config["budget_revision"]:
            raise HTTPException(409, "Budget changed. Reload settings first.")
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
        changes = {
            key: raw[key]
            for key in ("limits", "project_tokens", "project_dollars")
            if raw[key] != e.config[key]
        }
        if changes:
            raw["budget_revision"] += 1
            s.log(
                None,
                "human",
                "budget.changed",
                "Settings spending limits",
                changes=changes,
                revision=raw["budget_revision"],
            )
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

    @app.get("/api/budget")
    async def budget(task_id: str | None = None):
        return accounting.balances(e, task(task_id) if task_id else None)

    @app.get("/api/budget/compute")
    async def compute_usage(
        task_id: str | None = None, limit: int = Query(30, ge=1, le=200)
    ):
        if task_id is not None:
            task(task_id)
        return e.meter.summary(task_id, limit)

    @app.get("/api/budget/audit")
    async def budget_audit(limit: int = Query(30, ge=1, le=200)):
        return accounting.audit(s, limit)

    @app.patch("/api/budget")
    async def budget_update(change: accounting.Change):
        return accounting.update(e, change)

    @app.patch("/api/budget/tasks/{key}")
    async def task_budget(key: str, change: accounting.TaskChange):
        t = task(key)
        if (
            t["state"] not in ("PAUSED", "BUDGET_EXCEEDED", "WAITING_FOR_HUMAN")
            or t.get("benchmark")
            or t.get("standalone")
            or key in e.jobs
        ):
            raise HTTPException(409, "Pause a model task first")
        values = change.model_dump(exclude_none=True)
        if not values:
            raise ValueError
        if change.tokens is not None:
            t["budget"] = change.tokens
        if change.dollars is not None:
            t["dollars"] = change.dollars
        s.log(t, "human", "budget.changed", "Task limits updated", changes=values)
        return accounting.balances(e, t)

    @app.get("/api/gateway/tasks")
    async def gateway_tasks():
        return {
            "tasks": [
                gateway.summary(t)
                for t in sorted(
                    s.tasks.values(), key=lambda x: x["created"], reverse=True
                )[:25]
            ]
        }

    @app.get("/api/gateway/tasks/{key}")
    async def gateway_task(key: str):
        return gateway.summary(task(key))

    @app.post("/api/gateway/studies")
    async def gateway_study(spec: gateway.Grant):
        return gateway.submit(e, spec)

    @app.get("/api/runtime")
    async def local_capabilities():
        info = await runtime.capabilities()
        return {**info, **{p: True for p in e.keys}, "session_keys": list(e.keys)}

    @app.post("/api/providers/{provider}/models")
    async def models(provider: catalog.Hosted, body: catalog.Lookup):
        return await catalog.discover(e, provider, body)

    @app.delete("/api/providers/{provider}/key")
    async def forget(provider: catalog.Hosted):
        if e.jobs or e.experiments.jobs:
            raise HTTPException(
                409, "Wait for active work to finish before removing a key."
            )
        e.keys.pop(provider, None)
        return {"removed": True}

    @app.get("/api/state")
    async def state():
        recent = memory.page(s)
        return dict(
            research_version=2,
            balances=accounting.balances(e),
            compute=e.meter.summary(),
            negotiation_enabled=True,
            simulation=benchmarks.capabilities(),
            sources=list(projects.available()),
            cartpole=runtime.rl_available(),
            studies=studies.summaries(e),
            tasks=sorted(s.tasks.values(), key=lambda t: t["created"]),
            events=s.events(latest=True, limit=120),
            health=e.health,
            experiments=list(e.experiments.records.values()),
            config=e.config,
            usage=s.all("usage"),
            memory=recent["items"],
            memory_more=recent["more"],
            tools=e.catalog(),
            capabilities={
                role: Agent(**e.config[role]).capabilities
                for role in ["worker", "supervisor"]
            },
        )

    @app.post("/api/tasks")
    async def create(o: Objective):
        return e.create(o)

    @app.post("/api/reach-studies")
    async def reach_study(spec: arm_study.Request):
        return arm_study.enqueue(e, spec)

    @app.post("/api/benchmarks")
    async def benchmark(spec: benchmarks.Benchmark):
        return benchmarks.enqueue(e, spec)

    @app.get("/api/benchmarks/{key}/inspection")
    async def inspect_interruption(key: str):
        t = task(key)
        b = t.get("benchmark", {})
        if b.get("config", {}).get("mode") != "libero" or t["state"] not in (
            "WAITING_FOR_HUMAN",
            "FAILED",
            "CANCELLED",
        ):
            raise HTTPException(409, "Only stopped GPU evaluations can be inspected")
        return benchmarks.inspect_interruption(s.root / "work" / t["id"], b)

    @app.get("/api/benchmarks/{key}/bundle")
    async def simulation_bundle(key: str):
        t = s.tasks.get(key)
        if not t or not t.get("benchmark"):
            raise HTTPException(404, "Unknown simulation")
        try:
            data = await asyncio.to_thread(evidence.simulation_bundle, s, t)
        except (ValueError, KeyError, TypeError, OSError, ArithmeticError, IndexError):
            raise HTTPException(
                409, "Simulation incomplete or evidence changed. Export blocked."
            ) from None
        return Response(
            data,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="simulation-{t["id"]}.zip"'
            },
        )

    @app.get("/api/benchmarks/{key}/video")
    async def benchmark_video(key: str):
        t = s.tasks.get(key, {})
        b = t.get("benchmark", {})
        sha = b.get("result", {}).get("video_sha256")
        if not sha or t.get("state") != "COMPLETED":
            raise HTTPException(404, "No episode recording")
        try:
            raw = benchmarks.video_bytes(s.folder(t), b["config"]["task_id"])
            if benchmarks.digest(raw) != sha:
                raise ValueError
        except (OSError, ValueError):
            raise HTTPException(409, "Recording missing or changed") from None
        return Response(
            raw,
            media_type="video/mp4",
            headers={"Content-Disposition": 'inline; filename="episode.mp4"'},
        )

    @app.get("/api/policies")
    async def policies(offset: int = Query(0, ge=0, le=10000000), mode: str = ""):
        return registry.page(s, offset, mode=mode)

    @app.get("/api/policies/{key}")
    async def policy_file(key: str):
        try:
            name, data = registry.verified_file(s, key)
        except KeyError:
            raise HTTPException(404, "Policy not found") from None
        except (ValueError, OSError):
            raise HTTPException(
                409, "Checkpoint changed or missing. Download blocked."
            ) from None
        return Response(
            data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/api/research/{key}/bundle")
    async def research_bundle(key: str):
        t = s.tasks.get(key)
        if not t or not t.get("research"):
            raise HTTPException(404, "Unknown research task")
        try:
            data = evidence.bundle(e, t)
        except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError):
            raise HTTPException(
                409, "Study incomplete or evidence changed. Export blocked."
            ) from None
        return Response(
            data,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="research-{t["id"]}.zip"'
            },
        )

    @app.post("/api/research")
    async def start_research(spec: research.Round):
        try:
            return research.create(e, spec)
        except PermissionError:
            raise HTTPException(
                403, "Check model access, API keys and the round spending limit."
            ) from None

    @app.post("/api/tasks/{key}/{command}")
    async def control(key: str, command: str, body: dict):
        t = task(key)
        if command == "approve" and (
            not t.get("call") or body.get("call") != t["call"]
        ):
            raise HTTPException(409, "Stale approval. Inspect the pending operation.")
        e.control(t, command, body.get("message", ""))
        return t

    def forecasts(study):
        """The page's own forecasts, or those of one finished study."""
        try:
            return world_study.place(e, study) if study else None
        except KeyError:
            raise HTTPException(404, "No finished study with this ID") from None

    @app.get("/api/world-model")
    async def world_model(study: str | None = None):
        place = forecasts(study)
        try:
            export, sha = await asyncio.to_thread(world.read, place)
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None
        # Older files lack some fields. Leave those out instead of sending empty ones.
        shown = export.model_dump(exclude_none=True) if export else None
        return {"ready": bool(export), "export": shown, "sha256": sha}

    @app.post("/api/world-model/review")
    async def review_world_model():
        try:
            return world_review.create(e)
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None

    @app.get("/api/world-model/studies")
    async def world_study_options():
        return {
            "available": world_study.available(),
            "options": world_study.options(),
        }

    @app.post("/api/world-model/studies/preview")
    async def preview_world_study(spec: world_study.Request):
        try:
            return world_study.preview(spec)
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None

    @app.post("/api/world-model/studies")
    async def start_world_study(spec: world_study.Request):
        try:
            return world_study.create(e, spec)
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None

    @app.get("/api/world-model/campaigns")
    async def world_campaign_rules():
        return {"rules": campaign.RULES}

    @app.post("/api/world-model/campaigns/preview")
    async def preview_world_campaign(spec: campaign.Request):
        try:
            return campaign.preview(e, spec)
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None

    @app.post("/api/world-model/campaigns")
    async def start_world_campaign(spec: campaign.Request):
        try:
            return campaign.create(e, spec)
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None

    @app.get("/api/world-model/files/{name}")
    async def world_model_file(name: str, study: str | None = None):
        place = forecasts(study)
        try:
            raw, kind = await asyncio.to_thread(world.file, name, place)
        except KeyError:
            raise HTTPException(404, "Unknown forecast file") from None
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None
        return Response(raw, media_type=kind)

    @app.get("/api/memory")
    async def list_memory(
        q: str = Query("", max_length=180),
        scope: memory.Scope | None = None,
        origin: memory.Origin = "all",
        offset: int = Query(0, ge=0, le=10_000_000),
    ):
        return memory.page(s, q, scope, origin, offset)

    @app.put("/api/memory")
    async def edit_memory(body: memory.Note):
        return memory.edit(s, body)

    @app.put("/api/tasks/{key}")
    async def edit(key: str, o: Objective):
        t = task(key)
        if (
            t.get("standalone")
            or t.get("benchmark")
            or t.get("research")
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
        if t.get("counter") and not o.negotiate:
            raise HTTPException(409, "Resolve the pending counterproposal first.")
        replan = any(
            o.model_dump()[k] != t.get(k)
            for k in ["objective", "criteria", "demo", "assignee", "evaluation"]
        )
        budget_changed = (o.budget, o.dollars) != (t["budget"], t["dollars"])
        t.update(clean(o.model_dump(exclude={"source"})))
        if budget_changed:
            s.log(
                t,
                "human",
                "budget.changed",
                "Task limits updated",
                changes={"tokens": o.budget, "dollars": o.dollars},
            )
        if replan:
            t.pop("counter", None)
            t.pop("revision_direction", None)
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
            return [n for n in tools.files(root) if not world_study.hidden(t, n)]
        p = None
        if not world_study.hidden(t, name):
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
