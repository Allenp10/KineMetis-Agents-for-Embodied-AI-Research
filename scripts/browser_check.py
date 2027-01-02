"""Exercise a disposable loopback controller without touching the operator database."""

import asyncio
import json
import os
import socket
import sys
import tempfile
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


async def check(directory):
    from world_fixture import fake_jobs, write

    from backend.main import create_app

    forecasts = Path(directory) / "world-model"
    write(forecasts)
    os.environ["WORLD_MODELS_DIR"] = str(forecasts)
    # A study on the page runs every step except the real training. One try of the useless idea
    # looks better by luck, so the page has to show a result that does not hold.
    fake_jobs(setattr, Path(directory) / "behavior.json")
    lucky = json.dumps({"export-1@13": "better"})
    (Path(directory) / "behavior.json").write_text(lucky)
    for role in ("WORKER", "SUPERVISOR"):
        os.environ[role + "_PROVIDER"] = "mock"
        os.environ[role + "_MODEL"] = "offline"
        os.environ.pop(role + "_URL", None)
    for key in list(os.environ):
        if (
            key.endswith("_API_KEY")
            or key.startswith("KINEMETIS_")
            or key in ("PROJECTS_DIR", "RESEARCH_HOSTS")
        ):
            os.environ.pop(key, None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(directory, 0.04), log_level="warning", access_log=False
            )
        )
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    raise RuntimeError("Controller unavailable")
                await asyncio.sleep(0.05)
            proc = await asyncio.create_subprocess_exec(
                "node",
                "frontend/tests/e2e.cjs",
                "--demo",
                "--exercise",
                cwd=ROOT,
                env={
                    **os.environ,
                    "CHECK_PORT": str(port),
                    "CHECK_DIR": str(directory),
                },
            )
            return await proc.wait()
        finally:
            server.should_exit = True
            await task


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".test-browser-", dir=ROOT) as directory:
        sys.exit(asyncio.run(check(directory)))
