import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
import time
from typing import Literal

import psutil
from pydantic import Field

from . import registry, runtime, tools, verification
from .messages import Strict
from .process import run
from .settings import ROOT
from .store import clean, uid


class Spec(Strict):
    name: str = Field("GridWorld · Q-learning", min_length=1, max_length=150)
    seed: int = Field(42, ge=0)
    episodes: int = Field(400, ge=10, le=2000000)
    alpha: float = Field(0.3, gt=0, le=1)
    delay: float = Field(0.08, ge=0, le=5)
    dataset: str = "GridWorld v1"
    rounds: int = Field(3, ge=1, le=100)
    mode: Literal["grid", "cartpole", "train", "evaluate"] = "grid"
    argv: list[str] = []
    timeout: int = Field(3600, ge=2, le=604800)


async def monitor(e):
    while True:
        gpu = None
        if shutil.which("nvidia-smi"):
            try:
                out = await asyncio.to_thread(
                    subprocess.check_output,
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    stderr=-3,
                    timeout=3,
                )
                gpu = list(map(int, out.decode().splitlines()[0].split(",")))
            except Exception:
                pass
        ram = psutil.virtual_memory()
        e.health = dict(
            cpu=psutil.cpu_percent(),
            ram=ram.percent,
            gb=round(ram.total / 2**30, 1),
            gpu=gpu,
            at=time.time(),
        )
        await asyncio.sleep(2)


class Experiments:
    def __init__(self, e):
        self.e = e
        self.jobs = {}
        self.records = {r["id"]: r for r in e.s.all("experiment")}
        for r in self.records.values():
            if r["state"] == "RUNNING" or (
                r["state"] == "QUEUED"
                and e.s.tasks[r["task"]]["state"] == "WAITING_FOR_TOOL"
            ):
                r.update(state="INTERRUPTED", end=time.time())
                t = e.s.tasks[r["task"]]
                self.save(t, r, "Interrupted · reconcile before restarting")
                if t.get("experiment") == r["id"] and t["state"] not in (
                    "CANCELLED",
                    "COMPLETED",
                ):
                    t.update(
                        gate="Inspect interrupted experiment and process before retrying"
                    )
                    e.move(t, "WAITING_FOR_HUMAN")

    def save(self, t, r, msg):
        self.e.s.put("experiment", r)
        self.e.s.log(t, r["agent"], "experiment", msg, correlation=r["id"])

    def start(self, t, spec, agent="human", key=None):
        if len(self.jobs) >= self.e.config["concurrency"]:
            raise ValueError("Capacity")
        key = key or uid()
        root = self.e.s.folder(t)
        script = ROOT / "examples/gridworld.py"
        argv = spec.argv
        if spec.mode in ("grid", "cartpole"):
            if spec.mode == "cartpole":
                if (
                    not runtime.rl_available()
                    or agent != "human"
                    or not t.get("standalone")
                ):
                    raise PermissionError(
                        "CartPole needs its dedicated environment and operator launch"
                    )
                script = ROOT / "examples/cartpole/train_ppo.py"
                argv = [
                    str(runtime.rl_python()),
                    "-I",
                    "-u",
                    str(script),
                    "--seed",
                    str(spec.seed),
                    "--rounds",
                    str(spec.rounds),
                ]
            else:
                argv = [
                    sys.executable,
                    "-I",
                    "-S",
                    str(script),
                    str(spec.seed),
                    str(spec.episodes),
                    str(spec.alpha),
                    str(spec.delay),
                    "runs/" + key,
                ]
            folder = tools.path(root, "runs/" + key)
            folder.mkdir(parents=True)
            script_hash = hashlib.sha256(script.read_bytes()).hexdigest()
            (folder / "source.py").write_bytes(script.read_bytes())
        else:
            if not argv:
                raise ValueError
            script_hash = {
                f: hashlib.sha256(tools.path(root, f).read_bytes()).hexdigest()
                for f in tools.files(root)
                if f.endswith((".py", ".cpp", ".yaml"))
                and tools.path(root, f).stat().st_size < 1000000
            }
        r = clean(
            dict(
                id=key,
                task=t["id"],
                study=t.get("study"),
                agent=agent,
                config=spec.model_dump(),
                state="RUNNING",
                start=time.time(),
                metrics=[],
                checkpoints=[],
                source=script_hash,
                log="",
                gpu=None,
            )
        )
        self.records[key] = r
        t["experiment"] = key
        self.save(t, r, spec.name + " started")
        job = asyncio.create_task(self.train(t, r, argv))
        self.jobs[key] = job

        def done(future):
            self.jobs.pop(key, None)
            if future.cancelled() and r["state"] == "RUNNING":
                r.update(state="CANCELLED", end=time.time())
                self.save(t, r, "Cancelled before process start")
                if t.get("standalone") and t["state"] != "CANCELLED":
                    self.e.move(t, "CANCELLED")

        job.add_done_callback(done)
        return key

    def cancel(self, key):
        if key in self.jobs:
            self.jobs[key].cancel()
        elif key in self.records and self.records[key]["state"] == "QUEUED":
            r = self.records[key]
            t = self.e.s.tasks[r["task"]]
            r.update(state="CANCELLED", end=time.time())
            self.save(t, r, "Cancelled before launch")
            if t["state"] != "CANCELLED":
                self.e.move(t, "CANCELLED", "human")

    async def train(self, t, r, argv):
        with self.e.meter.track(t, r["config"]["mode"], r["id"], experiment=r):
            await self._train(t, r, argv)

    async def _train(self, t, r, argv):
        e = self.e
        buffer = ""

        def emit(text, kind):
            nonlocal buffer
            r["log"] = (r["log"] + text)[-12000:]
            if kind != "stdout":
                return
            buffer = (buffer + text)[-50000:]
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                try:
                    m = json.loads(line)
                    if not isinstance(m, dict) or type(m.get("step")) not in (
                        int,
                        float,
                    ):
                        continue
                    json.dumps(m, allow_nan=False)
                    if m.get("checkpoint"):
                        cp = tools.path(e.s.folder(t), m["checkpoint"])
                        if cp.is_file():
                            r["checkpoints"].append(
                                dict(
                                    path=m["checkpoint"],
                                    bytes=cp.stat().st_size,
                                    step=m["step"],
                                    **(
                                        {
                                            "sha256": hashlib.sha256(
                                                cp.read_bytes()
                                            ).hexdigest()
                                        }
                                        if r["config"]["mode"] in ("grid", "cartpole")
                                        and cp.stat().st_size <= 32_000_000
                                        else {}
                                    ),
                                )
                            )
                    r["metrics"] = (r["metrics"] + [m])[-2000:]
                    r.update(gpu=e.health.get("gpu"), ram=e.health.get("ram"))
                    e.s.put("experiment", r)
                    e.s.db.commit()
                except (ValueError, TypeError, AttributeError, OSError):
                    continue

        try:
            result = await run(
                e,
                t,
                argv,
                emit,
                r["config"]["mode"] in ("grid", "cartpole"),
                r["config"]["timeout"],
                r["id"],
            )
            r.update(
                state="COMPLETED" if result["exit"] == 0 else "FAILED",
                exit=result["exit"],
            )
            if r["state"] == "COMPLETED" and r["config"]["mode"] == "cartpole":
                r["holdout"] = verification.cartpole(e.s.folder(t), r)
        except asyncio.CancelledError:
            r["state"] = "CANCELLED"
        except Exception as ex:
            r.update(state="FAILED", error=type(ex).__name__)
        finally:
            r["end"] = time.time()
            registry.register(e.s, t, r)
            self.save(t, r, r["config"]["name"] + " · " + r["state"])
            if t.get("standalone") and t["state"] != "CANCELLED":
                if r["state"] == "COMPLETED":
                    e.finish(t, "Standalone simulation finished")
                else:
                    e.move(t, r["state"])

    async def close(self):
        pending = list(self.jobs.values())
        for j in pending:
            j.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


@tools.plugin("grid", "{seed?: int, episodes?: int, alpha?: float}")
@tools.plugin(
    "experiment",
    "{mode: train|evaluate, name: string, argv: string[], seed: int, dataset: string, timeout: seconds}. Emit JSONL with step, reward, loss, evaluation, checkpoint.",
    True,
)
async def launch(e, t, root, tool, **kw):
    if tool == "grid":
        kw["mode"] = "grid"
    return dict(experiment=e.experiments.start(t, Spec(**kw), agent="worker"))
