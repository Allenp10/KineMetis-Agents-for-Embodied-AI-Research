"""The sole scheduler for model steps and simulation slots."""

import asyncio
import time

from . import benchmarks, campaign, studies
from .lifecycle import STOP


async def run(engine):
    try:
        while True:
            engine.meter.checkpoint(engine.health)
            studies.dispatch(engine)
            campaign.dispatch(engine)
            if time.time() - engine.last_watch > 10:
                engine.last_watch = time.time()
                for t in engine.s.tasks.values():
                    if t["state"] in STOP:
                        continue
                    current = t.get("benchmark", {})
                    loading = (
                        t["active"]
                        and current.get("phase") == benchmarks.STAGES["imports"]
                    )
                    if time.time() - t["updated"] > (
                        600 if loading else 120
                    ) and not t.get("stalled"):
                        t["stalled"] = True
                        engine.s.log(
                            t,
                            "system",
                            "warning",
                            "LeRobot has been loading for ten minutes. Inspect the running process."
                            if loading
                            else "No progress for two minutes. Inspect dependencies and running processes.",
                        )
                    if t["active"] or t.get("experiment"):
                        role = (
                            "supervisor"
                            if t["state"] in ("PLANNING", "WAITING_FOR_REVIEW")
                            else "worker"
                        )
                        t["heartbeat"] = time.time()
                        t["heartbeat_role"] = role
            candidates = sorted(
                list(engine.s.tasks.values()),
                key=lambda t: (-t["priority"], t["created"]),
            )
            for t in candidates:
                k = t["id"]
                if len(engine.jobs) >= engine.config["concurrency"]:
                    break
                if (
                    t.get("standalone")
                    or campaign.belongs(t)
                    or k in engine.jobs
                    or t["state"] in STOP
                    or any(
                        engine.s.tasks[d]["state"] != "COMPLETED"
                        for d in t["dependencies"]
                    )
                ):
                    continue
                if t.get("experiment"):
                    record = engine.experiments.records[t["experiment"]]
                    if record["state"] == "RUNNING":
                        continue
                    t["results"].append(
                        {
                            k: record.get(k)
                            for k in [
                                "id",
                                "config",
                                "state",
                                "checkpoints",
                                "exit",
                            ]
                        }
                        | dict(tool="metrics", last=record["metrics"][-3:])
                    )
                    t.pop("experiment")
                    engine.s.log(t, "worker", "metrics", record["state"])
                if t.get("benchmark", {}).get("config", {}).get("mode") == "libero":
                    if t["benchmark"].get("session") == engine.s.session and t[
                        "benchmark"
                    ]["phase"] == benchmarks.gpu_reason(engine):
                        continue
                job = asyncio.create_task(engine.tick(t))
                engine.jobs[k] = job
                job.add_done_callback(lambda _, key=k: engine.jobs.pop(key, None))
            await asyncio.sleep(engine.delay)
    finally:
        jobs = list(engine.jobs.values())
        for j in jobs:
            j.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
