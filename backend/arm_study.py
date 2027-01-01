"""A bounded study owned by the regular scheduler, with no model execution rights."""

import asyncio
import json
import time
from pathlib import Path

from pydantic import Field

from . import arm_protocol as protocol
from . import benchmarks, memory, process, tools
from .messages import Objective, Strict
from .settings import ROOT
from .store import uid


class Request(Strict):
    seed: int = Field(20261230, ge=0, le=2147483647)
    budget: int = Field(312, ge=216, le=408)


class Receipt(Strict):
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


SOURCES = {
    "runner.py": benchmarks.SCRIPTS / "reach.py",
    "replicate.py": Path(protocol.__file__),
    "requirements.txt": ROOT / "configs/sim-py312.txt",
    "LICENSE": ROOT / "LICENSE",
    "NOTICE": ROOT / "NOTICE",
}
LABELS = {
    "screen": "Screen shared damping",
    "challenge": "Double the outer link mass",
    "correct": "Tune shoulder and elbow separately",
    "confirm": "Test the locked gains on fresh targets",
    "replicate": "Replicate on disjoint targets",
}
GUIDE = r"""# Reproduce the reach study

Extract this archive into a writable directory. Run from that directory in PowerShell with Python 3.12. The dependency installation may require network access. No API key or GPU is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -I replicate.py
```

On Linux use python3.12 to create the environment and .venv/bin/python for both subsequent commands. Python 3.12.14 and MuJoCo 3.3.7 were used for the initial study.

The default command runs all five stages, creates a unique replication directory, and compares the final decision and both fresh-set mean reductions with the archive to within 0.00001 mm. Exact raw SHA-256 matches can vary by runtime. For a new study on different targets, append --seed 81347. This reruns selection too. It does not require the same winner.

For use from a KineMetis checkout with the simulation environment already installed, run its .venv-sim Python with -I and the full path to this replicate.py. Only use scripts from a trusted source. SHA256SUMS is an unsigned integrity list.
"""


def encode(obj):
    return json.dumps(obj, indent=2, allow_nan=False).encode()


def enqueue(e, spec):
    if not benchmarks.PYTHON.is_file():
        raise ValueError("Install the CPU simulation environment")
    plan = protocol.design(spec.seed, spec.budget)
    return e.create(
        Objective(objective=protocol.QUESTION, dollars=0, assignee="human"),
        benchmark=dict(
            config=dict(mode="reach_study", **spec.model_dump()),
            plan=plan,
            phase="Planned",
            history=[],
            milestones=[],
            hashes={},
            session=e.s.session,
        ),
    )


def write(root, b, name, raw):
    with tools.path(root, name).open("xb") as f:
        f.write(raw)
    b["hashes"][name] = protocol.digest(raw)


def read(root, name):
    with tools.path(root, name).open("rb") as f:
        raw = f.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Oversized study file")
    return raw


def check_sources(b):
    for name, path in SOURCES.items():
        if protocol.digest(path.read_bytes()) != b["hashes"][name]:
            raise ValueError("Study source changed")


def review(root, b):
    """Reconstruct each choice from previous evidence only."""
    plan = protocol.design(b["config"]["seed"], b["config"]["budget"])
    if plan != b["plan"]:
        raise ValueError("Plan mismatch")
    history = []
    metrics = []
    for stage in protocol.STAGES:
        job = protocol.next_batch(plan, history)
        if read(root, stage + "-intent.json") != encode(job):
            raise ValueError("Intent mismatch")
        raw = read(root, stage + ".json")
        if protocol.digest(raw) != b["hashes"][stage + ".json"]:
            raise ValueError("Batch changed")
        outcome, rows = protocol.analyze(plan, job, raw)
        history.append(outcome)
        metrics.extend(dict(stage=stage, **row) for row in rows)
    if history != b["history"] or len({x["python"] for x in history}) != 1:
        raise ValueError("Review mismatch")
    verdict = protocol.conclusion(plan, history)
    return verdict, {
        "metrics.csv": protocol.csv_bytes(metrics),
        "report.md": protocol.report(plan, history, verdict).encode(),
        "results.json": encode(dict(history=history, result=verdict)),
    }


def bundle_files(root, b):
    expected = set(SOURCES) | {
        "protocol.json",
        "metrics.csv",
        "report.md",
        "results.json",
        "README.md",
    }
    for stage in protocol.STAGES:
        expected.update([stage + ".json", stage + "-intent.json"])
    if expected != set(b["hashes"]):
        raise ValueError("Unexpected manifest")
    files = {}
    for name in sorted(expected):
        raw = read(root, name)
        if protocol.digest(raw) != b["hashes"][name]:
            raise ValueError("Changed evidence")
        files[name] = raw
    verdict, products = review(root, b)
    if verdict != b["result"] or any(products[k] != files[k] for k in products):
        raise ValueError("Publication mismatch")
    return files


async def tick(e, t):
    b = t["benchmark"]
    root = e.s.folder(t)
    plan = b["plan"]
    t.update(active=True, call=uid())
    b.update(started=time.time(), phase="Register protocol")
    e.move(t, "RUNNING")
    try:
        e.s.log(t, "system", "intent", "Register paired reach protocol", plan=plan)
        write(root, b, "protocol.json", encode(plan))
        for name, path in SOURCES.items():
            write(root, b, name, path.read_bytes())
        write(root, b, "README.md", GUIDE.encode())
        async with asyncio.timeout(180):
            for stage, label in LABELS.items():
                check_sources(b)
                job = protocol.next_batch(plan, b["history"])
                t["call"] = uid()
                b.update(phase=label)
                b["milestones"].append(dict(key=stage, label=label, at=time.time()))
                e.s.log(
                    t,
                    "system",
                    "intent",
                    label,
                    job=job,
                    runner=b["hashes"]["runner.py"],
                )
                write(root, b, stage + "-intent.json", encode(job))
                response = await process.run(
                    e,
                    t,
                    [
                        str(benchmarks.PYTHON),
                        "-I",
                        str(SOURCES["runner.py"]),
                        "--batch",
                        json.dumps(job),
                    ],
                    internal=True,
                    timeout=60,
                )
                if t["state"] == "CANCELLED":
                    return
                check_sources(b)
                if response["exit"]:
                    raise ValueError("Simulation failed")
                raw = read(root, stage + ".json")
                receipt = Receipt.model_validate_json(response["stdout"])
                if protocol.digest(raw) != receipt.sha256:
                    raise ValueError("Invalid runner receipt")
                result, _ = protocol.analyze(plan, job, raw)
                b["hashes"][stage + ".json"] = receipt.sha256
                b["history"].append(result)
                e.s.log(
                    t,
                    "system",
                    "verified",
                    label,
                    rollouts=result["rollouts"],
                    gains=result["winner"],
                    sha256=receipt.sha256,
                )
            b["phase"] = "Recheck evidence"
            e.s.log(
                t, "system", "intent", "Reconstruct comparisons and write local report"
            )
            verdict, products = await asyncio.to_thread(review, root, b)
            if t["state"] == "CANCELLED":
                return
            check_sources(b)
            for name, raw in products.items():
                write(root, b, name, raw)
            b["result"] = verdict
            await asyncio.to_thread(bundle_files, root, b)
            if t["state"] == "CANCELLED":
                return
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        AttributeError,
        IndexError,
        RuntimeError,
        MemoryError,
        protocol.ElementTree.ParseError,
    ):
        b.pop("result", None)
        b.update(phase="Stopped", seconds=time.time() - b["started"])
        t.update(
            active=False,
            gate="Study stopped during simulation or verification. Inspect the recorded stages. No batch was retried.",
        )
        return e.move(t, "WAITING_FOR_HUMAN")
    b.update(phase="Finished", seconds=time.time() - b["started"])
    t["report"] = products["report.md"].decode()
    memory.save(
        e.s,
        t,
        protocol.QUESTION + " " + verdict["summary"],
        "shared",
        t["id"],
        key=t["id"],
    )
    t.update(active=False, call=None)
    e.move(t, "COMPLETED")
