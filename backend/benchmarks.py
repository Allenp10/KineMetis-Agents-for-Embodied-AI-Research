"""Fixed simulation runners. Only operator requests can schedule these jobs."""

import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path, PureWindowsPath
from statistics import mean
from typing import Literal

from pydantic import Field

from . import memory, process, tools
from .messages import Objective, Strict
from .settings import ROOT
from .store import clean, uid
from .verification import digest

PYTHON = (
    ROOT / ".venv-sim" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)
SCRIPTS = ROOT / "examples/simulation"
NAMES = {
    "reach": "MuJoCo · Two-link reach",
    "probe": "LIBERO · Environment check",
    "libero": "SmolVLA · LIBERO Spatial",
}
MIN_FREE = 4096


class Benchmark(Strict):
    mode: Literal["reach", "probe", "libero"]
    seed: int = Field(42, ge=0, le=2147483647)
    trials: int = Field(4, ge=1, le=10)
    damping: float = Field(2.5, ge=0.05, le=8)
    task_id: int = Field(0, ge=0, le=9)
    confirm: bool = False


class EpisodeReceipt(Strict):
    seed: int = Field(strict=True, ge=0, le=2147483647)
    task_id: int = Field(strict=True, ge=0, le=9)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


STAGES = {
    "checks": "Checking Python, CUDA and graphics",
    "weights": "Verifying cached model files",
    "imports": "Loading LeRobot",
    "environment": "Preparing LIBERO",
    "policy": "Loading SmolVLA",
    "episode": "Running the episode",
    "recording": "Saving the recording",
    "evidence": "Checking episode evidence",
}


def milestone(e, t, text, stream):
    b = t["benchmark"]
    if stream != "stdout" or t["state"] != "RUNNING" or b["config"]["mode"] == "reach":
        return
    for line in text.splitlines():
        if not line.startswith("km.stage "):
            continue
        key = line[9:]
        if key not in STAGES or (
            b["config"]["mode"] == "probe" and key not in ("checks", "weights")
        ):
            continue
        steps = b.setdefault("milestones", [])
        if steps and list(STAGES).index(key) <= list(STAGES).index(steps[-1]["key"]):
            continue
        b["phase"] = STAGES[key]
        steps.append(dict(key=key, label=b["phase"], at=time.time()))
        e.s.log(t, "system", "milestone", b["phase"])


def capabilities():
    return dict(
        reach=PYTHON.is_file(),
        reach_study=PYTHON.is_file(),
        probe=bool(shutil.which("wsl.exe"))
        if os.name == "nt"
        else sys.platform == "linux",
        libero=os.getenv("KINEMETIS_ALLOW_LIBERO") == "1",
        min_free=MIN_FREE,
    )


def wsl_path(p):
    path = PureWindowsPath(p)
    if not path.is_absolute() or not re.fullmatch("[a-zA-Z]:", path.drive):
        raise ValueError
    return "/mnt/" + path.drive[0].lower() + "/" + "/".join(path.parts[1:])


def command(spec, root):
    if spec.mode == "reach":
        return [
            str(PYTHON),
            "-I",
            str(SCRIPTS / "reach.py"),
            str(spec.seed),
            str(spec.trials),
            str(spec.damping),
        ]
    script = SCRIPTS / "libero_runner.py"
    argv = [
        "/usr/bin/env",
        "-i",
        "PATH=/usr/bin:/bin",
        "/usr/bin/timeout",
        "-k",
        "5",
        "120" if spec.mode == "probe" else "1800",
        "/usr/bin/python3",
        "-I",
        wsl_path(script) if os.name == "nt" else str(script),
        spec.mode,
        str(spec.seed),
        str(spec.task_id),
    ]
    if os.name == "nt":
        return [
            str(Path(os.environ["SystemRoot"]) / "System32/wsl.exe"),
            "-d",
            "Ubuntu",
            "--cd",
            wsl_path(root),
            "--exec",
            *argv,
        ]
    return argv


def enqueue(e, spec):
    caps = capabilities()
    if not caps[spec.mode] or (spec.mode != "reach" and not caps["probe"]):
        raise ValueError("Runner unavailable")
    if spec.mode == "libero" and not spec.confirm:
        raise ValueError("Confirm GPU evaluation")
    if spec.mode == "reach" and spec.damping == 0.45:
        raise ValueError("Use different gains")
    title = NAMES[spec.mode]
    if spec.mode != "probe":
        title += f" · seed {spec.seed}"
    return e.create(
        Objective(objective=title, dollars=0, assignee="human"),
        benchmark={"config": spec.model_dump(), "phase": "Queued"},
    )


def load(root, name):
    path = tools.existing_file(root, name)
    if not path or path.stat().st_size > 1000000:
        raise ValueError("Missing result")
    raw = path.read_bytes()
    return json.loads(raw), digest(raw)


def reach_result(root, spec, output):
    data, sha = load(root, "trajectories.json")
    if (
        sha != json.loads(output.strip().splitlines()[-1])["sha256"]
        or data["seed"] != spec.seed
        or data["damping"] != spec.damping
        or len(data["trials"]) != spec.trials
        or data["version"] != "3.3.7"
    ):
        raise ValueError("Trial mismatch")
    rows = []
    rng = random.Random(spec.seed)
    for trial in data["trials"]:
        a, b = rng.uniform(-1, 1), rng.uniform(0.45, 1.9)
        goal = [0.4 * fn(a) + 0.3 * fn(a + b) for fn in (math.cos, math.sin)]
        if not math.dist(goal, trial["goal"]) < 1e-8:
            raise ValueError
        row = {}
        for arm in ("baseline", "candidate"):
            trace = trial[arm]
            if len(trace) != 101 or trace[0][:2] != [0, 0]:
                raise ValueError
            distances = []
            for shoulder, elbow, x, y in trace:
                tip = [
                    0.4 * fn(shoulder) + 0.3 * fn(shoulder + elbow)
                    for fn in (math.cos, math.sin)
                ]
                if not math.dist(tip, (x, y)) < 1e-6:
                    raise ValueError("Kinematics mismatch")
                distances.append(1000 * math.dist(tip, goal))
            row[arm] = dict(
                final=distances[-1],
                mean=mean(distances),
                settled=max(distances[-11:]) <= 20,
            )
        rows.append(row)
    scores = {
        k: mean(row[k]["mean"] for row in rows) for k in ("baseline", "candidate")
    }
    delta = scores["baseline"] - scores["candidate"]
    return dict(
        **scores,
        improvement=delta,
        rows=rows,
        sha256=sha,
        mujoco=data["version"],
        python=data["python"],
        summary=f"Mean tip error over {len(rows)} matched targets changed from {scores['baseline']:.2f} to {scores['candidate']:.2f} mm. Reduction {delta:+.2f} mm.",
    )


def video_path(task_id):
    return f"evaluation/videos/libero_spatial_{task_id}/eval_episode_0.mp4"


def video_bytes(root, task_id):
    file = tools.existing_file(root, video_path(task_id))
    if not file or file.stat().st_size > 32_000_000:
        raise ValueError("No episode video")
    raw = file.read_bytes()
    if raw[4:8] != b"ftyp":
        raise ValueError("Invalid video")
    return raw


def libero_result(root, spec):
    data, sha = load(root, "evaluation/eval_info.json")
    (row,) = data["per_task"]
    if row["task_group"] != "libero_spatial" or row["task_id"] != spec.task_id:
        raise ValueError
    (ok,) = row["metrics"]["successes"]
    if type(ok) not in (bool, int) or ok not in (0, 1):
        raise ValueError
    ok = bool(ok)
    for part in (row, data["overall"]):
        if (
            type(part["n_episodes"]) is not int
            or type(part["n_success"]) is not int
            or type(part["pc_success"]) not in (int, float)
            or part["n_episodes"] != 1
            or part["n_success"] != int(ok)
            or part["pc_success"] != 100 * int(ok)
        ):
            raise ValueError("Episode totals disagree")
    try:
        video_sha256 = digest(video_bytes(root, spec.task_id))
    except (ValueError, OSError):
        video_sha256 = None
    return dict(
        success=ok,
        video_sha256=video_sha256,
        sha256=sha,
        summary=f"LIBERO Spatial task {spec.task_id} · {int(ok)} of 1 episodes succeeded. One episode cannot establish benchmark performance.",
    )


class Inspection(Strict):
    status: Literal["no_launch", "no_record", "unconfirmed", "inconsistent", "matched"]
    summary: str


def checked_episode(root, spec, info):
    receipt = EpisodeReceipt.model_validate(info["completed"])
    measurement = libero_result(root, spec)
    if (receipt.seed, receipt.task_id, receipt.sha256) != (
        spec.seed,
        spec.task_id,
        measurement["sha256"],
    ):
        raise ValueError("Episode receipt mismatch")
    return measurement


def inspect_interruption(root, b):
    """Read a stopped run without executing code, promoting its result or changing state."""
    try:
        if not b.get("source"):
            return Inspection(
                status="no_launch", summary="The controller recorded no runner launch."
            )
        with tools.path(root, "runner.py").open("rb") as f:
            if digest(f.read(1_000_001)) != b["source"]:
                raise ValueError
        if not tools.existing_file(root, "evaluation/eval_info.json"):
            return Inspection(
                status="no_record",
                summary="No episode result was saved. The outcome is unknown.",
            )
        if not tools.existing_file(root, "readiness.json"):
            return Inspection(
                status="unconfirmed",
                summary="An episode file exists without a runner receipt.",
            )
        info, _ = load(root, "readiness.json")
        if "completed" not in info:
            return Inspection(
                status="unconfirmed",
                summary="An episode file exists without a runner receipt.",
            )
        spec = Benchmark.model_validate(b["config"])
        checked_episode(root, spec, info)
        return Inspection(
            status="matched",
            summary="The runner receipt matches the episode file. The controller did not confirm process exit. Inspect the files before deciding whether another run is needed.",
        )
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError, IndexError):
        return Inspection(
            status="inconsistent",
            summary="The saved runner or evidence failed verification.",
        )


def uses_gpu(t):
    """A managed GPU job that is running now."""
    world = t.get("world")
    return t.get("active") and (
        t.get("benchmark", {}).get("config", {}).get("mode") == "libero"
        or (world and world["phase"] == "Work" and not world["config"]["practice"])
    )


def gpu_reason(e, free=MIN_FREE, own=None):
    gpu = e.health.get("gpu")
    if not gpu or time.time() - e.health.get("at", 0) > 10:
        return "Waiting for a current GPU reading"
    if gpu[2] - gpu[1] < free:
        return f"Waiting for {free} MiB free on GPU 0"
    if any(uses_gpu(t) for t in e.s.tasks.values() if t is not own):
        return "Waiting for the GPU evaluation slot"
    return ""


async def tick(e, t):
    b = t["benchmark"]
    spec = Benchmark.model_validate(b["config"])
    if spec.mode == "libero":
        if (
            not capabilities()["libero"]
            or not spec.confirm
            or b.get("session") != e.s.session
        ):
            t.update(
                gate="GPU launch requires fresh approval. Cancel and submit a new benchmark."
            )
            return e.move(t, "WAITING_FOR_HUMAN")
        reason = gpu_reason(e)
        if reason:
            if b["phase"] != reason:
                b["phase"] = reason
                e.s.log(t, "system", "capacity", reason)
            return
    with e.meter.track(t, spec.mode, gpu=spec.mode == "libero"):
        await _execute(e, t, b, spec)


async def _execute(e, t, b, spec):
    t.update(active=True, call=uid())
    b.update(phase="Running", started=time.time())
    e.move(t, "RUNNING")
    root = e.s.folder(t)
    argv = command(spec, root)
    script = SCRIPTS / ("reach.py" if spec.mode == "reach" else "libero_runner.py")
    raw = script.read_bytes()
    b["source"] = digest(raw)
    e.s.log(
        t, "system", "intent", NAMES[spec.mode], config=b["config"], source=b["source"]
    )
    with tools.path(root, "runner.py").open("xb") as f:
        f.write(raw)
    try:
        result = await process.run(
            e,
            t,
            argv,
            emit=lambda text, stream: milestone(e, t, text, stream),
            internal=True,
            timeout=1820 if spec.mode == "libero" else 145,
        )
        if t["state"] == "CANCELLED":
            return
        if digest(script.read_bytes()) != b["source"]:
            raise ValueError
        if spec.mode == "reach":
            if result["exit"]:
                raise ValueError
            measurement = reach_result(root, spec, result["stdout"])
            b["model_sha256"] = digest(tools.path(root, "arm.xml").read_bytes())
        else:
            info, b["readiness_sha256"] = load(root, "readiness.json")
            required = {
                "assets",
                "scenes",
                "environment",
                "policy",
                "revision",
                "python312",
                "lerobot071",
                "libero",
                "mujoco",
                "cuda",
                "egl",
            }
            checks = {k: info["checks"].get(k) is True for k in sorted(required)}
            checks["revision"] = checks["revision"] and bool(
                re.fullmatch(r"[0-9a-f]{40}", info.get("revision", ""))
            )
            b["checks"] = checks
            b["versions"] = clean(info["versions"])
            for key, length in (
                ("policy_sha256", 64),
                ("vision_revision", 40),
                ("scene_revision", 40),
            ):
                if key in info and re.fullmatch(
                    "[0-9a-f]{" + str(length) + "}", info[key]
                ):
                    b[key] = info[key]
            if info.get("failure") in {
                "memory",
                "codec",
                "rendering",
                "dependency",
                "cache",
                "files",
                "cuda",
                "cameras",
                "arguments",
                "evaluation",
            }:
                b["failure"] = info["failure"]
            if checks["revision"]:
                b["revision"] = info["revision"]
            ready = all(checks.values())
            if spec.mode == "probe" and result["exit"] == 0:
                measurement = dict(
                    ready=ready,
                    summary="Prerequisites detected."
                    if ready
                    else "Setup incomplete. No policy was evaluated.",
                )
            elif ready and result["exit"] == 0:
                measurement = checked_episode(root, spec, info)
            else:
                raise ValueError
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        ArithmeticError,
        MemoryError,
        RuntimeError,
    ):
        b.update(phase="Stopped", seconds=time.time() - b["started"])
        t.update(
            active=False,
            error="Runner or evidence check failed. "
            + ("Check " + b["failure"] + ". " if "failure" in b else "")
            + "Inspect prerequisites and history before starting a new job.",
        )
        return e.move(t, "FAILED")
    b.update(result=measurement, phase="Finished", seconds=result.get("seconds"))
    t["report"] = (
        "# "
        + t["objective"]
        + "\n\n"
        + measurement["summary"]
        + "\n\n"
        + (
            "Both controllers used the same targets. Scored using forward kinematics at 20 ms intervals for two seconds. Lower is better. Settled means within 20 mm throughout the final 200 ms."
            if spec.mode == "reach"
            else "Simulation only. LIBERO results are checked against per-episode counts, without independent policy replay."
        )
        + "\n\n"
        + "~~~json\n"
        + json.dumps(b, indent=2)
        + "\n~~~"
    )
    if spec.mode != "probe":
        memory.save(
            e.s,
            t,
            t["objective"] + " · " + measurement["summary"],
            "shared",
            t["id"],
            key=t["id"],
        )
    t.update(active=False, call=None)
    e.move(t, "COMPLETED")
