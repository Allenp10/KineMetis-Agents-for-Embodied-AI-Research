"""Runs one job of a study and reports to the controller through printed lines.

    python -m worldmodel.job JOB.json

The controller writes the job file before it starts the job. The file holds the settings, the
hash of this code, the hash of the prepared data and the hash of every earlier output. A job
refuses to run if any of them differ. Lines that start with "km." are the only output that the
controller reads. They carry numbers, hashes and fixed words, never error text.
"""

import json
import os
import re
import sys
import threading
import time
import traceback
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from worldmodel import code_digest
from worldmodel.datasets import DATASETS
from worldmodel.prepare import Changed, Diverged, Hot, checked, sha256


class Busy(RuntimeError):
    """Another process still holds the lock."""


def tell(kind, **data):
    """One line in one write, so the heartbeat never lands inside another message."""
    line = f"km.{kind} {json.dumps(data)}\n" if data else f"km.{kind}\n"
    try:
        os.write(1, line.encode())
    except OSError:
        # KineMetis has gone. Stop now, so no orphan keeps the GPU busy.
        os._exit(9)


def beat(seconds=2):
    def loop():
        while True:
            time.sleep(seconds)
            tell("alive")

    threading.Thread(target=loop, daemon=True).start()


@contextmanager
def alone(path, wait=30):
    """Hold a lock for the whole job. Waits for a stopped copy to finish dying."""
    import fcntl

    with open(path, "w") as file:
        for _ in range(wait * 2):
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.5)
        else:
            raise Busy
        yield


def check(job, at):
    """The prepared data is complete, unchanged and free of test recordings."""
    if at.about.synthetic:
        from worldmodel import synthetic

        at.data.mkdir(parents=True, exist_ok=True)
        with alone(at.data.with_suffix(".lock")):
            synthetic.write(at.data, job["data"])
    manifest = json.loads((at.data / "manifest.json").read_text())
    demos = manifest["demos"]
    for kind, end in (("frames", "npz"), ("features", "npy")):
        if {p.name for p in (at.data / kind).iterdir()} != {
            f"{n}.{end}" for n in demos
        }:
            raise Changed(f"Unexpected or missing {kind}.")
        for name, record in demos.items():
            if sha256(at.data / kind / f"{name}.{end}") != record[f"{kind}_sha256"]:
                raise Changed(f"{name}.{end} changed.")
    count = {
        s: sum(r["split"] == s for r in demos.values()) for s in ("train", "validation")
    }
    if sum(count.values()) != len(demos) or min(count.values()) < 2:
        raise Changed("Only training and validation recordings may be prepared.")
    if not at.about.synthetic:
        contract = json.loads((at.data / "contract.json").read_text())
        if not contract["passed"] or any(
            contract[k] != manifest[k]
            for k in ("split_digest", "demonstrations_sha256")
        ):
            raise Changed("The robot data checks did not pass for these recordings.")
    facts = {
        "training": count["train"],
        "validation": count["validation"],
        "frames": sum(r["steps"] for r in demos.values()),
        "python": sys.version.split()[0],
        "torch": version("torch"),
    }
    return {"manifest.json": at.data / "manifest.json"}, facts


def train(job, at):
    from worldmodel import dynamics

    keys = ("data", "arm", "seed", "updates", "manifest", "code")
    path = dynamics.train(
        dynamics.Data(at.data, at.about.device),
        at.folder,
        job["arm"],
        job["seed"],
        job["updates"],
        at.about.scale,
        json.dumps({k: job[k] for k in keys}, sort_keys=True),
        job["resume"],
        tell,
    )
    return {path.name: path}, {}


def forecast(job, at):
    import shutil

    from worldmodel import dynamics

    # The finished models are recorded by now, so their step checkpoints can go.
    for arm in dynamics.ARMS:
        shutil.rmtree(at.folder / f"{arm}-{job['seed']}", ignore_errors=True)
    data = dynamics.Data(at.data, at.about.device)
    made = dynamics.forecast(data, at.folder, job["seed"], at.about.scale, tell)
    return {p.name: p for p in made}, {}


def score(job, at):
    from worldmodel import seeds

    path = seeds.combine_runs(at.folder, job["seeds"])
    return {path.name: path}, {}


def recheck(job, at):
    from worldmodel import verify

    wrong = verify.check_result(at.data, at.folder, job["seeds"], at.about.scale.heads)
    if wrong:
        note(at, f"Recheck found {len(wrong)} differences: {wrong[:20]}")
        raise Changed("The recomputed numbers differ.")
    paths = [at.folder / "seeds.json", at.folder / "seeds-checked.json"]
    for path in paths:
        (at.here / path.name).write_bytes(path.read_bytes())
    return {p.name: p for p in paths}, {}


def export(job, at):
    from worldmodel import export as page

    path = page.build(at.data, at.folder, at.here / "forecasts", at.about, tell)
    return {"forecasts-manifest.json": path}, {}


STAGES = {f.__name__: f for f in (check, train, forecast, score, recheck, export)}


def note(at, text):
    """Details for a developer. They stay on this computer and never reach an agent."""
    with open(at.folder / "log.txt", "a", encoding="utf8") as log:
        log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")


def run(job, at):
    if job["code"] != code_digest():
        raise Changed("The research code changed.")
    if job["stage"] != "check":
        checked(at.data / "manifest.json", job["manifest"])
    for name, sha in job["inputs"].items():
        if sha256(at.folder / name) != sha:
            raise Changed(f"{name} changed.")
    if job["stage"] in ("train", "forecast", "export"):
        import torch

        from worldmodel.dynamics import limit_memory

        if at.about.device == "cuda":
            limit_memory()
        else:
            # More threads are slower for networks this small.
            torch.set_num_threads(4)
    return STAGES[job["stage"]](job, at)


def reason(problem):
    """A fixed word for each kind of failure."""
    if isinstance(problem, (Changed, FileNotFoundError)):
        return "changed"
    if isinstance(problem, Hot):
        return "hot"
    if isinstance(problem, Busy):
        return "busy"
    if isinstance(problem, Diverged):
        return "diverged"
    if type(problem).__name__ == "OutOfMemoryError" or isinstance(problem, MemoryError):
        return "memory"
    return "code"


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    if not re.fullmatch(r"[0-9a-f]{12}", job["study"]):
        raise SystemExit("Unexpected study.")
    base = Path(os.environ["KINEMETIS_WM"])
    at = SimpleNamespace(
        about=DATASETS[job["data"]],
        data=base / "derived" / job["data"],
        folder=base / "studies" / job["study"],
        here=Path.cwd(),
    )
    at.folder.mkdir(parents=True, exist_ok=True)
    beat()
    try:
        # One job per study, and one GPU job on this computer.
        card = alone(base / "gpu.lock") if at.about.device == "cuda" else nullcontext()
        with alone(at.folder / "lock"), card:
            files, facts = run(job, at)
            tell("done", files={k: sha256(p) for k, p in files.items()}, facts=facts)
    except Exception as problem:
        note(at, f"{job['stage']} failed\n{traceback.format_exc()}")
        tell("failed", reason=reason(problem))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
