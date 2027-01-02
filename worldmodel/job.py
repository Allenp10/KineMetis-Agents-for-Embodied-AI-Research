"""Runs one job of a study and reports to the controller through printed lines.

    python -m worldmodel.job JOB.json

The controller writes the job file before it starts the job. The file holds the settings, the
hash of this code and the hash of every earlier output. The first output is `data.json`, which
lists every data file of the study with its hash. A job refuses to run if any of them differ.
Lines that start with "km." are the only output that the controller reads. They carry numbers,
hashes and fixed words, never error text.

A job whose part is "test" works in the study's folder `test`, on the recordings that `unseal`
opened there. Everything else it does is the same.
"""

import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from worldmodel import code_digest
from worldmodel.data import SealedSplit, Unprepared, listing
from worldmodel.datasets import DATASETS, ENCODERS
from worldmodel.prepare import Changed, Diverged, Hot, finish, sha256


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


def part_of(job, at):
    """Where a job works: in the study itself, or in its part for the test recordings."""
    if job["part"] != "test":
        return at
    folder, here = at.folder / "test", at.here / "test"
    here.mkdir(exist_ok=True)
    return SimpleNamespace(
        about=at.about, data=folder / "recordings", folder=folder, here=here
    )


def check(job, at):
    """The prepared data is complete, unchanged and free of test recordings."""
    if at.about.synthetic:
        from worldmodel import synthetic

        at.data.mkdir(parents=True, exist_ok=True)
        with alone(at.data.with_suffix(".lock")):
            synthetic.write(at.data, job["data"])
    used = sorted({v["encoder"] for v in job["versions"].values()})
    known = listing(at.data, used)
    for part, base in (("demos", at.data), ("extra", at.data / "extra")):
        names = known[part]
        for kind, end in [("frames", "npz")] + [(e, "npy") for e in used]:
            folder = base / ("frames" if kind == "frames" else ENCODERS[kind].folder)
            if {p.name for p in folder.iterdir()} != {f"{n}.{end}" for n in names}:
                raise Changed(f"Unexpected or missing files in {folder.name}.")
            for name, record in names.items():
                wanted = record["frames"] if end == "npz" else record["features"][kind]
                if sha256(folder / f"{name}.{end}") != wanted:
                    raise Changed(f"{folder.name}/{name}.{end} changed.")
    splits = [r["split"] for r in known["demos"].values()]
    count = {s: splits.count(s) for s in ("train", "validation")}
    if sum(count.values()) != len(splits) or count["validation"] < 2:
        raise Changed("Only training and validation recordings may be prepared.")
    if count["train"] != at.about.training:
        raise Changed("The settings expect another number of training recordings.")
    if {n for n, r in known["demos"].items() if r["split"] == "train"} != set(
        known["extra"]
    ):
        raise Changed("Extra pictures must come from the training recordings.")
    if not at.about.synthetic:
        contract = json.loads((at.data / "contract.json").read_text())
        if not contract["passed"] or any(
            contract[k] != known[k] for k in ("split_digest", "demonstrations_sha256")
        ):
            raise Changed("The robot data checks did not pass for these recordings.")
    path = at.folder / "data.json"
    finish(path, lambda part: part.write_text(json.dumps(known)))
    facts = {
        "training": count["train"],
        "validation": count["validation"],
        "frames": sum(r["steps"] for r in known["demos"].values()),
        "python": sys.version.split()[0],
        "torch": version("torch"),
    }
    return {path.name: path}, facts


def data_of(at):
    return json.loads((at.folder / "data.json").read_text())


def unseal(job, at):
    """Open the sealed test recordings of a kept set, for one study.

    No other code does that for a set that studies use. The controller allows it once per campaign,
    after the repeat held, and writes that down first. The result is the folder `test`. It looks like
    a study with the same models and readers, in which the test recordings are the scored ones.
    """
    from worldmodel import dynamics, synthetic
    from worldmodel import reader as readers

    opening = job["opening"] or {}
    if opening.get("task") != job["study"] or not opening.get("campaign"):
        raise SealedSplit("The controller did not open the test recordings.")
    if not (at.about.kept and at.about.synthetic):
        raise SealedSplit("These test recordings cannot be opened yet.")
    known, target = data_of(at), at.folder / "test"
    # An earlier attempt may have stopped halfway.
    shutil.rmtree(target, ignore_errors=True)
    root = target / "recordings"
    folders = [("frames", "npz")]
    folders += [(ENCODERS[k].folder, "npy") for k in known["encoders"]]
    training = {n: r for n, r in known["demos"].items() if r["split"] == "train"}
    for folder, end in folders:
        (root / folder).mkdir(parents=True)
        for name in training:
            os.link(at.data / folder / f"{name}.{end}", root / folder / f"{name}.{end}")
    # Both encoders are always written here, but a study lists only the ones it uses.
    for encoder in at.about.encoders:
        (root / ENCODERS[encoder].folder).mkdir(exist_ok=True)
    opened = synthetic.unseal(root, job["data"])
    for record in opened.values():
        record["features"] = {k: record["features"][k] for k in known["encoders"]}
    shutil.copy(at.data / "camera.json", root)
    known |= {"scored": "test", "demos": training | opened}
    files = [target / "data.json"]
    files[0].write_text(json.dumps(known))
    for arm in job["versions"]:
        for seed in job["seeds"]:
            files.append(target / f"{arm}-{seed}.pt")
            os.link(at.folder / files[-1].name, files[-1])
    for encoder in known["encoders"]:
        everything = {"encoder": encoder, "recordings": at.about.training}
        data = dynamics.Lessons(root, known, everything, 0, at.about.device)
        name = f"reader-{encoder}.pt"
        files.append(readers.look(readers.load(at.folder / name), data, target / name))
    facts = {"test": len(opened)}
    return {path.relative_to(at.folder).as_posix(): path for path in files}, facts


def reader(job, at):
    """The measuring instrument of one encoder. Made before any model, and never from it."""
    from worldmodel import dynamics
    from worldmodel import reader as readers

    known, encoder = data_of(at), job["encoder"]
    everything = {"encoder": encoder, "recordings": at.about.training}
    data = dynamics.Lessons(at.data, known, everything, 0, at.about.device)
    path = at.folder / f"reader-{encoder}.pt"
    readers.make(
        data,
        at.data,
        known,
        encoder,
        path,
        at.about.scale.reader,
        at.about.scale.reader_updates,
        rest=lambda: dynamics.rest(data.device, tell),
    )
    return {path.name: path}, {}


def train(job, at):
    from worldmodel import dynamics

    version = job["versions"][job["arm"]]
    about = {k: job[k] for k in ("data", "arm", "seed", "first", "code")}
    about |= {"version": version, "files": job["inputs"]["data.json"]}
    path = dynamics.train(
        dynamics.Lessons(at.data, data_of(at), version, job["seed"], at.about.device),
        at.folder,
        job["arm"],
        job["seed"],
        version,
        job["first"],
        at.about.scale,
        json.dumps(about, sort_keys=True),
        job["resume"],
        tell,
    )
    return {path.name: path}, {}


def forecast(job, at):
    from worldmodel import dynamics

    # The finished models are recorded by now, so their step checkpoints can go.
    for arm in job["versions"]:
        shutil.rmtree(at.folder / f"{arm}-{job['seed']}", ignore_errors=True)
    made = dynamics.forecast(
        at.data,
        data_of(at),
        at.folder,
        job["seed"],
        job["versions"],
        job["first"],
        at.about.scale,
        at.about.device,
        tell,
    )
    return {p.name: p for p in made}, {}


def score(job, at):
    from worldmodel import seeds

    path = seeds.combine_runs(at.folder, job["seeds"], job["main"])
    return {path.name: path}, {}


def recheck(job, at):
    from worldmodel import verify

    wrong = verify.check_result(
        at.data,
        at.folder,
        job["seeds"],
        job["versions"],
        job["first"],
        job["main"],
        at.about.scale.heads,
        at.folder.parent if job["part"] == "test" else None,
    )
    if wrong:
        note(at, f"Recheck found {len(wrong)} differences: {wrong[:20]}")
        raise Changed("The recomputed numbers differ.")
    paths = [at.folder / "seeds.json", at.folder / "seeds-checked.json"]
    for path in paths:
        (at.here / path.name).write_bytes(path.read_bytes())
    return {p.name: p for p in paths}, {}


def export(job, at):
    from worldmodel import export as page

    path = page.build(at.data, at.folder, at.here / "forecasts", job, at.about, tell)
    return {"forecasts-manifest.json": path}, {}


STAGES = {
    f.__name__: f
    for f in (check, reader, train, forecast, score, recheck, export, unseal)
}


def note(at, text):
    """Details for a developer. They stay on this computer and never reach an agent."""
    with open(at.folder / "log.txt", "a", encoding="utf8") as log:
        log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")


def run(job, at):
    if job["code"] != code_digest():
        raise Changed("The research code changed.")
    for name, sha in job["inputs"].items():
        if sha256(at.folder / name) != sha:
            raise Changed(f"{name} changed.")
    if job["stage"] in ("reader", "train", "forecast", "export", "unseal"):
        if at.about.device != "cuda":
            # PyTorch opens a GPU in every training step, even for a model on the processor.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch

        from worldmodel.dynamics import limit_memory

        if at.about.device == "cuda":
            limit_memory()
        else:
            # More threads are slower for networks this small.
            torch.set_num_threads(4)
    made, facts = STAGES[job["stage"]](job, part_of(job, at))
    prefix = "test/" if job["part"] == "test" else ""
    return {prefix + name: path for name, path in made.items()}, facts


def reason(problem):
    """A fixed word for each kind of failure."""
    if isinstance(problem, Unprepared):
        return "unprepared"
    if isinstance(problem, SealedSplit):
        return "sealed"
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
