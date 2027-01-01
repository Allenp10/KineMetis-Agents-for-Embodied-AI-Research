"""One step of a study that the KineMetis controller runs. Settings come from study.json.

    make       write the made-up dataset for a practice study
    inspect    check hashes, splits and the robot data check before anything is trained
    train      train one model
    forecast   roll out both models of one seed on validation recordings
    combine    apply the three-seed rule
    recheck    recompute every number and the decision with separate code

The controller writes study.json and a lease file beside it. While the controller is running it
keeps changing the lease. If the lease stops changing, this process saves and stops, so a closed
app never leaves training running unattended.
"""

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STOPPED = 75
LOST = 60  # seconds without a change of the lease
TINY = {"size": 32, "layers": 1, "heads": 2}
SHORTEST = 29  # two frames of history, 25 steps ahead and one more frame


class Problem(Exception):
    """A plain reason the study cannot continue. Shown to the operator."""


class Lease:
    """Watches the controller's lease. Uses only this process's clock."""

    def __init__(self, path, lost=LOST, grace=120, poll=1.0):
        self.path, self.lost, self.grace, self.poll = path, lost, grace, poll
        self.ended = threading.Event()
        self.graceful = False
        threading.Thread(target=self.watch, daemon=True).start()

    def read(self):
        try:
            return self.path.read_text()
        except OSError:
            return None

    def watch(self):
        seen, since = self.read(), time.monotonic()
        missing = 0
        while True:
            time.sleep(self.poll)
            now = self.read()
            # One failed read can be a file being replaced. Two mean it was withdrawn.
            missing = missing + 1 if now is None else 0
            if now is not None and now != seen:
                seen, since = now, time.monotonic()
            if missing >= 2 or time.monotonic() - since > self.lost:
                break
        self.ended.set()
        if self.graceful:
            time.sleep(self.grace)
        os._exit(STOPPED)


def hold(config):
    """One world model job at a time on this computer, or per study on the CPU."""
    import fcntl

    gpu = config["device"] == "cuda"
    name = "kinemetis-world-" + ("gpu" if gpu else config["study"])
    handle = open(Path(tempfile.gettempdir()) / f"{name}.lock", "a")  # noqa: SIM115
    for _ in range(180):
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except OSError:
            time.sleep(1)
    raise Problem("Another world model job is still running.")


def inspect(data, out, config):
    from worldmodel.contract import judge
    from worldmodel.prepare import finish, sha256

    path = data / "manifest.json"
    if not path.is_file():
        raise Problem("The prepared recordings were not found.")
    manifest = json.loads(path.read_text())
    if bool(manifest.get("synthetic")) != config["synthetic"]:
        raise Problem("Made-up and real recordings must not be mixed.")
    demos, counts = manifest["demos"], {"train": 0, "validation": 0}
    for name, record in demos.items():
        if record["split"] not in counts:
            raise Problem("The recordings include some that are not for development.")
        counts[record["split"]] += 1
        if record["steps"] < SHORTEST:
            raise Problem(f"{name} is too short for a 25-step forecast.")
        for kind, end in (("frames", "npz"), ("features", "npy")):
            if sha256(data / kind / f"{name}.{end}") != record[f"{kind}_sha256"]:
                raise Problem(f"The {kind} of {name} changed after they were prepared.")
    if counts["train"] < 3 or counts["validation"] < 3:
        raise Problem("At least three training and three validation recordings needed.")
    if config["synthetic"]:
        contract = {"passed": True, "checks": {}, "skipped": "made-up data"}
    else:
        try:
            contract = judge(json.loads((data / "contract.json").read_text()))
        except (OSError, ValueError):
            raise Problem("The robot data check has not been run.") from None
        failed = [k for k, ok in contract["checks"].items() if not ok]
        if failed:
            raise Problem("The robot data check failed: " + "; ".join(failed) + ".")
    found = {
        "manifest_sha256": sha256(path),
        "synthetic": config["synthetic"],
        "recordings": counts,
        "frames": sum(d["steps"] for d in demos.values()),
        "encoder_sha256": manifest.get("encoder_sha256"),
        "split_digest": manifest["split_digest"],
        "contract": contract,
    }
    finish(out / "data.json", lambda p: p.write_text(json.dumps(found, indent=1)))


def prepared(data, out):
    """The recordings must still be the ones that were inspected."""
    from worldmodel.prepare import sha256

    found = json.loads((out / "data.json").read_text())
    if sha256(data / "manifest.json") != found["manifest_sha256"]:
        raise Problem("The prepared recordings changed during the study.")
    return found["manifest_sha256"]


def learn(stage, data, out, config, arm, seed, lease):
    import torch

    from worldmodel import dynamics

    digest = prepared(data, out)
    device = config["device"]
    if device == "cuda":
        if not torch.cuda.is_available():
            raise Problem("No GPU is available to the world model environment.")
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(5500 * 2**20, free) / total)
    shape = TINY if config["synthetic"] else dynamics.SHAPE
    args = SimpleNamespace(arm=arm, seed=seed, updates=config["updates"])
    batch = 8 if config["synthetic"] else dynamics.BATCH
    loaded = dynamics.Data(data, device, batch)
    if stage == "forecast":
        updates = 300 if config["synthetic"] else dynamics.READER_UPDATES
        return dynamics.forecast(args, loaded, out, shape, updates)
    lease.graceful = True

    def tell(done, of):
        print("km.progress", json.dumps({"done": done, "of": of}), flush=True)

    dynamics.train(
        args,
        loaded,
        out,
        dynamics.training_key(args, digest, shape, batch),
        shape,
        config["save_every"],
        lease.ended.is_set,
        tell,
    )


def recheck(data, out):
    from worldmodel import verify
    from worldmodel.prepare import finish, sha256

    prepared(data, out)
    demos = json.loads((data / "manifest.json").read_text())["demos"]
    for name, record in demos.items():
        if sha256(data / "frames" / f"{name}.npz") != record["frames_sha256"]:
            raise Problem(f"The true positions of {name} changed during the study.")
    found = verify.recheck(data, out)
    finish(out / "recheck.json", lambda p: p.write_text(json.dumps(found, indent=1)))
    if found["mismatches"]:
        raise Problem("The separate recheck does not agree with the reported numbers.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=("make", "inspect", "train", "forecast", "combine", "recheck"),
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--arm", choices=("real", "shuffled"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    out = args.folder
    config = json.loads((out / "study.json").read_text())
    data = Path(config["data"])
    try:
        lease = Lease(out / "lease")
        lock = hold(config)
        if args.stage == "make":
            from worldmodel import synthetic

            if not config["synthetic"]:
                raise Problem("Only a practice study can make its own data.")
            synthetic.write(data)
        elif args.stage == "inspect":
            inspect(data, out, config)
        elif args.stage in ("train", "forecast"):
            learn(args.stage, data, out, config, args.arm, args.seed, lease)
        elif args.stage == "combine":
            from worldmodel import seeds

            seeds.report_on(out, config["seeds"])
        else:
            recheck(data, out)
        lock.close()
    except Problem as problem:
        print("km.problem", problem, flush=True)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
