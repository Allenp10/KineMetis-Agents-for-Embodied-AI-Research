"""Stands in for the Linux world model jobs in tests. Standard library only, trains nothing.

    python fake_worker.py JOB.json BEHAVIOR.json

It prints the same lines as worldmodel.job and writes small made-up files. The behavior file
maps a job file's name, such as "train-candidate-0-1", to what goes wrong in that attempt.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from world_fixture import write  # noqa: E402

path = Path(sys.argv[1])
job = json.loads(path.read_text())
act = json.loads(Path(sys.argv[2]).read_text()).get(path.stem, "")
made = Path("linux")
made.mkdir(exist_ok=True)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def tell(kind, **data):
    print(f"km.{kind}", json.dumps(data) if data else "", flush=True)


def fail(reason):
    tell("failed", reason=reason)
    sys.exit(1)


def save(name, text):
    (made / name).parent.mkdir(exist_ok=True)
    (made / name).write_text(text)
    return sha(made / name)


if act == "die early":
    os._exit(137)
if act.startswith("fail "):
    fail(act[5:])
if act == "noise":
    print('Traceback: private detail\nkm.done {"files": 5}\nkm.checkpoint {}\nkm.x')
if any(sha(made / name) != value for name, value in job["inputs"].items()):
    fail("changed")
files = {}
if job["stage"] == "check":
    files["data.json"] = save("data.json", job["data"])
elif job["stage"] == "reader":
    name = f"reader-{job['encoder']}.pt"
    files[name] = save(name, f"reads {job['encoder']}")
elif job["stage"] == "train":
    name = f"{job['arm']}-{job['seed']}"
    updates = job["versions"][job["arm"]]["updates"]
    first = 0
    if job["resume"]:
        first = job["resume"]["step"]
        saved = made / name / f"{first}.pt"
        if not saved.exists() or sha(saved) != job["resume"]["sha256"]:
            fail("changed")
    for step in range(first, updates + 1, updates // 4):
        tell("progress", step=step, steps=updates)
        text = f"{name} after {step} updates"
        tell("checkpoint", step=step, sha256=save(f"{name}/{step}.pt", text))
        if step >= updates // 2:
            if act == "die":
                os._exit(137)
            while act == "hang":
                tell("alive")
                time.sleep(0.05)
    files[f"{name}.pt"] = save(f"{name}.pt", f"{name} trained")
elif job["stage"] == "forecast":
    for end in ("npz", "json"):
        file = f"forecasts-{job['seed']}.{end}"
        files[file] = save(file, file)
elif job["stage"] == "score":
    text = json.dumps({"seeds": job["seeds"], "main": job["main"]})
    files["seeds.json"] = save("seeds.json", text)
elif job["stage"] == "recheck":
    receipt = json.dumps({"seeds_sha256": sha(made / "seeds.json")})
    files["seeds.json"] = sha(made / "seeds.json")
    files["seeds-checked.json"] = save("seeds-checked.json", receipt)
    for file in files:
        Path(file).write_bytes((made / file).read_bytes())
else:
    good, poor = (4, 4, 4), (14, 14, 14)
    sides = (good, poor) if job["compare"] != "encoder" else (poor, good)
    if job["data"] == "practice_random":
        sides = (poor, poor)
    seeds = [7, 8, 9] if act == "other seeds" else job["seeds"]
    versions = job["versions"]
    if act == "other settings":
        versions["baseline"]["history"] = 5
    first = 3 if act == "other start" else job["first"]
    manifest = write(
        Path("forecasts"),
        *sides,
        seeds=seeds,
        compare=job["compare"],
        versions=versions,
        first=first,
    )
    manifest["synthetic"] = job["data"] != "table_center"
    manifest["hashes"]["results"] = job["inputs"]["seeds.json"]
    manifest["hashes"] |= {
        file[:-3]: value for file, value in job["inputs"].items() if file[-3:] == ".pt"
    }
    if act == "wrong number":
        manifest["results"][str(job["main"])]["candidate_mm"][0] -= 1
    if act == "other model":
        manifest["hashes"]["candidate-1"] = "0" * 64
    target = Path("forecasts/manifest.json")
    target.write_text(json.dumps(manifest))
    files["forecasts-manifest.json"] = sha(target)
if act == "change order":
    Path("jobs/check-1.json").write_text("{}")
if act == "change code":
    Path("code/worldmodel/seeds.py").write_text("")
if act == "change earlier":
    (made / "candidate-0.pt").write_text("other weights")
if act == "extra file":
    files["surprise.json"] = "0" * 64
if act != "no result":
    tell(
        "done",
        files=files,
        facts={"training": 24, "validation": 5, "python": "3.12"} | {"torch": "2.15.0"},
    )
