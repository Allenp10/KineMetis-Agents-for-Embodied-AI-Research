"""Stands in for the Linux world model jobs in tests. Standard library only, trains nothing.

    python fake_worker.py JOB.json BEHAVIOR.json

It prints the same lines as worldmodel.job and writes small made-up files. The behavior file
maps a job file's name, such as "train-candidate-0-1", to what goes wrong in that attempt. With
"@3" at the end, only the study whose first seed is 3 is meant. For an export it can also say how
the comparison ends: "better", "tied", "worse" or "luck", where one training run makes the lead.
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
acts = json.loads(Path(sys.argv[2]).read_text())
act = acts.get(f"{path.stem}@{job['seeds'][0]}", acts.get(path.stem, ""))
made = Path("linux")
made.mkdir(exist_ok=True)
kept = job["data"].endswith("kept")
part = f"{job['part']}/" if job["part"] else ""
Path(job["part"]).mkdir(exist_ok=True)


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
elif job["stage"] == "unseal":
    if not kept or job["opening"]["task"] != job["study"]:
        fail("sealed")
    files["test/data.json"] = save("test/data.json", "opened")
    for name in job["inputs"]:
        if name.endswith(".pt"):
            files[f"test/{name}"] = save(f"test/{name}", (made / name).read_text())
elif job["stage"] == "forecast":
    for end in ("npz", "json"):
        file = f"{part}forecasts-{job['seed']}.{end}"
        files[file] = save(file, file)
elif job["stage"] == "score":
    text = json.dumps({"seeds": job["seeds"], "main": job["main"], "part": part})
    files[f"{part}seeds.json"] = save(f"{part}seeds.json", text)
elif job["stage"] == "recheck":
    scores, receipt = f"{part}seeds.json", f"{part}seeds-checked.json"
    files[scores] = sha(made / scores)
    files[receipt] = save(receipt, json.dumps({"seeds_sha256": files[scores]}))
    for file in files:
        Path(file).write_bytes((made / file).read_bytes())
else:
    good, poor = (4, 4, 4), (14, 14, 14)
    ends = {
        "better": (good, poor),
        "tied": (poor, poor),
        "worse": (poor, good),
        "luck": (good, (5, 5, 14)),
    }
    usual = "worse" if job["compare"] == "encoder" else "better"
    if job["data"].startswith("practice_random"):
        usual = "tied"
    sides = ends.get(act, ends[usual])
    seeds = [7, 8, 9] if act == "other seeds" else job["seeds"]
    versions = job["versions"]
    if act == "other settings":
        versions["baseline"]["history"] = 5
    first = 3 if act == "other start" else job["first"]
    manifest = write(
        Path(f"{part}forecasts"),
        *sides,
        seeds=seeds,
        compare=job["compare"],
        versions=versions,
        first=first,
        split="test" if part else "validation",
        pictures=not kept,
    )
    manifest["synthetic"] = job["data"].startswith("practice")
    manifest["hashes"]["results"] = job["inputs"][f"{part}seeds.json"]
    manifest["hashes"] |= {
        file[len(part) : -3]: value
        for file, value in job["inputs"].items()
        if file.startswith(part) and file[-3:] == ".pt"
    }
    if act == "wrong number":
        manifest["results"][str(job["main"])]["candidate_mm"][0] -= 1
    if act == "other model":
        manifest["hashes"]["candidate-1"] = "0" * 64
    target = Path(f"{part}forecasts/manifest.json")
    target.write_text(json.dumps(manifest))
    files[f"{part}forecasts-manifest.json"] = sha(target)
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
