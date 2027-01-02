"""Stands in for the Linux world model jobs in tests. Standard library only, trains nothing.

    python fake_worker.py JOB.json BEHAVIOR.json

It prints the same lines as worldmodel.job and writes small made-up files. The behavior file
maps a job file's name, such as "train-real-0-1", to what goes wrong in that attempt.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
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
    files["manifest.json"] = save("manifest.json", job["data"])
elif job["stage"] == "train":
    name = f"{job['arm']}-{job['seed']}"
    first = 0
    if job["resume"]:
        first = job["resume"]["step"]
        saved = made / name / f"{first}.pt"
        if not saved.exists() or sha(saved) != job["resume"]["sha256"]:
            fail("changed")
    for step in range(first, job["updates"] + 1, job["updates"] // 4):
        tell("progress", step=step, steps=job["updates"])
        text = f"{name} after {step} updates"
        tell("checkpoint", step=step, sha256=save(f"{name}/{step}.pt", text))
        if step >= job["updates"] // 2:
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
    files["seeds.json"] = save("seeds.json", json.dumps({"seeds": job["seeds"]}))
elif job["stage"] == "recheck":
    receipt = json.dumps({"seeds_sha256": sha(made / "seeds.json")})
    files["seeds.json"] = sha(made / "seeds.json")
    files["seeds-checked.json"] = save("seeds-checked.json", receipt)
    for file in files:
        Path(file).write_bytes((made / file).read_bytes())
else:
    better = (4, 4, 4) if job["data"] != "practice_random" else (14, 14, 14)
    seeds = [7, 8, 9] if act == "other seeds" else job["seeds"]
    manifest = write(Path("forecasts"), real=better, seeds=seeds)
    manifest["synthetic"] = job["data"] != "table_center"
    manifest["hashes"]["results"] = job["inputs"]["seeds.json"]
    manifest["hashes"] |= {
        file[:-3]: value for file, value in job["inputs"].items() if file[-3:] == ".pt"
    }
    if act == "wrong number":
        manifest["results"]["10"]["real_mm"][0] -= 1
    if act == "other model":
        manifest["hashes"]["real-1"] = "0" * 64
    target = Path("forecasts/manifest.json")
    target.write_text(json.dumps(manifest))
    files["forecasts-manifest.json"] = sha(target)
if act == "change order":
    Path("jobs/check-1.json").write_text("{}")
if act == "change code":
    Path("code/worldmodel/seeds.py").write_text("")
if act == "change earlier":
    (made / "real-0.pt").write_text("other weights")
if act == "extra file":
    files["surprise.json"] = "0" * 64
if act != "no result":
    tell(
        "done",
        files=files,
        facts={"training": 24, "validation": 5, "python": "3.12"} | {"torch": "2.15.0"},
    )
