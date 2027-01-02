"""Prove that KineMetis runs a whole world model study by itself, on made-up data.

    python scripts/world_study_check.py            every case, up to three at a time
    python scripts/world_study_check.py plain      one case

Each case starts a real controller in a temporary folder and trains real, tiny networks in the
Linux environment. No GPU, no model provider and no operator data are used.

    plain     started as the World Models page does. No other command until the finding is saved
    broken    started from the command line. A training job is killed halfway, then the whole
              controller is killed. The finished models must have exactly the same weights as in
              the plain case
    random    started over MCP. The actions are random numbers, so the finding must be "no
              improvement"
    tampered  a finished model is changed on disk, so there must be no finding
    encoders  started from the command line. The new encoder is a blurred one, so the finding
              must be that it predicts worse
    agents    the engineer asks for other settings than usual. The finished models must have them
    useless   a campaign from the command line. It tries an idea that cannot help three times,
              with settings for which one try looks better by luck. It must not be confirmed
    helps     a campaign started over MCP, with an idea that helps. It must be confirmed, and the
              test recordings of the second set must be opened exactly once
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import benchmarks, lifecycle  # noqa: E402
from backend.security import operator_token  # noqa: E402

LIMIT = 1500  # seconds for one study


def linux(script, *args):
    """Run a short shell script in the Linux environment and return what it prints."""
    head = 'set -eu; base="${KINEMETIS_WM:-$HOME/kinemetis-wm}"; '
    chosen = os.getenv("KINEMETIS_WM")
    argv = ["/usr/bin/env", *([f"KINEMETIS_WM={chosen}"] if chosen else [])]
    argv += ["/bin/sh", "-c", head + script, "check", *args]
    argv = benchmarks.linux(ROOT, argv)
    done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    if done.returncode:
        raise RuntimeError(f"Linux step failed: {script}")
    return done.stdout


class Controller:
    """A real controller process on its own port and folder."""

    def __init__(self, folder, proposal=None):
        self.folder = folder
        self.proposal = proposal
        self.token = operator_token(folder)
        self.start()

    def start(self):
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        env |= {
            "DATA_DIR": str(self.folder),
            "WORLD_MODELS_DIR": str(self.folder / "page"),
            "WORKER_PROVIDER": "mock",
            "WORKER_MODEL": "offline",
            "SUPERVISOR_PROVIDER": "mock",
            "SUPERVISOR_MODEL": "offline",
            "CHECK_PROPOSAL": json.dumps(self.proposal),
        }
        self.log = open(self.folder / "controller.log", "ab")
        code = (
            "import json, os, socket, sys, uvicorn\n"
            "from backend import study, world_study\n"
            "from backend.main import create_app\n"
            # The scripted engineer keeps the usual settings, so this asks for others.
            "asked, usual = json.loads(os.environ['CHECK_PROPOSAL']), world_study.scripted\n"
            "def scripted(t, kind, data):\n"
            "    said = usual(t, kind, data)\n"
            "    if asked and kind is study.Proposal:\n"
            "        said = said.model_copy(update={'changes': asked})\n"
            "    return said\n"
            "world_study.scripted = scripted\n"
            "s = socket.socket(); s.bind(('127.0.0.1', 0))\n"
            "print('port', s.getsockname()[1], flush=True)\n"
            "app = create_app(sys.argv[1], 0.05)\n"
            "uvicorn.Server(uvicorn.Config(app, log_level='warning')).run(sockets=[s])\n"
        )
        self.process = subprocess.Popen(
            [sys.executable, "-c", code, str(self.folder)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
        )
        self.port = self.process.stdout.readline().split()[1]
        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}",
            headers={"X-Control": "1", "Authorization": "Bearer " + self.token},
            timeout=30,
        )
        for _ in range(200):
            try:
                self.client.get("/api/state").raise_for_status()
                return
            except httpx.TransportError:
                time.sleep(0.1)
        raise RuntimeError("The controller did not start.")

    def study(self, key):
        tasks = self.client.get("/api/state").json()["tasks"]
        return next(t for t in tasks if t["id"] == key)

    def wait(self, key, ready, studies=1):
        end = time.monotonic() + LIMIT * studies
        while time.monotonic() < end:
            if ready(t := self.study(key)):
                return t
            time.sleep(0.25)
        raise RuntimeError(f"Still waiting in phase {t['research']['phase']}.")

    def finish(self, key, studies=1):
        return self.wait(key, lambda t: t["state"] in lifecycle.STOP, studies)

    def family(self, key):
        """This study or campaign, and every study that belongs to it."""
        tasks = self.client.get("/api/state").json()["tasks"]
        return [key, *(t["id"] for t in tasks if t.get("parent") == key)]

    def crash(self):
        """Kill the controller and nothing else, as the Task Manager would."""
        self.client.close()
        psutil.Process(self.process.pid).kill()
        self.process.wait(20)
        self.log.close()

    def close(self):
        self.client.close()
        family = psutil.Process(self.process.pid).children(recursive=True)
        for p in [psutil.Process(self.process.pid), *family]:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        self.process.wait(20)
        self.log.close()


def job(t, key):
    return next(j for j in t["research"]["jobs"] if j["id"] == key)


def halfway(key):
    """True while this training job runs and has saved at least half of its updates."""

    def ready(t):
        if t["state"] in lifecycle.STOP:
            raise RuntimeError(t["gate"])
        if not t["research"]["jobs"]:
            return False
        j, updates = job(t, key), t["research"]["config"]["updates"]
        saved = (j["checkpoint"] or {}).get("step", 0)
        if j["status"] == "done":
            raise RuntimeError("The job finished before it could be stopped.")
        return j["status"] == "running" and saved >= updates / 2

    return ready


def weights(key):
    """Hash of every learned number in the six models, without their training settings."""
    code = (
        "import hashlib, sys, torch\n"
        "from pathlib import Path\n"
        "for p in sorted(Path(sys.argv[1]).glob('*-[0-9].pt')):\n"
        "    made = hashlib.sha256()\n"
        "    for k, v in sorted(torch.load(p, weights_only=True)['model'].items()):\n"
        "        made.update(k.encode() + v.numpy().tobytes())\n"
        "    print(p.stem, made.hexdigest())\n"
    )
    text = linux('"$base/venv/bin/python" -c "$1" "$base/studies/$2"', code, key)
    return dict(line.split() for line in text.splitlines())


def settings(key):
    """What the saved models say about themselves, and how many past frames they can take."""
    code = (
        "import json, sys, torch\n"
        "from pathlib import Path\n"
        "made = {}\n"
        "for p in sorted(Path(sys.argv[1]).glob('*-[0-9].pt')):\n"
        "    saved = torch.load(p, weights_only=True)\n"
        "    version = json.loads(saved['identity'])['version']\n"
        "    made[p.stem] = version | {'frames': len(saved['model']['when'])}\n"
        "print(json.dumps(made))\n"
    )
    text = linux('"$base/venv/bin/python" -c "$1" "$base/studies/$2"', code, key)
    return json.loads(text)


def expect(ok, text):
    if not ok:
        raise AssertionError(text)


def plain(c, key):
    t = c.finish(key)
    r = t["research"]
    expect(t["state"] == "COMPLETED", t["gate"])
    expect(r["verified"]["outcome"] == "Improved", r["finding"])
    expect(all(j["attempts"] == 1 for j in r["jobs"]), "A job was repeated.")
    bundle = c.client.get(f"/api/research/{key}/bundle")
    expect(bundle.status_code == 200, "The finished study could not be exported.")
    return t


def broken(c, key):
    c.wait(key, halfway("train-candidate-0"))
    place = c.folder / "work" / key
    pids = linux(
        'for p in /proc/[0-9]*; do [ "$(readlink $p/cwd 2>/dev/null)" = "$1" ] '
        "&& grep -qa worldmodel.job $p/cmdline && basename $p; done; true",
        benchmarks.wsl_path(place) if os.name == "nt" else str(place.resolve()),
    ).split()
    expect(pids, "No training process was found.")
    linux('kill -9 "$@"', *pids)
    c.wait(key, lambda t: job(t, "train-candidate-0")["attempts"] == 2)
    c.wait(key, halfway("train-baseline-1"))
    c.crash()
    c.start()
    t = c.finish(key)
    expect(t["state"] == "COMPLETED", t["gate"])
    expect(t["research"]["verified"]["outcome"] == "Improved", "Wrong outcome.")
    attempts = {j["id"]: j["attempts"] for j in t["research"]["jobs"]}
    twice = {k for k, v in attempts.items() if v != 1}
    expect(twice == {"train-candidate-0", "train-baseline-1"}, f"Attempts: {attempts}")
    return t


def random(c, key):
    t = c.finish(key)
    expect(t["state"] == "COMPLETED", t["gate"])
    expect(t["research"]["verified"]["outcome"] != "Improved", "Found a false effect.")
    return t


def tampered(c, key):
    def trained(t):
        jobs = t["research"]["jobs"]
        return jobs and job(t, "train-candidate-0")["status"] == "done"

    c.wait(key, trained)
    linux('printf x >> "$base/studies/$1/candidate-0.pt"', key)
    t = c.finish(key)
    expect(t["state"] == "WAITING_FOR_HUMAN", f"It ended as {t['state']}.")
    expect(not t.get("report"), "A report was published.")
    expect("finding" not in t["research"], "A finding was published.")
    return t


def encoders(c, key):
    t = c.finish(key)
    expect(t["state"] == "COMPLETED", t["gate"])
    v = t["research"]["verified"]
    expect(v["outcome"] == "Declined", t["research"]["finding"])
    expect(v["horizon"] == 25, "It was not judged at 25 steps.")
    found = {k: v["encoder"] for k, v in settings(key).items()}
    wanted = {"candidate": "blurred", "baseline": "sharp"}
    expect(
        all(found[f"{arm}-{s}"] == e for arm, e in wanted.items() for s in range(3)),
        f"The models used {found}.",
    )
    return t


PROPOSAL = {"encoder": "blurred", "history": 5, "updates": 150, "recordings": 16}


def agents(c, key):
    t = c.finish(key)
    expect(t["state"] == "COMPLETED", t["gate"])
    for name, found in settings(key).items():
        actions = "real" if name.startswith("candidate") else "shuffled"
        wanted = PROPOSAL | {"actions": actions, "frames": PROPOSAL["history"]}
        expect(found == wanted, f"{name} was trained with {found}.")
    return t


# With these settings, the second try looks better by luck. They were picked for that, by training
# on the recordings of the search only. What the repeat would measure was not known. See PROGRESS.md.
USELESS = ["--history", "1", "--recordings", "4", "--tries", "3", "--seed", "7"]


def openings(c, key):
    """What the permanent table says about a campaign, in order."""
    db = sqlite3.connect(
        f"file:{(c.folder / 'control.db').as_posix()}?mode=ro", uri=True
    )
    sql = "SELECT step FROM openings WHERE campaign=? ORDER BY created"
    steps = [step for (step,) in db.execute(sql, (key,))]
    db.close()
    return steps


def useless(c, key):
    t = c.finish(key, studies=4)
    r = t["research"]
    expect(t["state"] == "COMPLETED", t["gate"])
    expect(r["conclusion"] != "confirmed", r["finding"])
    expect(not r["finding"].startswith("Confirmed"), r["finding"])
    expect(
        len(r["tries"]) == 3 and all("result" in x for x in r["tries"]), "No result."
    )
    # Which try is lucky depends on how a processor rounds. Each step needs the one before it.
    lucky = any(x["status"] == "looks better" for x in r["tries"])
    held = lucky and r["repeat"]["status"] == "looks better"
    wanted = ["repeat"] * lucky + ["test"] * held
    expect(openings(c, key) == wanted, f"{openings(c, key)} instead of {wanted}.")
    return t


def helps(c, key):
    t = c.finish(key, studies=3)
    r = t["research"]
    expect(t["state"] == "COMPLETED", t["gate"])
    expect(r["conclusion"] == "confirmed", r["finding"])
    expect(openings(c, key) == ["repeat", "test"], "They were not opened exactly once.")
    again = r["repeat"]["task"]
    stages = [j["stage"] for j in c.study(again)["research"]["jobs"]]
    expect(stages.count("unseal") == 1, f"The repeat ran {stages}.")
    # Nobody can look at those recordings, or start something else on them.
    shown = c.client.get(f"/api/world-model?study={again}").status_code
    asked = {"data": "practice_kept"}
    started = c.client.post("/api/world-model/studies", json=asked).status_code
    expect((shown, started) == (404, 422), f"They can be used: {shown}, {started}.")
    bundle = c.client.get(f"/api/research/{key}/bundle")
    expect(bundle.status_code == 200, "The finished campaign could not be exported.")
    return t


def start(c, name):
    """Send the one request that starts a study or a campaign, and return its ID."""
    random_data = name in ("random", "useless")
    study = ["--data", "practice_random" if random_data else "practice"]
    if name in ("broken", "encoders"):
        command = ["research", "run", "--protocol", "world_study", *study]
        if name == "encoders":
            command += ["--compare", "encoder", "--candidate", "blurred"]
    elif name == "useless":
        command = ["research", "run", "--protocol", "world_campaign", *study, *USELESS]
    elif name in ("random", "helps"):
        kind = "world_study" if name == "random" else "world_campaign"
        command = ["mcp", "call", "run_study", "--role", "engineer", *study]
        command += ["--allow-study", kind, "--grant-id", f"check-{name}-001"]
        if name == "helps":
            command += ["--tries", "1"]
    else:
        made = c.client.post("/api/world-model/studies", json={"data": study[1]})
        made.raise_for_status()
        return made.json()["id"]
    place = ["--port", c.port, "--data-dir", str(c.folder)]
    done = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts/kinemetis.py"), *place, *command],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if done.returncode:
        raise RuntimeError(done.stderr)
    return json.loads(done.stdout)["id"]


CASES = {
    "plain": plain,
    "broken": broken,
    "random": random,
    "tampered": tampered,
    "encoders": encoders,
    "agents": agents,
    "useless": useless,
    "helps": helps,
}


def run(name):
    folder = Path(tempfile.mkdtemp(prefix=f"kinemetis-{name}-"))
    c = Controller(folder, PROPOSAL if name == "agents" else None)
    key, began = None, time.monotonic()
    try:
        key = start(c, name)
        t = CASES[name](c, key)
        r = t["research"]
        row = {
            "case": name,
            "passed": True,
            "seconds": round(time.monotonic() - began),
            "state": t["state"],
            "result": r.get("finding") or t["gate"],
        }
        if name in ("plain", "broken"):
            row["weights"] = weights(key)
        if "tries" in r:
            row["tries"] = [x["status"] for x in r["tries"]]
            row["conclusion"] = r["conclusion"]
        return row
    except Exception as problem:
        return {"case": name, "passed": False, "problem": str(problem)[:600]}
    finally:
        made = c.family(key) if key else []
        c.close()
        for study in made:
            linux('rm -rf "$base/studies/$1"', study)
        shutil.rmtree(folder, ignore_errors=True)


def main():
    chosen = sys.argv[1:] or list(CASES)
    # Every case trains with four threads.
    with ThreadPoolExecutor(min(3, max(1, (os.cpu_count() or 4) // 4))) as pool:
        rows = {row["case"]: row for row in pool.map(run, chosen)}
    if all(rows.get(k, {}).get("passed") for k in ("plain", "broken")):
        same = rows["plain"].pop("weights") == rows["broken"].pop("weights")
        rows["same weights after both stops"] = {"passed": same}
    print(json.dumps(rows, indent=1))
    raise SystemExit(not all(row["passed"] for row in rows.values()))


if __name__ == "__main__":
    main()
