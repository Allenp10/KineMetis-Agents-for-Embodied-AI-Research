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
"""

import json
import os
import shutil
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

LIMIT = 1500  # seconds for one case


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

    def __init__(self, folder):
        self.folder = folder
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
        }
        self.log = open(self.folder / "controller.log", "ab")
        code = (
            "import socket, sys, uvicorn\n"
            "from backend.main import create_app\n"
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

    def wait(self, key, ready):
        end = time.monotonic() + LIMIT
        while time.monotonic() < end:
            if ready(t := self.study(key)):
                return t
            time.sleep(0.25)
        raise RuntimeError(f"Still waiting in phase {t['research']['phase']}.")

    def finish(self, key):
        return self.wait(key, lambda t: t["state"] in lifecycle.STOP)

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
    c.wait(key, halfway("train-real-0"))
    place = c.folder / "work" / key
    pids = linux(
        'for p in /proc/[0-9]*; do [ "$(readlink $p/cwd 2>/dev/null)" = "$1" ] '
        "&& grep -qa worldmodel.job $p/cmdline && basename $p; done; true",
        benchmarks.wsl_path(place) if os.name == "nt" else str(place.resolve()),
    ).split()
    expect(pids, "No training process was found.")
    linux('kill -9 "$@"', *pids)
    c.wait(key, lambda t: job(t, "train-real-0")["attempts"] == 2)
    c.wait(key, halfway("train-shuffled-1"))
    c.crash()
    c.start()
    t = c.finish(key)
    expect(t["state"] == "COMPLETED", t["gate"])
    expect(t["research"]["verified"]["outcome"] == "Improved", "Wrong outcome.")
    attempts = {j["id"]: j["attempts"] for j in t["research"]["jobs"]}
    twice = {k for k, v in attempts.items() if v != 1}
    expect(twice == {"train-real-0", "train-shuffled-1"}, f"Attempts: {attempts}")
    return t


def random(c, key):
    t = c.finish(key)
    expect(t["state"] == "COMPLETED", t["gate"])
    expect(t["research"]["verified"]["outcome"] != "Improved", "Found a false effect.")
    return t


def tampered(c, key):
    def trained(t):
        return t["research"]["jobs"] and job(t, "train-real-0")["status"] == "done"

    c.wait(key, trained)
    linux('printf x >> "$base/studies/$1/real-0.pt"', key)
    t = c.finish(key)
    expect(t["state"] == "WAITING_FOR_HUMAN", f"It ended as {t['state']}.")
    expect(not t.get("report"), "A report was published.")
    expect("finding" not in t["research"], "A finding was published.")
    return t


def start(c, name):
    """Send the one request that starts a study and return its ID."""
    study = ["--data", "practice_random" if name == "random" else "practice"]
    if name == "broken":
        command = ["research", "run", "--protocol", "world_study", *study]
    elif name == "random":
        command = ["mcp", "call", "run_study", "--role", "engineer", *study]
        command += ["--allow-study", "world_study", "--grant-id", "check-random-001"]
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


CASES = {"plain": plain, "broken": broken, "random": random, "tampered": tampered}


def run(name):
    folder = Path(tempfile.mkdtemp(prefix=f"kinemetis-{name}-"))
    c, key, began = Controller(folder), None, time.monotonic()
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
        return row
    except Exception as problem:
        return {"case": name, "passed": False, "problem": str(problem)[:600]}
    finally:
        c.close()
        if key:
            linux('rm -rf "$base/studies/$1"', key)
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
