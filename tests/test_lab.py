import asyncio
import io
import json
import math
import random
import sqlite3
import time
from zipfile import ZipFile

import pytest
from conftest import local_client
from test_flow import H
from test_research import terminal

from backend import benchmarks as lab
from backend import experiments, research, verification
from backend.engine import Engine
from backend.store import Store
from examples.simulation import libero_runner as runner


def test_reach_detects_corrupt_kinematics_even_with_matching_hash(tmp_path):
    spec = lab.Benchmark(mode="reach", trials=1)
    rng = random.Random(spec.seed)
    a, b = rng.uniform(-1, 1), rng.uniform(0.45, 1.9)
    goal = [0.4 * fn(a) + 0.3 * fn(a + b) for fn in (math.cos, math.sin)]
    row = dict(
        goal=goal,
        baseline=[[0, 0, 0.7, 0] for _ in range(101)],
        candidate=[[0, 0, 0.7, 0] for _ in range(101)],
    )

    def check():
        raw = json.dumps(
            dict(
                seed=spec.seed,
                damping=spec.damping,
                python="3.12",
                version="3.3.7",
                trials=[row],
            )
        ).encode()
        (tmp_path / "trajectories.json").write_bytes(raw)
        return lab.reach_result(
            tmp_path, spec, json.dumps(dict(sha256=verification.digest(raw)))
        )

    assert check()["improvement"] == 0
    row["candidate"][54][-1] = 1
    with pytest.raises(ValueError, match="Kinematics"):
        check()


@pytest.mark.parametrize(
    "receipt_state", ["valid", "missing", "wrong_seed", "wrong_hash"]
)
def test_simulated_libero_api_and_video_integrity(tmp_path, monkeypatch, receipt_state):
    async def fake_monitor(e):
        e.health = dict(gpu=[1, 100, 8192], at=time.time())

    async def simulate(e, t, argv, **kw):
        root = e.s.folder(t)
        assert t["active"] and t["call"] and kw["internal"]
        ready = {
            k: True
            for k in "environment policy python312 lerobot071 assets scenes libero mujoco cuda egl revision".split()
        }
        (root / "readiness.json").write_text(
            json.dumps(dict(checks=ready, versions={}, revision="a" * 40))
        )
        video = root / lab.video_path(0)
        video.parent.mkdir(parents=True)
        video.write_bytes(b"0000ftypfixture")
        totals = dict(n_episodes=1, n_success=0, pc_success=0.0)
        row = dict(
            task_group="libero_spatial",
            task_id=0,
            metrics=dict(successes=[False]),
            **totals,
        )
        (root / "evaluation/eval_info.json").write_text(
            json.dumps(dict(per_task=[row], overall=totals))
        )
        kw["emit"](
            "km.stage checks\nkm.stage imports\nkm.stage episode\nkm.stage checks\nkm.stage private-text\n",
            "stdout",
        )
        receipt = dict(
            seed=42,
            task_id=0,
            sha256=verification.digest(
                (root / "evaluation/eval_info.json").read_bytes()
            ),
        )
        if receipt_state == "missing":
            return {"exit": 0}
        if receipt_state == "wrong_seed":
            receipt["seed"] = 43
        if receipt_state == "wrong_hash":
            receipt["sha256"] = "0" * 64
        (root / "readiness.json").write_text(
            json.dumps(
                dict(checks=ready, versions={}, revision="a" * 40, completed=receipt)
            )
        )
        return {"exit": 0}

    monkeypatch.setattr(experiments, "monitor", fake_monitor)
    monkeypatch.setattr(lab.process, "run", simulate)
    monkeypatch.setattr(lab, "capabilities", lambda: dict(probe=True, libero=True))
    with local_client(tmp_path, 0.005, H) as c:
        assert c.post("/api/benchmarks", json={"mode": "libero"}).status_code == 400
        c.post(
            "/api/benchmarks", json=dict(mode="libero", confirm=True)
        ).raise_for_status()
        task = terminal(c)
        meter = c.get("/api/budget/compute?task_id=" + task["id"]).json()
        assert meter["wall_seconds"] == meter["gpu_seconds"] > 0
        assert meter["recent"][0]["gpu_slot"] and meter["recent"][0]["kind"] == "libero"
        if receipt_state != "valid":
            assert task["state"] == "FAILED" and "report" not in task
            inspection = c.get("/api/benchmarks/" + task["id"] + "/inspection").json()
            assert inspection["status"] == (
                "unconfirmed" if receipt_state == "missing" else "inconsistent"
            )
            assert terminal(c)["state"] == "FAILED"
            assert c.get("/api/benchmarks/" + task["id"] + "/bundle").status_code == 409
            return
        assert (
            task["state"] == "COMPLETED"
            and task["benchmark"]["result"]["success"] is False
        )
        assert [m["key"] for m in task["benchmark"]["milestones"]] == [
            "checks",
            "imports",
            "episode",
        ]
        assert "private-text" not in c.get("/api/events").text
        url = "/api/benchmarks/" + task["id"] + "/video"
        assert c.get(url).content == b"0000ftypfixture"
        export = url.replace("/video", "/bundle")
        with ZipFile(io.BytesIO(c.get(export).content)) as z:
            assert z.read(lab.video_path(0)) == b"0000ftypfixture"
            assert "evaluation/eval_info.json" in z.namelist()
            assert "readiness.json" in z.namelist()
        (tmp_path / "work" / task["id"] / lab.video_path(0)).write_bytes(
            b"0000ftypchanged"
        )
        assert c.get(url).status_code == 409
        assert c.get(export).status_code == 409


def test_bounded_confirmation_and_registry(tmp_path):
    with local_client(tmp_path, 0.005, H) as c:
        for rates in ([0.3], [0.2] * 2, [0.4, 0.5, 0.6, 0.7], [2]):
            assert c.post("/api/research", json=dict(rates=rates)).status_code == 422
        c.post(
            "/api/research",
            json=dict(seeds=[9], rates=[0.5, 0.7], replicate=True, panel=True),
        ).raise_for_status()
        t = terminal(c)
        assert t["state"] == "COMPLETED" and not t["tokens"]
        r = t["research"]
        assert r["stage"] == "Confirm" and r["config"]["seeds"] == [10]
        assert not r["remaining_rates"] and len(t["results"]) == 8
        assert [p["config"]["candidate"] for p in r["previous"]] == [0.3, 0.5, 0.7]
        winner = max(r["previous"], key=lambda p: p["verified"]["delta"])
        assert r["config"]["candidate"] == winner["config"]["candidate"]
        assert all("statistics" in p and "critique" in p for p in [*r["previous"], r])
        assert "Confirmation used disjoint" in t["report"]
        entries = c.get("/api/policies?mode=grid").json()["items"]
        assert (
            len(entries) == 16
            and not c.get("/api/policies?mode=cartpole").json()["items"]
        )
        item = next(x for x in entries if x["run"] == r["previous"][0]["runs"][0])
        url = "/api/policies/" + item["id"]
        assert verification.digest(c.get(url).content) == item["sha256"]
        assert c.get("/api/policies/missing").status_code == 404
        policy = tmp_path / "work" / t["id"] / item["path"]
        export = "/api/research/" + t["id"] + "/bundle"
        with ZipFile(io.BytesIO(c.get(export).content)) as z:
            assert len(z.namelist()) == 35
            for line in z.read("SHA256SUMS").decode().splitlines():
                sha, name = line.split("  ")
                assert verification.digest(z.read(name)) == sha
        policy.write_bytes(b"x" * item["bytes"])
        assert c.get(url).status_code == 409
        assert c.get(export).status_code == 409
    e = Engine(Store(tmp_path))
    with pytest.raises(ValueError, match="Changed policy"):
        verification.verify_history(e, e.s.tasks[t["id"]])
    with pytest.raises(sqlite3.IntegrityError):
        e.s.db.execute("UPDATE policies SET data='{}'")
    e.s.db.close()


def test_supervisor_only_prioritizes_approved_rates(tmp_path):
    e = Engine(Store(tmp_path))
    t = research.create(e, research.Round(rates=[0.4, 0.6, 0.9]))
    r = t["research"]
    for suggestion, expected in [(0.9, 0.9), (0.95, 0.4), (0.4, 0.6)]:
        r.update(verified={"delta": 0}, assessment={"suggested_rate": suggestion})
        assert research.advance(e, t)
        assert r["config"]["candidate"] == expected
    assert not research.advance(e, t)
    assert research.fresh_seeds([0, 2147483647]) == [1, 2]
    e.s.db.close()


def test_interrupted_inspection_does_not_rerun_or_complete(tmp_path):
    e = Engine(Store(tmp_path))
    spec = lab.Benchmark(mode="libero", confirm=True)
    task = e.create(
        lab.Objective(objective="Interrupted GPU job"),
        benchmark={
            "config": spec.model_dump(),
            "phase": "Running",
            "source": verification.digest(b"runner"),
        },
    )
    root = e.s.folder(task)
    (root / "runner.py").write_bytes(b"runner")
    task.update(active=True, call="test")
    e.move(task, "RUNNING")
    e.s.db.close()
    with local_client(tmp_path, headers=H) as c:
        url = "/api/benchmarks/" + task["id"] + "/inspection"
        assert c.get(url).json()["status"] == "no_record"
        totals = dict(n_episodes=1, n_success=1, pc_success=100)
        row = dict(
            task_group="libero_spatial",
            task_id=0,
            metrics=dict(successes=[True]),
            **totals,
        )
        raw = json.dumps(dict(per_task=[row], overall=totals)).encode()
        (root / "evaluation").mkdir()
        (root / "evaluation/eval_info.json").write_bytes(raw)
        assert c.get(url).json()["status"] == "unconfirmed"
        (root / "readiness.json").write_text(
            json.dumps(
                {"completed": dict(seed=42, task_id=0, sha256=verification.digest(raw))}
            )
        )
        assert c.get(url).json()["status"] == "matched"
        (root / "runner.py").write_bytes(b"changed")
        assert c.get(url).json()["status"] == "inconsistent"
        record = terminal(c)
        assert record["state"] == "WAITING_FOR_HUMAN" and "report" not in record
        assert not c.get("/api/state").json()["memory"]


def test_gpu_gates_queue_and_restart(tmp_path, monkeypatch):
    e = Engine(Store(tmp_path))
    spec = lab.Benchmark(mode="libero", confirm=True)
    with pytest.raises(ValueError):
        lab.enqueue(e, spec)
    monkeypatch.setattr(lab, "capabilities", lambda: dict(probe=True, libero=True))
    with pytest.raises(ValueError):
        lab.enqueue(e, lab.Benchmark(mode="libero"))
    t = lab.enqueue(e, spec)
    asyncio.run(e.tick(t))
    assert "current GPU" in t["benchmark"]["phase"]
    assert e.meter.summary()["spans"] == 0
    e.health = dict(gpu=["test", 7000, 8192], at=time.time())
    asyncio.run(e.tick(t))
    assert "4096" in t["benchmark"]["phase"] and t["state"] == "QUEUED"
    e.health["gpu"][1] = 1000
    assert not lab.gpu_reason(e)
    other = lab.enqueue(e, spec)
    other.update(active=True, call="pending")
    e.move(other, "RUNNING")
    assert "slot" in lab.gpu_reason(e)
    e.s.db.close()
    e = Engine(Store(tmp_path))
    for key in (t["id"], other["id"]):
        recovered = e.s.tasks[key]
        asyncio.run(e.tick(recovered))
        assert recovered["state"] == "WAITING_FOR_HUMAN"
        assert not (e.s.folder(recovered) / "runner.py").exists()
        with pytest.raises(ValueError):
            e.control(recovered, "retry")
        e.control(recovered, "cancel")
        assert recovered["state"] == "CANCELLED"
    e.s.db.close()


@pytest.mark.parametrize("ok", [True, False])
def test_one_episode_evidence(tmp_path, ok):
    spec = lab.Benchmark(mode="libero", task_id=2)
    totals = dict(n_episodes=1, n_success=int(ok), pc_success=100.0 * ok)
    row = dict(
        task_group="libero_spatial", task_id=2, metrics=dict(successes=[ok]), **totals
    )
    file = tmp_path / "evaluation/eval_info.json"
    file.parent.mkdir()

    def write(task=row, overall=totals):
        file.write_text(json.dumps(dict(per_task=[task], overall=overall)))

    write()
    assert lab.libero_result(tmp_path, spec)["success"] is ok
    for change in (
        {"task_id": 3},
        {"metrics": {"successes": ["yes"]}},
        {"metrics": {"successes": [ok, ok]}},
        {"n_episodes": 2},
    ):
        write(dict(row, **change))
        with pytest.raises(ValueError):
            lab.libero_result(tmp_path, spec)
    write(overall=dict(totals, n_success=int(not ok)))
    with pytest.raises(ValueError):
        lab.libero_result(tmp_path, spec)


def test_offline_asset_manifest(tmp_path, monkeypatch):
    policy = tmp_path / "smolvla_libero"
    policy.mkdir()
    monkeypatch.setattr(runner, "BASE", tmp_path)
    monkeypatch.setattr(runner, "POLICY", policy)
    rev = "a" * 40
    vlm = "b" * 40
    hub = tmp_path / "cache/hub" / ("models--" + runner.VLM.replace("/", "--"))
    (hub / "refs").mkdir(parents=True)
    (hub / "refs/main").write_text(vlm)
    (hub / "snapshots" / vlm).mkdir(parents=True)
    for filename in ("config.json", "tokenizer.json", "model.safetensors"):
        (hub / "snapshots" / vlm / filename).write_text("{}")
    config = json.dumps({"vlm_model_name": runner.VLM}).encode()
    (policy / "config.json").write_bytes(config)
    weights = policy / "model.safetensors"
    weights.write_bytes(b"mock")
    assets = {
        "lerobot/smolvla_libero": rev,
        runner.VLM: vlm,
        "policy_sha256": verification.digest(b"mock"),
        "config_sha256": verification.digest(config),
    }
    monkeypatch.setattr(runner, "PINS", tmp_path / "pins.json")
    runner.PINS.write_text(json.dumps(assets))
    (tmp_path / "assets.json").write_text(json.dumps(assets))
    assert runner.valid_assets(rev) and not runner.valid_assets(vlm)
    weights.write_bytes(b"bad")
    assert not runner.valid_assets(rev)
    assert runner.environment()["HF_HUB_OFFLINE"] == "1"
    assert lab.wsl_path(r"C:\Research Lab\trial") == "/mnt/c/Research Lab/trial"


def test_cartpole_rejects_validation_leak_and_tampering(tmp_path):
    path = "ppo-42/policy-2048.zip"
    (tmp_path / "ppo-42").mkdir()
    (tmp_path / path).write_bytes(b"fixture")
    h = dict(
        seeds=list(range(2**32 - 25, 2**32)),
        final=[100] * 25,
        selected=[100] * 25,
        selected_step=2048,
    )
    m = dict(
        step=2048,
        checkpoint=path,
        evaluation=123,
        seed_means=[123] * 5,
        evaluation_seeds=list(range(1042, 1047)),
        holdout=h,
    )
    r = dict(
        config=dict(seed=42, rounds=1),
        metrics=[m],
        checkpoints=[
            dict(step=2048, path=path, sha256=verification.digest(b"fixture"))
        ],
    )
    assert verification.cartpole(tmp_path, r)["delta"] == 0
    for changes in (
        dict(seeds=[1042] * 25),
        dict(final=[101] * 25),
        dict(selected_step=1),
        dict(selected=[999] * 25),
    ):
        m["holdout"] = dict(h, **changes)
        with pytest.raises(ValueError):
            verification.cartpole(tmp_path, r)
    m["holdout"] = h
    (tmp_path / path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        verification.cartpole(tmp_path, r)


def test_probe_never_publishes_missing_evidence(tmp_path, monkeypatch):
    e = Engine(Store(tmp_path))
    monkeypatch.setattr(lab, "capabilities", lambda: dict(probe=True))
    t = lab.enqueue(e, lab.Benchmark(mode="probe"))

    async def stub(e, t, argv, **kwargs):
        assert t["active"] and any(x["type"] == "intent" for x in e.s.events())
        return {"exit": 0, "stdout": "untrusted"}

    monkeypatch.setattr(lab.process, "run", stub)
    asyncio.run(e.tick(t))
    assert t["state"] == "FAILED" and "report" not in t
    assert "untrusted" not in json.dumps(e.s.events())
    e.s.db.close()


def test_runner_skips_a_blocked_graphics_device():
    class Egl:
        EGL_TRUE = 1
        EGL_PLATFORM_DEVICE_EXT = 0
        blocked = {"gpu"}

        def eglQueryDevicesEXT(self):
            return ["gpu", "software"]

        def eglGetPlatformDisplayEXT(self, _, device, __):
            return device

        def eglInitialize(self, display, *_):
            if display in self.blocked:
                raise OSError("Permission denied")
            return 1

    egl = Egl()
    assert runner.find_egl_device(egl) == 1
    env = runner.environment(1)
    assert env["MUJOCO_EGL_DEVICE_ID"] == "1"
    # Robosuite would read this as an EGL device number and override the choice.
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "MUJOCO_EGL_DEVICE_ID" not in runner.environment()
    egl.blocked = {"gpu", "software"}
    assert runner.find_egl_device(egl) is None
