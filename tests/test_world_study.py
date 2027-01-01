"""World model studies run by the controller. Uses made-up data on the CPU."""

import asyncio
import json
import shutil
import sys
import time

import pytest
from conftest import local_client
from test_flow import H

from backend import cli, gateway, lifecycle, world_study
from backend.engine import Engine
from backend.store import Store

HAS_TORCH = True
try:
    import numpy  # noqa: F401
    import torch  # noqa: F401
except ImportError:
    HAS_TORCH = False
runs_jobs = pytest.mark.skipif(
    not HAS_TORCH or sys.platform == "win32", reason="Needs torch on Linux"
)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("KINEMETIS_WORLD_PYTHON", sys.executable)
    monkeypatch.delenv("KINEMETIS_WORLD_DATA", raising=False)
    monkeypatch.delenv("KINEMETIS_ALLOW_WORLD", raising=False)


def study(e, **kw):
    return world_study.create(e, world_study.Request(updates=25, **kw))


async def until(e, condition, seconds=240):
    """Run the scheduler until the condition holds, then stop it as a closed app would."""
    runner = asyncio.create_task(e.run())
    try:
        async with asyncio.timeout(seconds):
            while not condition():
                await asyncio.sleep(0.02)
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)
        await e.experiments.close()


def stopped(t):
    return lambda: t["state"] in lifecycle.STOP


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One completed study, shared by the tests that only read it or edit a copy."""
    if not HAS_TORCH or sys.platform == "win32":
        pytest.skip("Needs torch on Linux")
    root = tmp_path_factory.mktemp("world")
    patch = pytest.MonkeyPatch()
    patch.setenv("KINEMETIS_WORLD_PYTHON", sys.executable)
    e = Engine(Store(root), 0.005)
    t = study(e)
    asyncio.run(until(e, stopped(t)))
    e.s.db.close()
    patch.undo()
    assert t["state"] == "COMPLETED", (t["gate"], t.get("error"))
    return root, t["id"]


@pytest.fixture
def copy(finished, tmp_path):
    root, key = finished
    shutil.copytree(root, tmp_path / "copy")
    e = Engine(Store(tmp_path / "copy"), 0.005)
    yield e, e.s.tasks[key]
    e.s.db.close()


def test_one_request_reaches_a_checked_finding(copy):
    e, t = copy
    w = t["world"]
    assert all(j["state"] == "done" for j in w["jobs"]) and len(w["jobs"]) == 13
    assert w["negotiation"]["status"] == "accepted"
    assert "made up" in t["report"] and "Evidence negotiation" in t["report"]
    assert world_study.uncited(t["report"].split("## Evidence")[0], []) != []
    assert not e.s.all("memory")  # Practice results are not remembered as findings.
    told = gateway.finding(t)
    assert told["made_up_data"] and told["debate"] and told["next_question"]
    assert gateway.summary(t)["result"]["outcome"] == w["verified"]["outcome"]
    order = [
        x["message"]
        for x in e.s.events(limit=5000)
        if x["type"] in ("request", "frozen") or x["message"].startswith("Training")
    ]
    assert order[:4] == [
        "Proposal",
        "Scrutiny",
        "Plan fixed before training",
        "Training on real actions, seed 0",
    ]
    assert world_study.bundle(e, t)[:2] == b"PK"


@pytest.mark.parametrize("name", ["forecasts-1.npz", "real-0.pt", "seeds.json"])
def test_changed_evidence_cannot_be_exported(copy, name):
    e, t = copy
    path = e.s.folder(t) / "study" / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        world_study.bundle(e, t)


def test_changed_file_blocks_the_finding(copy):
    e, t = copy
    t.pop("report")
    t["world"]["phase"] = "Publish"
    t["state"] = "WAITING_FOR_REVIEW"
    path = e.s.folder(t) / "study/forecasts-0.npz"
    path.write_bytes(path.read_bytes() + b" ")
    asyncio.run(e.tick(t))
    assert t["state"] == "WAITING_FOR_HUMAN" and "report" not in t
    for command in ("retry", "override", "resume"):
        with pytest.raises(ValueError):
            e.control(t, command)


def test_wrong_number_blocks_the_finding_even_with_matching_hashes(copy):
    e, t = copy
    folder, w = e.s.folder(t) / "study", t["world"]
    report = json.loads((folder / "seeds.json").read_text())
    report["horizons"]["10"]["bowl_moving"]["real_mm"][0] -= 1
    (folder / "seeds.json").write_text(json.dumps(report))
    files = {**w["files"], "seeds.json": world_study.file_hash(folder / "seeds.json")}
    again = json.loads((folder / "recheck.json").read_text())
    again["seeds_sha256"] = files["seeds.json"]
    (folder / "recheck.json").write_text(json.dumps(again))
    files["recheck.json"] = world_study.file_hash(folder / "recheck.json")
    with pytest.raises(ValueError, match="not reproduced"):
        world_study.checked(folder, w["config"], files)


@runs_jobs
def test_separate_recheck_finds_a_wrong_number_in_each_part(copy):
    from worldmodel import verify

    e, t = copy
    folder = e.s.folder(t) / "study"
    assert verify.recheck(folder / "data", folder, draws=200)["horizons"]
    original = json.loads((folder / "seeds.json").read_text())
    for part in verify.PARTS:
        report = json.loads(json.dumps(original))
        report["horizons"]["5"][part]["shuffled_mm"][2] += 0.02
        (folder / "seeds.json").write_text(json.dumps(report))
        wrong = verify.recheck(folder / "data", folder, draws=2000)["mismatches"]
        assert any(row[:3] == [5, part, "shuffled_mm"] for row in wrong)


def test_agents_cannot_contradict_or_invent_numbers(copy):
    _, t = copy
    w = t["world"]
    v = w["verified"]
    good = dict(w["analysis"])
    assert world_study.supported(w, world_study.Reading, good) is None
    other = "Tied" if v["outcome"] != "Tied" else "Improved"
    for change in (
        {"outcome": other},
        {"lead_mm": v["delta"] + 1},
        {"summary": "The error fell to 987.6 mm."},
    ):
        assert world_study.supported(w, world_study.Reading, {**good, **change})
    assert world_study.uncited("about 4.6 mm or 5 mm", [4.5531, -4.96]) == []
    assert world_study.uncited("4.7 mm", [4.5531]) == ["4.7"]


def test_proposal_sets_what_runs_and_is_challenged_first(tmp_path, monkeypatch):
    e = Engine(Store(tmp_path), 0.005)
    t = world_study.create(e, world_study.Request(updates=100))
    replies = [
        world_study.Proposal(
            summary="Short", hypothesis="h", expected="Tied", updates=100
        ),
        world_study.Scrutiny(summary="Use fewer updates", decision="revise"),
        world_study.Proposal(
            summary="Shorter", hypothesis="h", expected="Tied", updates=40
        ),
        world_study.Scrutiny(summary="Fine", decision="accept"),
    ]
    monkeypatch.setattr(world_study, "scripted", lambda *_: replies.pop(0))
    for _ in range(4):
        assert not t["world"]["jobs"]
        asyncio.run(e.tick(t))
    plan = json.loads((e.s.folder(t) / "study/study.json").read_text())
    assert plan["updates"] == 40 and t["world"]["phase"] == "Work"
    assert len(t["world"]["revisions"]) == 1
    # Out of range proposals stop before any job.
    t = world_study.create(e, world_study.Request(updates=100))
    replies.append(
        world_study.Proposal(
            summary="Long", hypothesis="h", expected="Tied", updates=5000
        )
    )
    asyncio.run(e.tick(t))
    assert t["state"] == "WAITING_FOR_HUMAN" and not t["world"]["jobs"]
    e.control(t, "retry")
    assert t["state"] == "PLANNING" and t["world"]["phase"] == "Propose"
    e.s.db.close()


def test_changed_code_stops_a_study(tmp_path, monkeypatch):
    e = Engine(Store(tmp_path), 0.005)
    t = study(e)
    for _ in range(2):
        asyncio.run(e.tick(t))
    monkeypatch.setattr(world_study, "code_hash", lambda: "0" * 64)
    asyncio.run(e.tick(t))
    assert t["state"] == "WAITING_FOR_HUMAN" and "code changed" in t["gate"]
    with pytest.raises(ValueError):
        e.control(t, "retry")
    e.s.db.close()


def training(t, arm="real"):
    return next(
        (j for j in t["world"]["jobs"] if j["stage"] == "train" and j["arm"] == arm), {}
    )


@runs_jobs
def test_killed_training_resumes_and_gives_the_same_weights(tmp_path):
    e = Engine(Store(tmp_path), 0.005)
    t = world_study.create(e, world_study.Request(updates=150))
    folder = e.s.folder(t) / "study"
    record = folder / "real-0.resume.json"
    asyncio.run(until(e, record.exists))
    assert training(t)["state"] == "running" and not (folder / "real-0.pt").exists()
    e.s.db.close()

    e = Engine(Store(tmp_path), 0.005)
    t = e.s.tasks[t["id"]]
    assert t["state"] == "RUNNING" and training(t)["state"] == "interrupted"
    asyncio.run(until(e, lambda: training(t)["state"] == "done"))
    assert training(t)["restarts"] == 1 and not record.exists()
    resumed = torch.load(folder / "real-0.pt", weights_only=True)
    (folder / "real-0.pt").unlink()
    t["world"]["files"].pop("real-0.pt")
    training(t)["state"] = "waiting"
    asyncio.run(until(e, lambda: training(t)["state"] == "done"))
    straight = torch.load(folder / "real-0.pt", weights_only=True)
    assert resumed["log"] == straight["log"]
    for name, value in straight["model"].items():
        assert torch.equal(value, resumed["model"][name])
    e.s.db.close()


@runs_jobs
def test_changed_checkpoint_is_never_resumed(tmp_path):
    e = Engine(Store(tmp_path), 0.005)
    t = world_study.create(e, world_study.Request(updates=150))
    folder = e.s.folder(t) / "study"
    asyncio.run(until(e, (folder / "real-0.resume.json").exists))
    e.s.db.close()
    saved = next(folder.glob("real-0.step-*.pt"))
    saved.write_bytes(saved.read_bytes() + b" ")
    e = Engine(Store(tmp_path), 0.005)
    t = e.s.tasks[t["id"]]
    asyncio.run(until(e, stopped(t)))
    assert t["state"] == "WAITING_FOR_HUMAN" and "checkpoint changed" in t["gate"]
    assert not (folder / "real-0.pt").exists()
    e.s.db.close()


@runs_jobs
def test_pause_saves_progress_and_time_limit_stops(tmp_path):
    e = Engine(Store(tmp_path), 0.005)
    t = world_study.create(e, world_study.Request(updates=2000))
    folder = e.s.folder(t) / "study"

    async def exercise():
        runner = asyncio.create_task(e.run())
        try:
            async with asyncio.timeout(120):
                while not (t["world"].get("progress") or {}).get("done"):
                    await asyncio.sleep(0.02)
                e.control(t, "pause")
                while t["state"] != "PAUSED":
                    await asyncio.sleep(0.02)
                assert (folder / "real-0.resume.json").exists()
                assert training(t)["state"] == "waiting"
                t["world"]["config"]["minutes"] = t["world"]["spent"] / 60 + 0.05
                e.control(t, "resume")
                while t["state"] not in lifecycle.STOP:
                    await asyncio.sleep(0.02)
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
            await e.experiments.close()

    asyncio.run(exercise())
    assert t["state"] == "WAITING_FOR_HUMAN" and "time limit" in t["gate"]
    with pytest.raises(ValueError):
        e.control(t, "retry")
    e.s.db.close()


@runs_jobs
def test_worker_stops_itself_when_the_controller_disappears(tmp_path):
    import subprocess

    lease = tmp_path / "lease"
    lease.write_text("1")
    code = (
        "import sys, time; sys.path.insert(0, sys.argv[1]);"
        "from pathlib import Path; from worldmodel.study import Lease;"
        "Lease(Path(sys.argv[2]), lost=1, poll=0.1); time.sleep(30)"
    )
    argv = [sys.executable, "-c", code, str(world_study.ROOT), str(lease)]
    began = time.monotonic()
    assert subprocess.run(argv, timeout=20).returncode == world_study.STOPPED
    assert time.monotonic() - began < 15


def test_real_study_needs_server_permission_and_confirmation(tmp_path, monkeypatch):
    with local_client(tmp_path, 5, H) as c:
        url = "/api/world-studies"
        assert c.post(url, json={"practice": False, "confirm": True}).status_code == 403
        monkeypatch.setenv("KINEMETIS_WORLD_DATA", "/data")
        monkeypatch.setenv("KINEMETIS_ALLOW_WORLD", "1")
        assert c.get("/api/state").json()["world_study"]["gpu"]
        assert c.post(url, json={"practice": False}).status_code == 403
        for bad in ({"seeds": [1, 1, 2]}, {"seeds": [1]}, {"argv": []}):
            assert c.post(url, json=bad).status_code == 422
        made = c.post(url, json={"practice": False, "confirm": True}).json()
        assert made["world"]["config"]["updates"] == 2000
        assert made["world"]["config"]["negotiate"] is True
        assert c.get(f"/api/gateway/tasks/{made['id']}/finding").status_code == 409
        c.post(f"/api/tasks/{made['id']}/cancel", json={}).raise_for_status()
        monkeypatch.delenv("KINEMETIS_WORLD_PYTHON")
        assert c.post(url, json={}).status_code == 409
        grant = {"grant_id": "world-001", "protocol": "world-practice"}
        assert c.post("/api/gateway/studies", json=grant).status_code == 409
        monkeypatch.setenv("KINEMETIS_WORLD_PYTHON", sys.executable)
        # The refused attempt did not use up the grant.
        sent = c.post("/api/gateway/studies", json=grant).json()
        assert sent["protocol"] == "world" and sent["made_up_data"]


def test_world_study_from_the_cli():
    calls = []

    async def request(*args):
        calls.append(args)
        return dict(id="a", state="PLANNING", tokens=0, cost=0, created=0)

    def run(line):
        args = cli.parser().parse_args(line.split())
        return asyncio.run(cli.dispatch(args, request))

    run("research run --protocol world")
    assert calls[-1][1] == "/api/world-studies" and calls[-1][2]["practice"]
    run("research run --protocol world --gpu --minutes 200")
    assert calls[-1][2] == {
        "practice": False,
        "confirm": True,
        "configured": False,
        "dollars": 0,
        "minutes": 200,
    }
    run("research run")
    assert calls[-1][2]["negotiate"] is True
    run("research run --no-negotiate")
    assert calls[-1][2]["negotiate"] is False
    for bad in ("--protocol world --rates 0.5", "--gpu", "--protocol world --seed 3"):
        with pytest.raises(ValueError):
            run("research run " + bad)


def test_robot_data_check_passes_or_fails():
    pytest.importorskip("numpy")
    from worldmodel.contract import judge

    demo = {
        "arm_recording_shift": 1,
        "arm_error_mm_by_shift": {"0": 7.4, "1": 0.3},
        "image_best": "same@t+1",
        "action_to_motion_correlation": [0.91, 0.98, 0.95],
        "action_range": [-1.0, 1.0],
        "gripper_values": [-1.0, 1.0],
        "finger_change_when_positive_mm": -30.0,
        "bowl_travel_mm": 220.0,
    }
    good = {
        "control_hz": 20,
        "controller": {"control_delta": True},
        "demos": {f"demo_{i}": demo for i in range(3)},
    }
    assert judge(good)["passed"]
    for change in (
        {"arm_recording_shift": 0},
        {"image_best": "rotate_180@t+1"},
        {"action_to_motion_correlation": [0.9, 0.9, -0.9]},
        {"gripper_values": [0.0, 1.0]},
    ):
        bad = {**good, "demos": {**good["demos"], "demo_1": {**demo, **change}}}
        assert not judge(bad)["passed"]
    assert not judge({**good, "control_hz": 10})["passed"]
    assert not judge({})["passed"]
