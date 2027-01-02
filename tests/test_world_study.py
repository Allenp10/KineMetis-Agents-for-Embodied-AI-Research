"""World model studies that the app runs by itself. A stand-in worker replaces every Linux job."""

import asyncio
import io
import json
import socket
import time
import zipfile

import httpx
import psutil
import pytest
import uvicorn
from conftest import local_client
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_flow import H
from world_fixture import fake_jobs, write

from backend import cli, gateway, negotiation, study, world_study
from backend.engine import Engine
from backend.lifecycle import STOP
from backend.main import create_app
from backend.store import Store

URL = "/api/world-model/studies"
PRACTICE = {"data": "practice"}
REAL = {"data": "table_center", "gpu_minutes": 200, "allow_gpu": True}


@pytest.fixture
def faults(tmp_path, monkeypatch):
    """Say what goes wrong in one attempt of a job. Everything else succeeds."""
    file = tmp_path / "behavior.json"
    (tmp_path / "data").mkdir()

    def choose(**what):
        file.write_text(json.dumps({k.replace("_", "-"): v for k, v in what.items()}))

    fake_jobs(monkeypatch.setattr, file)
    monkeypatch.setenv("WORLD_MODELS_DIR", str(tmp_path / "page"))
    return choose


@pytest.fixture
def client(tmp_path, faults):
    with local_client(tmp_path / "data", 0.005, H) as made:
        yield made


def find(client, key):
    return next(t for t in client.get("/api/state").json()["tasks"] if t["id"] == key)


def until(client, key, ready=lambda t: t["state"] in STOP, seconds=40):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready(t := find(client, key)):
            return t
        time.sleep(0.03)
    pytest.fail(f"Still waiting. State {t['state']}, phase {t['research']['phase']}")


def begin(client, **options):
    response = client.post(URL, json=PRACTICE | options)
    response.raise_for_status()
    return response.json()["id"]


def finish(client, **options):
    return until(client, begin(client, **options))


def job(t, key):
    return next(j for j in t["research"]["jobs"] if j["id"] == key)


def order(client, t, name):
    url = f"/api/files/{t['id']}?name=jobs/{name}.json"
    return json.loads(client.get(url).text)


def test_one_request_goes_from_proposal_to_saved_finding(client, tmp_path):
    t = finish(client)
    assert t["state"] == "COMPLETED", t["gate"]
    r = t["research"]
    assert [j["status"] for j in r["jobs"]] == ["done"] * 14
    assert all(j["attempts"] == 1 for j in r["jobs"])
    # Both agents spoke before anything ran, and the plan was fixed before the first job.
    assert set(r["plan"]) == {"proposal", "question", "answer", "approval"}
    events = client.get(f"/api/events?task={t['id']}").json()
    kinds = [x["type"] for x in events]
    assert kinds.count("plan") == 1 and kinds.index("plan") < kinds.index("intent")
    assert kinds.index("request") < kinds.index("plan")
    assert r["verified"]["outcome"] == "Improved"
    assert r["negotiation"]["status"] == "accepted"
    assert "Made" not in t["report"] and "## Plan" in t["report"]
    assert "Synthetic test data" in t["report"] and "## Jobs" in t["report"]
    state = client.get("/api/state").json()
    assert not state["memory"], "Made-up results must not become shared knowledge"
    assert t["tokens"] == 0 and t["cost"] == 0
    # The finished study can be exported, and its forecasts opened on the page.
    bundle = client.get(f"/api/research/{t['id']}/bundle")
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as z:
        names = set(z.namelist())
    assert {"report.md", "evidence.json", "manifest.json", "seeds.json"} <= names
    assert {"jobs/train-candidate-0-1.json", "code/worldmodel/dynamics.py"} <= names
    shown = client.get(f"/api/world-model?study={t['id']}").json()
    assert shown["sha256"] == r["verified"]["manifest"]
    url = f"/api/world-model/files/demo_1.png?study={t['id']}"
    assert client.get(url).status_code == 200
    assert client.get("/api/world-model/files/demo_1.png").status_code == 404
    assert not client.get("/api/world-model").json()["ready"]
    summary = client.get(f"/api/gateway/tasks/{t['id']}").json()
    assert (
        summary["protocol"] == "world_study" and "more accurately" in summary["finding"]
    )
    assert summary["study"]["jobs_done"] == summary["study"]["jobs"] == 14
    assert summary["study"]["models"] == ["Real actions", "Shuffled actions"]
    assert summary["result"]["horizon"] == 10


def test_real_data_result_becomes_shared_knowledge(client, tmp_path, monkeypatch):
    monkeypatch.setattr(study.benchmarks, "gpu_reason", lambda *_: "")
    t = finish(client, **REAL)
    assert t["state"] == "COMPLETED", t["gate"]
    memory = client.get("/api/state").json()["memory"]
    assert len(memory) == 1 and "more accurately" in json.dumps(memory)
    spans = client.get("/api/budget/compute").json()["recent"]
    used = {s["run_id"]: s["gpu_slot"] for s in spans if s["run_id"]}
    assert used["reader-vjepa2"] and used["train-candidate-0"]
    assert used["forecast-2"] and used["export"]
    assert not used["check"] and not used["score"] and not used["recheck"]


def test_no_improvement_is_a_finding_too(client):
    t = finish(client, data="practice_random")
    assert t["state"] == "COMPLETED", t["gate"]
    assert t["research"]["verified"]["outcome"] == "Tied"
    assert "The first had the lower error in 0 of 3" in t["research"]["finding"]


@pytest.mark.parametrize(
    "compare,new,usual,words",
    [
        ("encoder", "blurred", "sharp", "less accurately than the one using Encoder A"),
        ("history", 5, 1, "that sees 5 past frames predicted the moving bowl"),
        ("updates", 200, 100, "than the one trained for 100 updates"),
        ("recordings", 10, 24, "trained on 10 recordings"),
    ],
)
def test_two_values_of_any_setting_can_be_compared(client, compare, new, usual, words):
    t = finish(client, compare=compare, candidate=new, **{compare: usual})
    assert t["state"] == "COMPLETED", t["gate"]
    r = t["research"]
    used = {
        arm: order(client, t, f"train-{arm}-2-1")["versions"][arm]
        for arm in world_study.ARMS
    }
    assert used["candidate"] == used["baseline"] | {compare: new}
    assert used["baseline"][compare] == usual
    assert used["baseline"]["actions"] == "real"
    readers = [j["encoder"] for j in r["jobs"] if j["stage"] == "reader"]
    assert readers == (["blurred", "sharp"] if compare == "encoder" else ["sharp"])
    # Both versions start at the same moments, where the longer history is complete.
    first = order(client, t, "forecast-0-1")
    assert first["first"] == (4 if compare == "history" else 2) and first["main"] == 25
    assert r["verified"]["horizon"] == 25 and words in r["finding"]
    assert r["verified"]["outcome"] == (
        "Declined" if compare == "encoder" else "Improved"
    )


def proposing(monkeypatch, changes):
    """An engineer that asks for these settings. Everything else stays scripted."""
    original = world_study.scripted

    def reply(t, kind, data):
        made = original(t, kind, data)
        if kind is study.Proposal:
            made = made.model_copy(update={"changes": changes})
        return made

    monkeypatch.setattr(world_study, "scripted", reply)


def test_what_the_agents_choose_is_what_runs(client, monkeypatch):
    chosen = {"encoder": "blurred", "history": 2, "updates": 200, "recordings": 12}
    proposing(monkeypatch, chosen)
    t = finish(client)
    assert t["state"] == "COMPLETED", t["gate"]
    r = t["research"]
    assert {k: r["config"][k] for k in chosen} == chosen
    assert r["requested"]["encoder"] == "sharp" and r["requested"]["history"] == 3
    for arm, actions in (("candidate", "real"), ("baseline", "shuffled")):
        for seed in range(3):
            told = order(client, t, f"train-{arm}-{seed}-1")
            assert told["versions"][arm] == chosen | {"actions": actions}
    assert [j["encoder"] for j in r["jobs"] if j["stage"] == "reader"] == ["blurred"]
    assert "Encoder B (blurred), 2 past frames, 200 updates" in t["report"]


def test_killed_training_resumes_from_its_checkpoint(client, faults):
    faults(train_candidate_0_1="die", train_baseline_1_1="die")
    t = finish(client)
    assert t["state"] == "COMPLETED", t["gate"]
    assert (
        job(t, "train-candidate-0")["attempts"]
        == job(t, "train-baseline-1")["attempts"]
    )
    first, second = (order(client, t, f"train-candidate-0-{n}") for n in (1, 2))
    assert first["resume"] is None and second["resume"]["step"] == 50
    assert {k: v for k, v in first.items() if k != "resume"} == {
        k: v for k, v in second.items() if k != "resume"
    }
    # The journal shows that the checkpoint was recorded before it was used.
    events = client.get(f"/api/events?task={t['id']}").json()
    known = [e["sha256"] for e in events if e["type"] == "checkpoint"]
    assert second["resume"]["sha256"] in known


def test_training_that_keeps_dying_stops_and_asks(client, faults):
    faults(**{f"train_candidate_0_{n}": "die" for n in range(1, 6)})
    t = finish(client)
    assert t["state"] == "PAUSED" and "continue from its checkpoint" in t["gate"]
    assert job(t, "train-candidate-0")["attempts"] == 1 + study.RESUMES
    client.post(f"/api/tasks/{t['id']}/resume", json={}).raise_for_status()
    faults()
    assert until(client, t["id"])["state"] == "COMPLETED"


@pytest.mark.parametrize(
    "name,fault", [("train_candidate_0_1", "die early"), ("forecast_0_1", "die early")]
)
def test_other_interrupted_work_is_never_repeated_alone(client, faults, name, fault):
    faults(**{name: fault})
    t = finish(client)
    assert t["state"] == "PAUSED" and "run it again" in t["gate"]
    key = name[:-2].replace("_", "-")
    assert job(t, key)["attempts"] == 1
    client.post(f"/api/tasks/{t['id']}/resume", json={}).raise_for_status()
    t = until(client, t["id"])
    assert t["state"] == "COMPLETED" and job(t, key)["attempts"] == 2


@pytest.mark.parametrize("reason", ["memory", "hot", "busy", "environment"])
def test_problems_the_operator_can_fix_pause_the_study(client, faults, reason):
    faults(check_1=f"fail {reason}")
    t = finish(client)
    assert t["state"] == "PAUSED"
    assert t["gate"] == f"Check the recordings: {study.WAIT[reason]}"
    assert client.post(f"/api/tasks/{t['id']}/resume", json={}).status_code == 200


@pytest.mark.parametrize(
    "name,fault",
    [
        ("check_1", "fail changed"),
        ("train_candidate_0_1", "fail diverged"),
        ("train_candidate_0_1", "fail code"),
        ("train_candidate_0_1", "extra file"),
        ("train_candidate_0_1", "no result"),
        # A later job notices that an earlier output is no longer the recorded one.
        ("train_baseline_0_1", "change earlier"),
        ("export_1", "wrong number"),
        ("export_1", "other model"),
        ("export_1", "other seeds"),
        ("export_1", "other settings"),
        ("export_1", "other start"),
        ("export_1", "change order"),
        ("export_1", "change code"),
    ],
)
def test_changed_files_and_wrong_numbers_block_the_finding(client, faults, name, fault):
    faults(**{name: fault})
    t = finish(client)
    assert t["state"] == "WAITING_FOR_HUMAN", t["state"]
    assert "report" not in t and "finding" not in t["research"]
    assert "verified" not in t["research"]
    assert client.get(f"/api/research/{t['id']}/bundle").status_code == 409
    assert client.get(f"/api/world-model?study={t['id']}").status_code == 404
    for command in ("resume", "retry", "override"):
        assert (
            client.post(f"/api/tasks/{t['id']}/{command}", json={}).status_code == 400
        )
    # Nothing blocks a fresh start.
    client.post(URL, json=PRACTICE).raise_for_status()


def test_forecasts_changed_after_the_debate_are_not_published(
    client, tmp_path, monkeypatch
):
    original = world_study.scripted

    def change(t, kind, data):
        if kind is study.Verdict:
            place = tmp_path / "data/work" / t["id"] / "forecasts"
            write(place, candidate=(5, 5, 5))
        return original(t, kind, data)

    monkeypatch.setattr(world_study, "scripted", change)
    t = finish(client)
    assert t["state"] == "WAITING_FOR_HUMAN" and "report" not in t


def test_printed_text_never_reaches_the_record(client, faults):
    faults(check_1="noise")
    t = finish(client)
    assert t["state"] == "COMPLETED", t["gate"]
    events = json.dumps(client.get(f"/api/events?task={t['id']}").json())
    assert "private detail" not in events + json.dumps(t)


def test_pause_frees_the_computer_and_resume_continues(client, tmp_path, faults):
    faults(train_candidate_0_1="hang")
    key = begin(client)
    t = until(client, key, lambda t: progress(t, "train-candidate-0") == 50)
    assert workers(tmp_path)
    began = time.monotonic()
    client.post(f"/api/tasks/{key}/pause", json={}).raise_for_status()
    t = until(client, key)
    assert t["state"] == "PAUSED" and time.monotonic() - began < 5
    assert "last checkpoint" in t["gate"] and not workers(tmp_path)
    client.post(f"/api/tasks/{key}/resume", json={}).raise_for_status()
    t = until(client, key)
    assert t["state"] == "COMPLETED", t["gate"]
    assert order(client, t, "train-candidate-0-2")["resume"]["step"] == 50


def test_cancel_stops_the_job(client, tmp_path, faults):
    faults(train_candidate_0_1="hang")
    key = begin(client)
    until(client, key, lambda t: progress(t, "train-candidate-0") == 50)
    client.post(f"/api/tasks/{key}/cancel", json={}).raise_for_status()
    until(client, key, lambda t: not t["active"])
    assert not workers(tmp_path)
    assert find(client, key)["state"] == "CANCELLED"


def progress(t, key):
    jobs = {j["id"]: j for j in t["research"]["jobs"]}
    return (jobs.get(key, {}).get("progress") or {}).get("step")


def workers(place):
    """Worker processes of this test only, because tests may run side by side."""
    mine = str(place / "behavior.json")
    return {
        p.pid
        for p in psutil.process_iter(["cmdline"])
        if mine in (p.info["cmdline"] or [])
    }


def test_closing_and_opening_the_app_continues_the_study(tmp_path, faults):
    faults(train_candidate_0_1="hang")
    with local_client(tmp_path / "data", 0.005, H) as client:
        key = begin(client)
        until(client, key, lambda t: progress(t, "train-candidate-0") == 50)
    assert not workers(tmp_path)
    with local_client(tmp_path / "data", 0.005, H) as client:
        # No command is sent. The study continues from its recorded checkpoint.
        t = until(client, key)
        assert t["state"] == "COMPLETED", t["gate"]
        assert order(client, t, "train-candidate-0-2")["resume"]["step"] == 50


@pytest.mark.parametrize("stage,state", [("train", "RUNNING"), ("score", "PAUSED")])
def test_a_crash_follows_the_same_rule(tmp_path, faults, stage, state):
    """The record left by a crash still says that a job is running."""
    e = Engine(Store(tmp_path / "data"))
    t = world_study.create(e, world_study.Request(data="practice"))
    asyncio.run(until_running(e, t))
    jobs = t["research"]["jobs"]
    current = next(j for j in jobs if j["stage"] == stage)
    for j in jobs[: jobs.index(current)]:
        j.update(status="done", files={}, facts={})
    current.update(status="running", attempts=1, started=time.time())
    if stage == "train":
        current["checkpoint"] = {"step": 50, "sha256": "0" * 64}
    t.update(active=True, call="0" * 12)
    with e.s.db:
        e.s.put("task", t)
    e.s.db.close()
    e = Engine(Store(tmp_path / "data"))
    t = e.s.tasks[t["id"]]
    current = next(j for j in t["research"]["jobs"] if j["stage"] == stage)
    assert t["state"] == "RUNNING" and not t["active"]
    assert current["status"] == "interrupted"
    asyncio.run(e.tick(t))
    assert current["attempts"] == (2 if stage == "train" else 1)
    if stage == "score":
        assert t["state"] == "PAUSED"
    else:
        # The checkpoint does not exist here, so the job refused to use it.
        assert t["state"] == "WAITING_FOR_HUMAN"
    e.s.db.close()


async def until_running(e, t):
    while t["research"]["phase"] != "Run":
        await e.tick(t)


def test_gpu_time_needs_approval_and_a_limit(client):
    for body, text in (
        (REAL | {"allow_gpu": False}, "Approve the GPU time"),
        (REAL | {"gpu_minutes": 0}, "GPU limit of at least 10"),
        ({"data": "practice", "gpu_minutes": 20}, "does not use the GPU"),
        ({"data": "practice", "seeds": [1, 1, 2]}, "three different seeds"),
        ({"data": "practice", "updates": 50}, "must be from 100 to 4,000"),
        ({"data": "practice", "history": 6}, "must be from 1 to 5"),
        ({"data": "practice", "recordings": 30}, "must be from 4 to 24"),
        ({"data": "practice", "encoder": "dinov2"}, "must be one of Encoder A"),
        ({"data": "practice", "compare": "encoder"}, "new version should use"),
        (
            {"data": "practice", "compare": "history", "candidate": 3},
            "two versions are the same",
        ),
    ):
        response = client.post(URL, json=body)
        assert response.status_code == 409 and text in response.json()["detail"]
    for body in (
        {"data": "other"},
        {"command": "rm"},
        {"seeds": [0, 1, 2, 3]},
        {"compare": "seeds"},
        {"history": "many"},
        {"encoder": "x" * 21},
    ):
        assert client.post(URL, json=body).status_code == 422
    assert client.post(
        URL, json=PRACTICE, headers={"Authorization": ""}
    ).status_code in (
        401,
        403,
    )
    assert not client.get("/api/state").json()["tasks"]


def test_a_preview_says_what_would_run_and_starts_nothing(client):
    url = URL + "/preview"
    shown = client.post(
        url, json={"compare": "encoder", "candidate": "dinov2", "recordings": 20}
    ).json()
    assert shown["question"].endswith("with DINOv2 than with V-JEPA 2?")
    assert shown["shared"] == "3 past frames, 2,000 updates, 20 training recordings"
    assert shown["open"] == ["history", "updates"] and shown["main"] == 25
    assert shown["jobs"] == 15 and 100 < shown["minutes"] < shown["suggested"] <= 300
    wrong = client.post(url, json={"compare": "encoder", "candidate": "sharp"})
    assert wrong.status_code == 409 and "V-JEPA 2, DINOv2" in wrong.json()["detail"]
    assert not client.get("/api/state").json()["tasks"]


def test_agents_cut_the_plan_to_fit_the_limit(client, monkeypatch):
    monkeypatch.setattr(study.benchmarks, "gpu_reason", lambda *_: "")
    t = finish(client, **REAL | {"gpu_minutes": 60})
    assert t["state"] == "COMPLETED", t["gate"]
    r = t["research"]
    assert r["plan"]["question"]["concern"] == "cost"
    assert r["plan"]["answer"]["position"] == "amend"
    assert r["requested"]["updates"] == 2000 and r["config"]["updates"] == 450
    assert r["estimate"] <= 60
    # The agreed number is what actually ran, for both versions and every seed.
    used = {
        order(client, t, f"train-{a}-{s}-1")["versions"][a]["updates"]
        for a in world_study.ARMS
        for s in range(3)
    }
    assert used == {450}


def test_a_plan_that_cannot_fit_never_runs(client):
    t = finish(client, **REAL | {"gpu_minutes": 10})
    assert t["state"] == "WAITING_FOR_HUMAN" and "Nothing ran" in t["gate"]
    assert t["research"]["jobs"] == []


@pytest.mark.parametrize(
    "changes",
    [
        {"updates": 4001},
        {"updates": 10},
        {"history": 6},
        {"recordings": 25},
        {"encoder": "vjepa2"},
        {"encoder": 1},
        {"seeds": 1},
        {"gpu_minutes": 700},
        {"compare": "history"},
        {"data": "table_center"},
    ],
)
def test_agents_cannot_go_past_the_limits(client, monkeypatch, changes):
    proposing(monkeypatch, changes)
    t = finish(client)
    assert t["state"] == "WAITING_FOR_HUMAN" and "outside your limits" in t["gate"]
    assert t["research"]["jobs"] == []
    r = t["research"]
    assert {k: r["config"][k] for k in r["requested"]} == r["requested"]


@pytest.mark.parametrize(
    "fixed,changes",
    [
        ({"history": 3}, {"history": 2}),
        ({"encoder": "sharp"}, {"encoder": "blurred"}),
        ({"recordings": 24}, {"recordings": 10}),
        ({"updates": 200}, {"updates": 300}),
        ({"compare": "history", "candidate": 5}, {"history": 1}),
        ({"compare": "history", "candidate": 5}, {"candidate": 4}),
        ({"compare": "updates", "candidate": 200}, {"updates": 150}),
    ],
)
def test_agents_cannot_change_what_the_operator_fixed(
    client, monkeypatch, fixed, changes
):
    proposing(monkeypatch, changes)
    t = finish(client, **fixed)
    assert t["state"] == "WAITING_FOR_HUMAN" and "outside your limits" in t["gate"]
    assert t["research"]["jobs"] == []


def test_agents_may_always_shorten_the_training(client, monkeypatch):
    proposing(monkeypatch, {"updates": 100})
    t = finish(client, updates=200)
    assert t["state"] == "COMPLETED" and t["research"]["config"]["updates"] == 100


def test_approval_cannot_override_the_limit(client, monkeypatch):
    original = world_study.scripted

    def careless(t, kind, data):
        if kind is study.Answer:
            return kind(position="defend", summary="It will fit.")
        if kind is study.Approval:
            return kind(decision="approve", summary="Fine.")
        return original(t, kind, data)

    monkeypatch.setattr(world_study, "scripted", careless)
    t = finish(client, **REAL | {"gpu_minutes": 60})
    assert t["state"] == "WAITING_FOR_HUMAN" and "the limit is 60" in t["gate"]
    assert t["research"]["jobs"] == []


def test_the_gpu_limit_stops_the_job_and_resume_allows_more(
    tmp_path, faults, monkeypatch
):
    monkeypatch.setattr(study.benchmarks, "gpu_reason", lambda *_: "")
    monkeypatch.setattr(study, "SPARE", 0.1)
    faults(train_candidate_0_1="hang")
    e = Engine(Store(tmp_path / "data"))
    t = world_study.create(e, world_study.Request(**REAL))

    async def run():
        await until_running(e, t)
        r = t["research"]
        await e.tick(t)
        await e.tick(t)
        assert [j["status"] for j in r["jobs"][:2]] == ["done", "done"]
        spent = sum(j["seconds"] for j in r["jobs"])
        r["granted"] = spent + 1.5
        training = r["jobs"][2]
        await e.tick(t)
        assert t["state"] == "PAUSED" and "used up" in t["gate"]
        assert training["checkpoint"]["step"] == 1000
        # Still used up, so nothing starts until the operator resumes.
        before = training["attempts"]
        await e.tick(t)
        assert training["attempts"] == before
        e.control(t, "resume")
        await e.tick(t)
        assert r["granted"] == spent + 1.5 + 200 * 60
        assert training["status"] == "done" and training["attempts"] == 2

    asyncio.run(run())
    statuses = [s["status"] for s in e.meter.summary(t["id"], limit=20)["recent"]]
    assert "failed" in statuses
    e.s.db.close()


def test_a_study_waits_for_a_free_gpu(tmp_path, faults):
    e = Engine(Store(tmp_path / "data"))
    t = world_study.create(e, world_study.Request(**REAL))

    async def run():
        await until_running(e, t)
        await e.tick(t)
        await e.tick(t)
        reader = t["research"]["jobs"][1]
        assert "current GPU reading" in t["research"]["waiting"]
        e.health = dict(gpu=[5, 7000, 8192], at=time.time())
        await e.tick(t)
        assert str(study.GPU_FREE) in t["research"]["waiting"]
        e.health["gpu"][1] = 1000
        other = e.create(study_objective())
        with e.meter.track(other, "libero", gpu=True):
            await e.tick(t)
            assert "slot" in t["research"]["waiting"]
        assert reader["stage"] == "reader" and reader["attempts"] == 0
        e.health["at"] = time.time()
        await e.tick(t)
        assert reader["status"] == "done"
        assert t["research"]["waiting"] == ""

    asyncio.run(run())
    e.s.db.close()


def study_objective():
    from backend.messages import Objective

    return Objective(objective="Another GPU job")


def test_one_study_at_a_time(client, faults):
    faults(train_candidate_0_1="hang")
    key = begin(client)
    until(client, key, lambda t: t["research"]["phase"] == "Run")
    assert client.post(URL, json=PRACTICE).status_code == 409
    client.post(f"/api/tasks/{key}/cancel", json={}).raise_for_status()


def test_mcp_grant_starts_exactly_one_study(client):
    grant = dict(
        grant_id="practice-study-1",
        protocol="world_study",
        study={"data": "practice", "compare": "history", "candidate": 1},
    )
    made = client.post("/api/gateway/studies", json=grant)
    made.raise_for_status()
    assert made.json()["study"]["phase"] == "Propose"
    # Refused while one is open. That keeps the second grant usable.
    second = grant | {"grant_id": "practice-study-2"}
    assert client.post("/api/gateway/studies", json=second).status_code == 409
    assert until(client, made.json()["id"])["state"] == "COMPLETED"
    assert client.post("/api/gateway/studies", json=grant).status_code == 409
    client.post("/api/gateway/studies", json=second).raise_for_status()
    assert find(client, made.json()["id"])["research"]["config"]["candidate"] == 1
    for bad in (
        {"study": None},
        {"study": {"data": "table_center"}},
        {"study": {"data": "practice", "history": 9}},
        {"protocol": "grid"},
        {"allow_gpu": True},
    ):
        assert client.post("/api/gateway/studies", json=grant | bad).status_code == 422


def test_cli_and_mcp_run_whole_studies(tmp_path, faults, monkeypatch, capsys):
    data = tmp_path / "data"

    async def exercise():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            app = create_app(data, 0.01)
            server = uvicorn.Server(
                uvicorn.Config(app, log_level="error", access_log=False)
            )
            serving = asyncio.create_task(server.serve(sockets=[sock]))
            place = ["--port", str(port), "--data-dir", str(data)]

            async def run(*command):
                return await cli.execute(cli.parser().parse_args([*place, *command]))

            async def finished(key):
                async with asyncio.timeout(40):
                    while True:
                        record = await run("research", "status", key)
                        if record["state"] in STOP:
                            return record
                        await asyncio.sleep(0.05)

            study_ = ["research", "run", "--protocol", "world_study"]
            try:
                async with asyncio.timeout(10):
                    while not server.started:
                        await asyncio.sleep(0.02)
                for wrong in (
                    [],
                    ["--data", "table_center", "--gpu-minutes", "200"],
                    ["--data", "practice", "--allow-gpu"],
                    ["--data", "practice", "--configured"],
                    ["--history", "3"],
                ):
                    with pytest.raises(ValueError):
                        await run(*study_, *wrong)
                for options, text in (
                    ("--data table_center", "GPU limit"),
                    ("--data practice --compare encoder", "new version"),
                    ("--data practice --history 0", "from 1 to 5"),
                ):
                    with pytest.raises(httpx.HTTPStatusError) as refused:
                        await run(*study_, *options.split())
                    assert text in cli.reason(refused.value.response)[0]

                options = "--data practice --seeds 4 5 6 --compare recordings"
                options += " --candidate 12 --history 2"
                made = await run(*study_, *options.split())
                assert made["study"]["seeds"] == [4, 5, 6]
                assert made["study"]["models"] == ["12 recordings", "24 recordings"]
                assert "2 past frames" in made["study"]["shared"]

                config = await run(
                    *"mcp config --role engineer --allow-study world_study".split(),
                    *"--grant-id assistant-001 --data practice_random".split(),
                    *"--compare encoder --candidate blurred --updates 200".split(),
                )
                params = StdioServerParameters(
                    **next(iter(config["mcpServers"].values())), cwd=str(tmp_path)
                )
                async with (
                    stdio_client(params) as streams,
                    ClientSession(*streams) as session,
                ):
                    await session.initialize()
                    tools = {x.name: x for x in (await session.list_tools()).tools}
                    told = tools["run_study"].description
                    assert "with Encoder B (blurred) than with Encoder A" in told
                    # The outside assistant cannot choose anything, or jump the queue.
                    for arguments in ({"updates": 4000}, {}):
                        assert (await session.call_tool("run_study", arguments)).isError
                    first = await finished(made["id"])
                    assert first["state"] == "COMPLETED"
                    assert "more accurately" in first["finding"]
                    answer = await session.call_tool("run_study", {})
                    second = await finished(answer.structuredContent["id"])
                    assert "not clear" in second["finding"]
                    assert "Encoder B (blurred)" in second["finding"]
                    assert second["study"]["updates"] == 200
                    task = {"task_id": second["id"]}
                    seen = await session.call_tool("task_status", task)
                    assert seen.structuredContent == second
                    assert (await session.call_tool("run_study", {})).isError
                    server.should_exit = True
                    await serving
                    stopped = await session.call_tool("budget_status", {})
                    assert "KineMetis is not running" in stopped.content[0].text
            finally:
                server.should_exit = True
                await serving
            return place

    place = asyncio.run(exercise())
    monkeypatch.setattr("sys.argv", ["kinemetis", *place, "budget", "status"])
    assert cli.main() == 1
    assert "is not running" in capsys.readouterr().err


def test_progress_reports_only_numbers_and_fixed_words(client, faults):
    faults(train_candidate_0_1="hang")
    key = begin(client)
    until(client, key, lambda t: progress(t, "train-candidate-0") == 50)
    shown = client.get(f"/api/gateway/tasks/{key}").json()["study"]
    assert shown["job"] == "Train on real actions, seed 0"
    assert shown["step"] == {"step": 50, "steps": 100} and shown["jobs_done"] == 2
    client.post(f"/api/tasks/{key}/cancel", json={}).raise_for_status()


def test_agreement_is_tied_to_the_jobs(client):
    t = finish(client)
    r = t["research"]
    before = negotiation.fingerprint(r)
    r["runs"][2]["files"]["candidate-0.pt"] = "0" * 64
    assert negotiation.fingerprint(r) != before
    assert gateway.summary(t)["finding"] == r["finding"]
