import asyncio
from types import SimpleNamespace

import pytest
from conftest import local_client
from test_flow import H
from test_research import terminal

from backend import compute, negotiation, research
from backend.engine import Engine
from backend.store import Store


@pytest.mark.parametrize(
    "case", ["wrong_seed", "contradiction", "unresolved", "escalate", "amend"]
)
def test_bounded_negotiation(tmp_path, monkeypatch, case):
    calls = []
    original = negotiation.scripted

    def reply(r, kind):
        calls.append(kind)
        value = original(r, kind)
        if kind is negotiation.Response:
            if case == "wrong_seed":
                value.seed += 1
            if case == "contradiction":
                value.outcome = (
                    "Declined" if value.outcome == "Improved" else "Improved"
                )
            if case == "escalate":
                value.position = "escalate"
        if kind is negotiation.Resolution and (
            case == "unresolved" or (case == "amend" and calls.count(kind) == 1)
        ):
            value.decision = "revise"
        return value

    monkeypatch.setattr(negotiation, "scripted", reply)
    with local_client(tmp_path, 0.005, H) as c:
        c.post(
            "/api/research", json={"negotiate": True, "seeds": [7], "configured": True}
        ).raise_for_status()
        t = terminal(c)
        assert len(t["results"]) == 2
        assert calls.count(negotiation.Challenge) == 1
        assert calls.count(negotiation.Response) == (
            2 if case in ("unresolved", "amend") else 1
        )
        assert t["tokens"] > 0 and t["cost"] == 0
        url = f"/api/research/{t['id']}/bundle"
        if case == "amend":
            assert t["state"] == "COMPLETED"
            assert t["research"]["negotiation"]["status"] == "accepted"
            assert "Evidence negotiation" in t["report"]
            assert c.get(url).status_code == 200
        else:
            assert t["state"] == "WAITING_FOR_HUMAN"
            assert "report" not in t and not c.get("/api/state").json()["memory"]
            assert c.get(url).status_code == 409


def test_each_stage_bound_to_journal(tmp_path):
    with local_client(tmp_path, 0.005, H) as c:
        c.post(
            "/api/research",
            json={"negotiate": True, "replicate": True, "panel": True, "seeds": [22]},
        ).raise_for_status()
        t = terminal(c)
        assert t["state"] == "COMPLETED"
        url = f"/api/research/{t['id']}/bundle"
        r = t["research"]
        assert [
            s["negotiation"]["challenge"]["seed"] for s in [r["previous"][0], r]
        ] == [22, 23]
        report = c.get(f"/api/budget/compute?task_id={t['id']}&limit=200").json()
        assert report["wall_seconds"] > 0 and report["gpu_seconds"] == 0
        assert len([s for s in report["recent"] if s["kind"] == "grid"]) == 4
        assert c.get("/api/budget/compute?task_id=bad").status_code == 404
        assert c.get(url).status_code == 200
    with local_client(tmp_path, 0.005, H) as c:
        assert c.get(url).status_code == 200
        assert (
            c.get("/api/budget/compute").json()["wall_seconds"]
            == report["wall_seconds"]
        )
    store = Store(tmp_path)
    t = store.tasks[t["id"]]
    t["research"]["previous"][0]["negotiation"]["turns"][0]["response"]["summary"] = (
        "changed"
    )
    with store.db:
        store.put("task", t)
    store.db.close()
    with local_client(tmp_path, 0.005, H) as c:
        assert c.get(url).status_code == 409


def test_meter_live_restart_and_device_samples(tmp_path, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(
        compute,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 1000 + clock[0]),
    )
    s = Store(tmp_path)
    m = compute.Meter(s)
    a = {"id": "a", "state": "RUNNING"}
    b = {"id": "b", "state": "RUNNING"}
    with m.track(a, "libero", gpu=True):
        with pytest.raises(RuntimeError):
            with m.track(a, "overlap"):
                pass
        m.checkpoint({"at": 1009, "gpu": [99, 4000, 8000]})
        with m.track(b, "grid"):
            clock[0] += 2
            m.checkpoint({"at": 1011, "gpu": [40, 300, 8000]})
            clock[0] += 2
            m.checkpoint({"at": 1011, "gpu": [40, 300, 8000]})
            clock[0] += 1
            assert m.summary()["wall_seconds"] == 10
            assert m.summary("a")["gpu_seconds"] == 5
        clock[0] += 2
        m.checkpoint({"at": 1016, "gpu": [80, 900, 8000]})
        a["state"] = "FAILED"
    totals = m.summary(limit=10)
    assert totals["gpu_seconds"] == 7 and totals["wall_seconds"] == 12
    assert totals["tasks"]["a"]["device_mean_percent"] == 60
    assert totals["tasks"]["a"]["device_peak_mib"] == 900
    assert totals["tasks"]["a"]["device_samples"] == 2
    assert totals["tasks"]["b"]["device_mean_percent"] is None
    assert next(x for x in totals["recent"] if x["task"] == "a")["status"] == "failed"
    with s.db:
        s.db.execute(
            "INSERT INTO compute_spans(id,task,session,kind,started,wall_seconds,gpu_slot,status) VALUES('cut','a','old','libero',0,4,1,'active')"
        )
    clock[0] += 5000
    for _ in range(2):
        recovered = compute.Meter(s).summary()
        assert recovered["interrupted"] == 1 and recovered["gpu_seconds"] == 11
    s.db.close()


def test_interrupted_meter_and_no_dead_time(tmp_path, monkeypatch):
    s = Store(tmp_path)
    e = Engine(s)
    t = research.create(e, research.Round(negotiate=True))
    t["state"] = "PAUSED"
    asyncio.run(e.tick(t))
    assert not e.meter.summary()["spans"]
    with pytest.raises(asyncio.CancelledError):
        with e.meter.track(t, "grid"):
            t["state"] = "CANCELLED"
            raise asyncio.CancelledError
    assert e.meter.summary(limit=1)["recent"][0]["status"] == "cancelled"
    s.db.close()


def test_revision_counter_never_grants_tool_approval(tmp_path):
    with local_client(tmp_path, 0.005, H) as c:
        t = c.post(
            "/api/tasks",
            json={
                "objective": "Repair a grid route",
                "demo": "revision",
                "approval": True,
                "negotiate": True,
            },
        ).json()
        for turn in (0, 1):
            t = terminal(c)
            assert (
                t["state"] == "WAITING_FOR_HUMAN"
                and t["gate"] == "tool"
                and t["round"] == turn
            )
            if turn:
                assert len(t["exchanges"]) == 1
                proposal = t["exchanges"][0]
                assert proposal["ruling"]["decision"] == "adopt"
                assert proposal["answer"]["result_id"] == t["results"][2]["id"]
                assert t["results"][2]["exit"] != 0
            c.post(
                "/api/tasks/" + t["id"] + "/approve", json={"call": t["call"]}
            ).raise_for_status()
        completed = terminal(c)
        assert (
            completed["state"] == "COMPLETED"
            and "Revision negotiation" in completed["report"]
        )
        assert completed["results"][-1]["exit"] == 0


@pytest.mark.parametrize("decision", ["escalate", "maintain"])
def test_revision_ruling(tmp_path, monkeypatch, decision):
    from backend import providers

    original = providers.mock

    def respond(t, kind, evidence):
        if kind is negotiation.RevisionRuling:
            return kind(decision=decision, summary="Review method")
        return original(t, kind, evidence)

    monkeypatch.setattr(providers, "mock", respond)
    with local_client(tmp_path, 0.005, H) as c:
        c.post(
            "/api/tasks",
            json={
                "objective": "Repair grid route",
                "demo": "revision",
                "negotiate": True,
            },
        ).raise_for_status()
        t = terminal(c)
        assert t["state"] == (
            "COMPLETED" if decision == "maintain" else "WAITING_FOR_HUMAN"
        )
        assert t["exchanges"][0]["ruling"]["decision"] == decision
        assert len(t["results"]) == (6 if decision == "maintain" else 3)


def test_cli_reproduces_comparison_design():
    from backend import cli

    calls = []

    async def request(method, path, body):
        calls.append((method, path, body))
        return dict(
            id="abc",
            state="PLANNING",
            tokens=0,
            cost=0,
            created=0,
            research={"config": body},
        )

    args = cli.parser().parse_args(
        "research run --negotiate --panel --rates 0.7 --replicate".split()
    )
    asyncio.run(cli.dispatch(args, request))
    assert calls == [
        (
            "POST",
            "/api/research",
            dict(
                configured=False,
                dollars=0,
                negotiate=True,
                panel=True,
                rates=[0.7],
                replicate=True,
            ),
        )
    ]
    args.protocol = "reach"
    with pytest.raises(ValueError):
        asyncio.run(cli.dispatch(args, request))
    assert len(calls) == 1
