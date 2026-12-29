import asyncio
import sqlite3

import pytest
from fastapi.testclient import TestClient
from test_flow import H, wait

from backend.engine import Engine
from backend.main import create_app
from backend.messages import Objective
from backend.store import Store, uid


def test_controls(tmp_path):
    with TestClient(create_app(tmp_path, 0.05), headers=H) as c:
        t = c.post("/api/tasks", json=dict(objective="Budget stop", budget=1)).json()
        wait(c, "BUDGET_EXCEEDED")
        url = "/api/tasks/" + t["id"]
        c.put(url, json=dict(objective=t["objective"], budget=60000)).raise_for_status()
        c.post(url + "/resume", json={}).raise_for_status()
        c.post(url + "/pause", json={}).raise_for_status()
        wait(c, "PAUSED")
        c.post(url + "/resume", json={}).raise_for_status()
        c.post(url + "/cancel", json={}).raise_for_status()
        wait(c, "CANCELLED")
        assert c.post(url + "/resume", json={}).status_code == 400


def test_restart_uncertain(tmp_path):
    s = Store(tmp_path)
    e = Engine(s)
    t = e.create(Objective(objective="stop"))
    t.update(active=True, call=uid(), pending=dict(tool="command", summary="run"))
    e.move(t, "WAITING_FOR_TOOL")
    s.db.close()
    s = Store(tmp_path)
    e = Engine(s)
    assert s.tasks[t["id"]]["state"] == "WAITING_FOR_HUMAN"
    with pytest.raises(sqlite3.IntegrityError):
        s.db.execute("delete from journal")
    s.db.close()


def test_duplicate_and_worker_failure(tmp_path):
    e = Engine(Store(tmp_path))
    t = e.create(Objective(objective="test"))
    t.update(
        call=uid(),
        pending={
            "tool": "write",
            "summary": "write",
            "args": {"path": "f", "text": "data"},
        },
    )
    t["results"].append({"id": t["call"]})
    e.move(t, "WAITING_FOR_TOOL")
    asyncio.run(e.tick(t))
    assert not (e.s.folder(t) / "f").exists()
    t.update(call=uid(), pending=dict(tool="unknown", summary="test"))
    e.move(t, "WAITING_FOR_TOOL")
    asyncio.run(e.tick(t))
    assert t["state"] == "FAILED"
    e.s.db.close()


def test_max_reviews(tmp_path):
    e = Engine(Store(tmp_path))
    t = e.create(Objective(objective="test"))
    t.update(plan=dict(criteria=["route"]))
    for i in range(4):
        e.move(t, "WAITING_FOR_REVIEW")
        asyncio.run(e.tick(t))
    assert t["gate"] == "Review limit"
    e.s.db.close()


def test_security(tmp_path, monkeypatch):
    secret = "fake-API-value-secret"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    with TestClient(create_app(tmp_path, 0.05)) as c:
        assert c.post("/api/tasks", json={}).status_code == 403
        assert (
            c.get("/api/state", headers={"Host": "attacker.invalid"}).status_code == 403
        )
        r = c.post(
            "/api/tasks",
            headers=H,
            json=dict(objective="Never show " + secret, source="Navigation example"),
        )
        assert r.is_success
        t = r.json()
        assert "route.py" in c.get("/api/files/" + t["id"]).json()
        assert secret not in c.get("/api/state").text
        assert secret not in c.get("/api/events").text
        assert (
            c.get("/api/files/" + t["id"], params={"name": "../control.db"}).status_code
            == 400
        )


def test_dependency(tmp_path):
    e = Engine(Store(tmp_path), 0.001)
    a = e.create(Objective(objective="first", assignee="human"))
    b = e.create(
        Objective(
            objective="second", priority=5, parent=a["id"], dependencies=[a["id"]]
        )
    )

    async def run():
        runner = asyncio.create_task(e.run())
        await asyncio.sleep(0.08)
        assert b["state"] == "CREATED"
        e.control(a, "override")
        await asyncio.sleep(0.08)
        assert b["state"] != "CREATED"
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)

    asyncio.run(run())
    e.s.db.close()
