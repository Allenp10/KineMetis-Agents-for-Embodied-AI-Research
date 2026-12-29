import time

from fastapi.testclient import TestClient

from backend.main import create_app

H = {"X-Control": "1"}


def wait(c, state):
    for _ in range(500):
        t = c.get("/api/state").json()["tasks"][0]
        if t["state"] == state:
            return t
        time.sleep(0.01)
    raise AssertionError(t)


def test_revision(tmp_path):
    with TestClient(create_app(tmp_path, 0.005), headers=H) as c:
        c.post(
            "/api/tasks",
            json={"objective": "Grid navigation", "demo": "revision", "approval": True},
        ).raise_for_status()
        for i in range(2):
            t = wait(c, "WAITING_FOR_HUMAN")
            assert t["round"] == i
            endpoint = "/api/tasks/" + t["id"] + "/approve"
            assert c.post(endpoint, json={"call": "stale"}).status_code == 409
            c.post(endpoint, json={"call": t["call"]}).raise_for_status()
        t = wait(c, "COMPLETED")
        assert t["tokens"] > 0 and t["results"][-1]["exit"] == 0
        assert any(
            e["message"] == "REVISION_REQUESTED" for e in c.get("/api/events").json()
        )
    with TestClient(create_app(tmp_path, 0.005)) as c:
        assert wait(c, "COMPLETED")["id"] == t["id"]
