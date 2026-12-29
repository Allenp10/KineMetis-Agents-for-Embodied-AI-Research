from fastapi.testclient import TestClient
from test_flow import H, wait

from backend.main import create_app


def test_training(tmp_path):
    with TestClient(create_app(tmp_path, 0.01), headers=H) as c:
        c.post(
            "/api/tasks", json=dict(objective="Test training", demo="training")
        ).raise_for_status()
        wait(c, "COMPLETED")
        r = c.get("/api/state").json()["experiments"][0]
        assert r["metrics"][-1]["success"] and len(r["checkpoints"]) == 2
        assert c.get(
            "/api/files/" + r["task"], params=dict(name=r["checkpoints"][0]["path"])
        ).json()


def test_stop(tmp_path):
    with TestClient(create_app(tmp_path, 0.01), headers=H) as c:
        k = c.post("/api/experiments", json={"delay": 2}).json()["id"]
        wait(c, "WAITING_FOR_TOOL")
        c.post("/api/experiments/" + k + "/cancel").raise_for_status()
        wait(c, "CANCELLED")
