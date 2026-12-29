import asyncio

from fastapi.testclient import TestClient
from test_flow import H

from backend import studies
from backend.engine import Engine
from backend.experiments import Spec
from backend.main import create_app
from backend.store import Store


def test_study_validation(tmp_path):
    with TestClient(create_app(tmp_path), headers=H) as c:
        assert (
            c.post("/api/studies", json={"seeds": [1, 1], "config": {}}).status_code
            == 422
        )
        for spec in [
            {"mode": "train", "argv": ["python"]},
            {"mode": "grid", "argv": ["bad"]},
        ]:
            assert c.post("/api/experiments", json=spec).status_code == 400
        assert c.get("/api/state").json()["tasks"] == []


def test_study_queue_and_recovery(tmp_path):
    e = Engine(Store(tmp_path))
    study = studies.create(
        e, studies.Study(config=Spec(episodes=300, delay=0), seeds=[2, 3, 4])
    )
    ids = study["experiments"]
    e.experiments.cancel(ids[-1])
    e.s.db.close()
    e = Engine(Store(tmp_path))
    e.config["concurrency"] = 1

    async def exercise():
        studies.dispatch(e)
        assert list(e.experiments.jobs) == ids[:1]
        await asyncio.gather(*e.experiments.jobs.values())
        studies.dispatch(e)
        assert list(e.experiments.jobs) == ids[1:2]
        await asyncio.gather(*e.experiments.jobs.values())

    asyncio.run(exercise())
    summary = studies.summaries(e)[0]
    assert summary["scored"] == 2
    assert summary["runs"][-1]["state"] == "CANCELLED"
    assert not e.s.all("usage")
    assert all(t["state"] in ("CANCELLED", "COMPLETED") for t in e.s.tasks.values())
    e.s.db.close()


def test_no_repeat_after_uncertain_dispatch(tmp_path):
    e = Engine(Store(tmp_path))
    k = studies.enqueue(e, Spec())
    t = e.s.tasks[e.experiments.records[k]["task"]]
    t.update(active=True, call=k)
    e.move(t, "WAITING_FOR_TOOL")
    e.s.db.close()
    recovered = Engine(Store(tmp_path))
    studies.dispatch(recovered)
    assert recovered.experiments.records[k]["state"] == "INTERRUPTED"
    assert recovered.s.tasks[t["id"]]["state"] == "WAITING_FOR_HUMAN"
    assert not recovered.experiments.jobs
    recovered.s.db.close()
