import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import pytest
from conftest import local_client
from test_flow import H
from test_research import terminal

from backend import arm_protocol as p
from backend import benchmarks, process


@pytest.mark.parametrize(
    "seed,budget,n", [(0, 216, 8), (20261230, 312, 16), (2147483647, 408, 24)]
)
def test_adaptive_design(seed, budget, n):
    plan = p.design(seed, budget)
    groups = plan["targets"]
    assert plan == p.design(seed, budget)
    assert groups["screen"] == groups["challenge"]
    assert len(set().union(*groups.values())) == 12 + 2 * n
    assert len(groups["confirm"]) == len(groups["replicate"]) == n
    history = []
    for scores in ([4, 3, 0, -1, -2], [-3, 1, 0, -2, -5]):
        job = p.next_batch(plan, history)
        history.append(
            dict(
                stage=job["stage"],
                scores=[dict(delta=d) for d in scores],
                winner=p.SHARED[scores.index(max(scores))],
                rollouts=p.count(job),
            )
        )
    correction = p.next_batch(plan, history)
    split = [1.75, 0.875]
    assert split in correction["gains"]
    history.append(dict(stage="correct", winner=split, rollouts=p.count(correction)))
    for stage in ("confirm", "replicate"):
        job = p.next_batch(plan, history)
        assert job["gains"] == [p.BASELINE, split, [1.75, 1.75]]
        history.append(
            dict(
                stage=stage,
                winner=p.BASELINE,
                passed=stage == "replicate",
                rollouts=p.count(job),
            )
        )
    verdict = p.conclusion(plan, history)
    assert verdict["rollouts"] == budget and verdict["recommendation"] == p.BASELINE
    history[-2]["passed"] = True
    assert p.conclusion(plan, history)["recommendation"] == split
    with pytest.raises(ValueError, match="budget"):
        p.next_batch(dict(plan, budget=budget - 1), history[:-1])


def test_reject_impossible_tip():
    record = dict(
        seed=3,
        mass=0.7,
        gains=p.BASELINE,
        trace=[[0, 0, 0.7, 0]] * 100 + [[0, 0, 1.0, 0]],
    )
    with pytest.raises(ValueError, match="Tip position"):
        p.score(record, 3, 0.7, p.BASELINE)


def test_study_invalid_receipt_stops_without_replay(tmp_path, monkeypatch):
    calls = []

    async def invalid(e, t, cmd, **kwargs):
        job = json.loads(cmd[-1])
        calls.append(job)
        assert e.s.events(task=t["id"])[-1]["job"] == job
        root = e.s.folder(t)
        assert json.loads((root / "screen-intent.json").read_bytes()) == job
        (root / "screen.json").write_bytes(b"{}")
        return {"exit": 0, "stdout": json.dumps({"sha256": "0" * 64})}

    monkeypatch.setattr(benchmarks, "PYTHON", Path(sys.executable))
    monkeypatch.setattr(process, "run", invalid)
    with local_client(tmp_path, 0.005, H) as c:
        for args in ({"argv": []}, {"seed": -1}, {"budget": 215}, {"budget": 409}):
            assert c.post("/api/reach-studies", json=args).status_code == 422
        c.post("/api/reach-studies", json={}).raise_for_status()
        t = terminal(c)
        assert t["state"] == "WAITING_FOR_HUMAN" and "No batch was retried" in t["gate"]
        assert "result" not in t["benchmark"]
        assert not c.get("/api/state").json()["memory"]
        assert c.get(f"/api/benchmarks/{t['id']}/bundle").status_code == 409
    with local_client(tmp_path, 0.005, H) as c:
        assert terminal(c)["state"] == "WAITING_FOR_HUMAN"
        assert len(calls) == 1


@pytest.mark.skipif(
    not benchmarks.PYTHON.is_file(), reason="CPU simulation environment is optional"
)
def test_real_paired_arm_study(tmp_path):
    with local_client(tmp_path, 0.005, H) as c:
        c.post(
            "/api/reach-studies", json={"seed": 81347, "budget": 216}
        ).raise_for_status()
        for _ in range(600):
            t = c.get("/api/state").json()["tasks"][0]
            if t["state"] in {"COMPLETED", "WAITING_FOR_HUMAN", "FAILED"}:
                break
            time.sleep(0.1)
        assert t["state"] == "COMPLETED"
        assert t["cost"] == t["tokens"] == 0
        b = t["benchmark"]
        assert [v["stage"] for v in b["history"]] == list(p.STAGES)
        assert b["result"]["rollouts"] <= 216
        assert (
            b["history"][2]["winner"]
            == b["history"][3]["winner"]
            == b["history"][4]["winner"]
        )
        url = f"/api/benchmarks/{t['id']}/bundle"
        with ZipFile(io.BytesIO(c.get(url).content)) as z:
            assert len(z.namelist()) == 21
            for line in z.read("SHA256SUMS").decode().splitlines():
                checksum, name = line.split()
                assert p.digest(z.read(name)) == checksum
            assert json.loads(z.read("results.json"))["result"] == b["result"]
            assert (
                len(z.read("metrics.csv").splitlines()) == 1 + b["result"]["rollouts"]
            )
        (tmp_path / "work" / t["id"] / "screen.json").write_bytes(b"{}")
        assert c.get(url).status_code == 409
