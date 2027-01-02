"""The agent review of a saved world model result. Synthetic data and scripted agents only."""

import io
import json
import zipfile

import pytest
from conftest import local_client
from test_flow import H
from test_research import terminal
from world_fixture import write

from backend import negotiation, world_review

URL = "/api/world-model/review"


@pytest.fixture
def saved(tmp_path, monkeypatch):
    folder = tmp_path / "world"
    monkeypatch.setenv("WORLD_MODELS_DIR", str(folder))
    with local_client(tmp_path, 0.005, H) as client:
        yield folder, client


def review(client):
    response = client.post(URL)
    response.raise_for_status()
    return terminal(client, response.json()["id"])


def test_review_reaches_a_limited_verdict(saved):
    folder, client = saved
    assert client.post(URL).status_code == 409
    write(folder)
    assert client.post(URL, headers={"Authorization": ""}).status_code in (401, 403)
    t = review(client)
    assert t["state"] == "COMPLETED", t["gate"]
    r = t["research"]
    v = r["verified"]
    # Errors follow from the made-up drift: (10 steps * rate + seed) / 10 mm.
    assert v["real_mm"] == [4.0, 4.1, 4.2] and v["shuffled_mm"] == [14.0, 14.1, 14.2]
    assert v["differences"] == [10, 10, 10] and v["interval"] == [10, 10]
    assert v["outcome"] == "Improved"
    assert v["manifest"] == client.get("/api/world-model").json()["sha256"]
    assert r["negotiation"]["status"] == "accepted"
    assert r["assessment"]["decision"] == "accept"
    assert "No AI model judged this result" in t["report"]
    assert "Synthetic test data" in t["report"]
    state = client.get("/api/state").json()
    # Made-up results never enter shared memory, and nothing was spent or trained.
    assert not state["memory"] and not state["experiments"]
    assert t["tokens"] == 0 and t["cost"] == 0
    bundle = client.get(f"/api/research/{t['id']}/bundle")
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as z:
        assert set(z.namelist()) == {
            "report.md",
            "evidence.json",
            "manifest.json",
            "SHA256SUMS",
        }
    summary = client.get("/api/gateway/tasks/" + t["id"]).json()
    assert summary["protocol"] == "world_model" and summary["result"]["delta"] == 10
    follow = client.post("/api/research", json={"parent": t["id"]})
    assert follow.status_code == 400


@pytest.mark.parametrize(
    "shuffled,outcome,concern",
    [((2, 2, 2), "Declined", "variation"), ((14, 14, 2), "Tied", "variation")],
)
def test_unfavorable_results_are_reported_as_they_are(
    saved, shuffled, outcome, concern
):
    folder, client = saved
    write(folder, shuffled=shuffled)
    t = review(client)
    assert t["state"] == "COMPLETED", t["gate"]
    r = t["research"]
    assert r["verified"]["outcome"] == outcome
    assert r["negotiation"]["challenge"]["concern"] == concern
    assert "does not show that the model uses" in t["report"]


def alter_score(made):
    made["results"]["10"]["real_mm"][0] -= 1


def alter_windows(made):
    made["results"]["5"]["windows"] += 5


def alter_decision(made):
    made["uses_actions"] = False


@pytest.mark.parametrize("alter", [alter_score, alter_windows, alter_decision])
def test_wrong_claims_stop_before_the_agents_speak(saved, alter):
    folder, client = saved
    made = write(folder)
    alter(made)
    (folder / "manifest.json").write_text(json.dumps(made))
    t = review(client)
    assert t["state"] == "WAITING_FOR_HUMAN"
    assert not {"verified", "analysis", "negotiation"} & set(t["research"])
    assert "report" not in t
    assert client.get(f"/api/research/{t['id']}/bundle").status_code == 409
    # The operator can correct the files and start again.
    write(folder)
    assert review(client)["state"] == "COMPLETED"


def test_forecasts_changed_during_the_review_are_not_published(saved, monkeypatch):
    folder, client = saved
    write(folder)
    original = world_review.scripted

    def change(t, kind, data):
        if kind is world_review.Verdict:
            write(folder, real=(5, 5, 5))
        return original(t, kind, data)

    monkeypatch.setattr(world_review, "scripted", change)
    t = review(client)
    assert t["state"] == "WAITING_FOR_HUMAN" and "report" not in t


def test_export_is_blocked_after_the_forecasts_change(saved):
    folder, client = saved
    write(folder)
    t = review(client)
    write(folder, real=(5, 5, 5))
    assert client.get(f"/api/research/{t['id']}/bundle").status_code == 409
    sha = client.get("/api/world-model").json()["sha256"]
    assert sha != t["research"]["verified"]["manifest"]


@pytest.mark.parametrize("case", ["contradiction", "escalate"])
def test_agreement_cannot_override_the_measurements(saved, monkeypatch, case):
    folder, client = saved
    write(folder)
    original = world_review.scripted

    def reply(t, kind, data):
        value = original(t, kind, data)
        if case == "contradiction" and kind is negotiation.Response:
            value.outcome = "Declined"
        if case == "escalate" and kind is world_review.Verdict:
            value.decision = "escalate"
        return value

    monkeypatch.setattr(world_review, "scripted", reply)
    t = review(client)
    assert t["state"] == "WAITING_FOR_HUMAN" and "report" not in t


def test_only_one_review_runs_at_a_time(tmp_path, monkeypatch):
    folder = tmp_path / "world"
    monkeypatch.setenv("WORLD_MODELS_DIR", str(folder))
    write(folder)
    with local_client(tmp_path, 0.5, H) as client:
        client.post(URL).raise_for_status()
        assert client.post(URL).status_code == 409


@pytest.mark.parametrize(
    "wrong,text",
    [
        (9, "raised its error from 4.0 to 9.0 mm"),
        (3, "lowered its error from 4.0 to 3.0 mm"),
        (4.01, "left its error at 4.0 mm"),
    ],
)
def test_wrong_actions_are_described_as_measured(wrong, text):
    said = world_review.misled({"real_mm": [3, 4, 5], "wrong_actions_mm": wrong})
    assert text in said
