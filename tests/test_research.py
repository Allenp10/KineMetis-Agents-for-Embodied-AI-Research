import asyncio
import json
import time

import httpx
import pytest
from conftest import local_client
from test_flow import H

from backend import lifecycle, research
from backend.engine import Engine
from backend.messages import Objective, Review
from backend.store import Store


def terminal(c, task_id=None):
    for _ in range(200):
        tasks = c.get("/api/state").json()["tasks"]
        t = next(x for x in tasks if task_id is None or x["id"] == task_id)
        if t["state"] in lifecycle.STOP:
            return t
        time.sleep(0.03)
    pytest.fail("Round did not terminate")


def test_offline_paired_round(tmp_path):
    with local_client(tmp_path, 0.005, H) as c:
        for args in [{"baseline": 0.3}, {"seeds": [9, 9]}, {"argv": ["bad"]}]:
            assert c.post("/api/research", json=args).status_code == 422
        c.post("/api/research", json={}).raise_for_status()
        t = terminal(c)
        assert t["state"] == "COMPLETED" and "Controller measurements" in t["report"]
        v = t["research"]["verified"]
        assert len(v["rows"]) == 6 and len(v["starts"]) == 30
        assert len(v["differences"]) == 3 and v["delta"] == pytest.approx(
            v["candidate"] - v["baseline"]
        )
        assert len({a["id"] for a in v["rows"]}) == 6
        for a in v["rows"]:
            assert len(a["scores"]) == 30 and len(a["final"]["sha256"]) == 64
        assert t["cost"] == 0 and t["tokens"] == 0
        assert not c.get("/api/state").json()["usage"]
        assert c.get("/api/state").json()["memory"][0]["source"] == t["id"]
    with local_client(tmp_path, 0.005, H) as c:
        assert terminal(c)["research"]["verified"] == v
        child = c.post("/api/research", json={"parent": t["id"], "seeds": [1]}).json()
        assert child["parent"] == t["id"]
        followup = terminal(c, child["id"])
        assert followup["state"] == "COMPLETED"
        assert "disjoint seeds" in followup["research"]["comparison"]
        assert t["id"] in followup["report"]


def test_tampering_prevents_publication(tmp_path):
    e = Engine(Store(tmp_path), 0.005)
    t = research.create(e, research.Round(seeds=[1]))

    async def exercise():
        runner = asyncio.create_task(e.run())
        try:
            async with asyncio.timeout(10):
                while not t["research"]["runs"]:
                    await asyncio.sleep(0.05)
            e.control(t, "pause")
            await asyncio.gather(*e.experiments.jobs.values())
            run = e.experiments.records[t["research"]["runs"][0]]
            path = e.s.folder(t) / run["checkpoints"][0]["path"]
            path.write_text("[]")
            e.control(t, "resume")
            async with asyncio.timeout(10):
                while t["state"] not in lifecycle.STOP:
                    await asyncio.sleep(0.05)
            assert (
                t["state"] == "WAITING_FOR_HUMAN" and "verification failed" in t["gate"]
            )
            for action in ("override", "retry"):
                with pytest.raises(ValueError):
                    e.control(t, action)
            assert "report" not in t and not e.s.all("memory")
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
            await e.experiments.close()

    asyncio.run(exercise())
    e.s.db.close()


def test_no_research_replay(tmp_path):
    e = Engine(Store(tmp_path))
    t = research.create(e, research.Round())
    t["research"].update(phase="Train", runs=["attempt"])
    t.update(active=True, call="attempt")
    e.move(t, "RUNNING")
    e.s.db.close()
    e = Engine(Store(tmp_path))
    t = e.s.tasks[t["id"]]
    asyncio.run(e.tick(t))
    assert t["state"] == "WAITING_FOR_HUMAN" and not e.experiments.records
    e.s.db.close()


def test_listing_does_not_confirm_an_evaluation(tmp_path):
    e = Engine(Store(tmp_path))
    e.config["supervisor"].update(provider="deepseek")
    t = e.create(Objective(objective="Test return", criteria=["return >= 475"]))
    t.update(plan={"criteria": t["criteria"]}, results=[dict(tool="list", files=[])])
    lifecycle.review(
        e,
        t,
        Review(
            summary="Passed",
            decision="approve",
            criteria={"return >= 475": True},
            evidence=["held-out.json"],
            changes=[],
            problems=[],
            next_action="done",
            human=False,
            confidence=1,
        ),
    )
    assert t["state"] == "REVISION_REQUESTED"
    e.s.db.close()


def test_discovery_and_configured_round(tmp_path, monkeypatch):
    keys = {"api.openai.com": "fixture-key-a", "api.deepseek.com": "fixture-key-b"}
    models = {"api.openai.com": "gpt-6.3-astra", "api.deepseek.com": "deepseek-v4-pro"}
    responses = iter(
        [
            {"summary": "Test paired design", "hypothesis": "Rate improves return"},
            {"summary": "Simulate", "checks": ["Replay"]},
            {"summary": "Compare returns", "limitation": "One map"},
            {
                "summary": "Reviewed",
                "decision": "accept",
                "next_experiment": "More seeds",
            },
        ]
    )
    calls = []

    def respond(req):
        host = req.url.host
        if req.headers["authorization"] == "Bearer fixture-bad":
            return httpx.Response(401, text="raw-provider-error")
        assert req.headers["authorization"] == "Bearer " + keys[host]
        if req.method == "GET":
            assert req.url.path == (
                "/v1/models" if host == "api.openai.com" else "/models"
            )
            return httpx.Response(
                200, json={"data": [{"id": models[host]}, {"id": keys[host]}]}
            )
        calls.append(host)
        assert json.loads(req.content)["model"] == models[host]
        if len(calls) > 2:
            assert "differences" in req.content.decode()
        raw = json.dumps(next(responses))
        if host == "api.openai.com":
            events = [
                dict(type="response.output_text.delta", delta=raw),
                dict(
                    type="response.completed",
                    response=dict(usage=dict(input_tokens=5, output_tokens=15)),
                ),
            ]
        else:
            events = [
                dict(
                    choices=[dict(delta=dict(content=raw))],
                    usage=dict(prompt_tokens=5, completion_tokens=15),
                )
            ]
        return httpx.Response(
            200,
            text="".join("data: " + json.dumps(x) + "\n\n" for x in events)
            + "data: [DONE]\n\n",
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    with local_client(tmp_path, 0.005, H) as c:
        url = "/api/providers/openai/models"
        assert c.post(url, json={"key": "fixture-key-a"}).status_code == 403
        monkeypatch.setenv("KINEMETIS_ALLOW_HOSTED", "1")
        assert c.post("/api/providers/unknown/models", json={}).status_code == 422
        cfg = c.get("/api/state").json()["config"]
        for role, p in [("worker", "openai"), ("supervisor", "deepseek")]:
            host = "api." + p + ".com"
            response = c.post(
                "/api/providers/" + p + "/models", json={"key": keys[host]}
            )
            assert response.json() == {"models": [models[host]], "session": True}
            cfg[role].update(provider=p, model=models[host], rpm=1000)
        bad = c.post(url, json={"key": "fixture-bad"})
        assert bad.status_code == 502 and "raw-provider-error" not in bad.text
        c.put("/api/settings", json=cfg).raise_for_status()
        assert c.post("/api/research", json={"configured": True}).status_code == 403
        c.post(
            "/api/research", json={"configured": True, "dollars": 1, "seeds": [2]}
        ).raise_for_status()
        task = terminal(c)
        assert task["state"] == "COMPLETED" and task["tokens"] == 80
        assert calls == [
            "api.deepseek.com",
            "api.openai.com",
            "api.openai.com",
            "api.deepseek.com",
        ]
        assert "fixture-key" not in c.get("/api/state").text + c.get("/api/events").text
        assert c.delete("/api/providers/openai/key").is_success
        assert c.post(url, json={}).status_code == 400
    with local_client(tmp_path, 0.005, H) as c:
        assert c.post("/api/providers/deepseek/models", json={}).status_code == 400
    assert b"fixture-key" not in (tmp_path / "control.db").read_bytes()


def test_human_revision_keeps_plan(tmp_path):
    e = Engine(Store(tmp_path))
    t = e.create(Objective(objective="Prepare files"))
    t.update(
        plan={"steps": ["review"], "criteria": ["pass"]},
        results=[dict(tool="list", files=[])],
    )
    lifecycle.review(
        e,
        t,
        Review(
            summary="Check files",
            decision="revise",
            criteria={"pass": False},
            evidence=[],
            changes=["correct files"],
            problems=[],
            next_action="correct",
            human=True,
            confidence=0.4,
        ),
    )
    assert t["state"] == "WAITING_FOR_HUMAN"
    e.control(t, "revise")
    assert t["state"] == "REVISION_REQUESTED" and t["baseline"] == 1
    assert t["plan"]["criteria"] == ["pass"] and t["review"]["changes"] == [
        "correct files"
    ]
    e.s.db.close()


def test_required_evaluation_rejects_below_target(tmp_path):
    e = Engine(Store(tmp_path))
    t = e.create(
        Objective(objective="Evaluate", evaluation={"mode": "evaluate", "minimum": 475})
    )
    t.update(
        plan={"criteria": ["pass"]},
        results=[
            dict(
                tool="metrics",
                id="eval",
                state="COMPLETED",
                last=[{"evaluation": 500}],
                exit=0,
            )
        ],
    )
    e.experiments.records["eval"] = dict(
        id="eval",
        task=t["id"],
        state="COMPLETED",
        exit=0,
        config={"mode": "evaluate"},
        metrics=[dict(step=1, evaluation=234)],
    )
    lifecycle.review(
        e,
        t,
        Review(
            summary="Passed",
            decision="approve",
            criteria={"pass": True},
            evidence=["eval"],
            changes=[],
            problems=[],
            next_action="done",
            human=False,
            confidence=1,
        ),
    )
    assert t["state"] == "REVISION_REQUESTED" and not t["verification"]["passed"]
    assert t["verification"]["evaluation"] == 234
    e.s.db.close()


@pytest.mark.parametrize("provider", ["openai", "deepseek"])
def test_incomplete_hosted_stream(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("KINEMETIS_ALLOW_HOSTED", "1")
    monkeypatch.setenv(provider.upper() + "_API_KEY", "fixture-key")
    e = Engine(Store(tmp_path))
    e.config["supervisor"].update(provider=provider, model="fixture")
    t = e.create(Objective(objective="Plan only"))
    e.move(t, "PLANNING")

    def respond(req):
        raw = json.dumps({"summary": "Plan", "steps": ["work"], "criteria": ["pass"]})
        event = (
            {"type": "response.output_text.delta", "delta": raw}
            if provider == "openai"
            else {"choices": [{"delta": {"content": raw}}]}
        )
        return httpx.Response(200, text="data: " + json.dumps(event) + "\n\n")

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    asyncio.run(e.tick(t))
    assert t["state"] == "FAILED" and "plan" not in t and len(e.s.all("usage")) == 1
    e.s.db.close()
