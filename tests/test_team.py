import asyncio
import json

import httpx

from backend.engine import Engine
from backend.messages import Objective
from backend.store import Store


def test_live_protocol_team_offline(tmp_path, monkeypatch):
    """Run the complete non-mock code path against synthetic HTTP event streams."""
    monkeypatch.setenv("KINEMETIS_ALLOW_HOSTED", "1")
    monkeypatch.setenv("KINEMETIS_ALLOW_HOST", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "testing-only-a")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "testing-only-b")
    e = Engine(Store(tmp_path), 0.005)
    e.config["execution"] = "host"
    e.config["worker"].update(provider="openai", model="gpt-6.3-astra", rpm=1000)
    e.config["supervisor"].update(
        provider="deepseek", model="deepseek-v4-pro", rpm=1000
    )
    t = e.create(Objective(objective="Run a named evaluation"))
    replies = iter(
        [
            (
                "api.deepseek.com",
                dict(summary="Plan test", steps=["evaluate"], criteria=["pass"]),
            ),
            (
                "api.openai.com",
                dict(
                    summary="Run test",
                    tool="experiment",
                    args=dict(
                        mode="evaluate",
                        name="Named evaluation",
                        argv=[
                            "python",
                            "-I",
                            "-c",
                            'print(\'{"step":1,"evaluation":42}\')',
                        ],
                    ),
                ),
            ),
            ("api.openai.com", dict(summary="Completed", tool="submit")),
            (
                "api.deepseek.com",
                dict(
                    summary="Independent verification",
                    decision="approve",
                    criteria={"pass": True},
                    evidence=["evaluation result"],
                    problems=[],
                    changes=[],
                    next_action="done",
                    confidence=0.99,
                    human=False,
                ),
            ),
        ]
    )

    def respond(req):
        host, message = next(replies)
        assert req.url.host == host
        if message.get("decision"):
            assert "evaluation" in req.content.decode() and "42" in req.content.decode()
        raw = json.dumps(message)
        if host == "api.openai.com":
            events = [
                dict(type="response.output_text.delta", delta=raw),
                dict(
                    type="response.completed",
                    response=dict(usage=dict(input_tokens=20, output_tokens=30)),
                ),
            ]
        else:
            events = [
                dict(
                    choices=[
                        dict(delta=dict(content=raw, reasoning_content="excluded-data"))
                    ]
                ),
                dict(usage=dict(prompt_tokens=20, completion_tokens=30)),
            ]
        return httpx.Response(
            200,
            text="".join("data: " + json.dumps(v) + "\n\n" for v in events)
            + "data: [DONE]\n\n",
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )

    async def loop():
        runner = asyncio.create_task(e.run())
        approved = 0
        try:
            for _ in range(300):
                if t["state"] == "WAITING_FOR_HUMAN":
                    assert t["gate"] == "tool"
                    approved += 1
                    e.control(t, "approve")
                if t["state"] in ("FAILED", "COMPLETED"):
                    break
                await asyncio.sleep(0.02)
            assert approved == 1
            assert t["state"] == "COMPLETED", t
            assert t["tokens"] == 200 and t["cost"] > 0
            assert t["results"][-1]["last"][0]["evaluation"] == 42
            assert "excluded-data" not in json.dumps(e.s.events())
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
            await e.experiments.close()

    asyncio.run(loop())
    e.s.db.close()
