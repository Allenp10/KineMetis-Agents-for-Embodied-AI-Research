import asyncio

import httpx
import pytest

from backend import remote
from backend.accounting import measure
from backend.engine import Engine
from backend.messages import Objective, Plan
from backend.store import Store


def test_totals():
    m = measure(
        dict(
            prompt_tokens=100,
            completion_tokens=20,
            prompt_cache_hit_tokens=50,
            completion_tokens_details=dict(reasoning_tokens=15),
        ),
        "",
        "",
        [2, 1, 4],
    )
    assert m["tokens"] == 120 and m["cost"] == 230 / 1e6 and not m["estimated"]


@pytest.mark.parametrize("mode", ["invalid", "timeout", "429", "budget"])
def test_request(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("KINEMETIS_ALLOW_HOSTED", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    e = Engine(Store(tmp_path))
    t = e.create(Objective(objective="test", budget=1 if mode == "budget" else 100000))
    e.config["worker"].update(provider="openai", model="gpt-6.3-astra", rpm=1000)

    async def stream(a, prompt, acc, heartbeat):
        if mode == "invalid":
            acc["text"] = "nonsense"
        elif mode == "timeout":
            raise httpx.ReadTimeout("test")
        elif mode == "429" and not t["tokens"]:
            raise httpx.HTTPStatusError(
                "limit", request=None, response=httpx.Response(429)
            )
        else:
            acc.update(
                text='{"steps":["run"],"criteria":["ok"],"summary":"test"}',
                usage=dict(input_tokens=30, output_tokens=40),
            )

    monkeypatch.setattr(remote, "stream", stream)
    t["call"] = "call"
    run = remote.generate(e, t, "worker", Plan, {}, None)
    if mode == "429":
        assert asyncio.run(run).summary == "test"
        assert len(e.s.all("usage")) == 2
    else:
        with pytest.raises(
            {
                "invalid": ValueError,
                "timeout": httpx.ReadTimeout,
                "budget": OverflowError,
            }[mode]
        ):
            asyncio.run(run)
    if mode == "timeout":
        assert len(e.s.all("usage")) == 3
    e.s.db.close()
