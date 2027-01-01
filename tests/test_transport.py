import asyncio
import json

import httpx
import pytest

from backend.engine import Engine
from backend.messages import Objective
from backend.process import run
from backend.remote import stream
from backend.settings import Agent
from backend.store import Store, uid


@pytest.mark.parametrize(
    "provider", ["openai", "deepseek", "ollama", "vllm", "compatible"]
)
def test_stream(provider, monkeypatch):
    monkeypatch.setenv("KINEMETIS_ALLOW_HOSTED", "1")
    monkeypatch.setenv("KINEMETIS_COMPATIBLE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv(provider.upper() + "_API_KEY", "fixture-value")
    a = Agent(
        provider=provider,
        role="worker",
        model="fixture",
        prompt="return JSON",
        url="http://localhost:8000/v1" if provider == "compatible" else "",
    )

    def respond(req):
        assert req.headers["authorization"] == "Bearer fixture-value"
        assert json.loads(req.content)["stream"]
        if provider == "openai":
            assert req.url.path == "/v1/responses"
            events = [
                dict(type="response.output_text.delta", delta="{}"),
                dict(
                    type="response.completed",
                    response=dict(usage=dict(total_tokens=41)),
                ),
            ]
        elif provider == "ollama":
            assert req.url.path == "/api/chat"
            assert json.loads(req.content)["options"]["num_ctx"] == a.context
            return httpx.Response(
                200,
                text='{"message":{"thinking":"ignore","content":"{}"},"done":false}\n{"done":true,"done_reason":"stop","prompt_eval_count":40,"eval_count":1}\n',
            )
        else:
            assert req.url.path.endswith("chat/completions")
            events = [
                dict(
                    choices=[dict(delta=dict(reasoning_content="ignore", content="{}"))]
                ),
                dict(choices=[], usage=dict(total_tokens=41)),
            ]
        return httpx.Response(
            200,
            text="".join("data: " + json.dumps(v) + "\n\n" for v in events)
            + "data: [DONE]\n\n",
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs),
    )
    acc = dict(text="", usage={})
    asyncio.run(stream(a, "json", acc, lambda n: None))
    assert acc["text"] == "{}" and acc["usage"]["total_tokens"] == 41


def test_subprocess_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("KINEMETIS_ALLOW_HOST", "1")
    e = Engine(Store(tmp_path))
    e.config["execution"] = "host"
    t = e.create(Objective(objective="Timeout"))
    t["call"] = uid()
    with pytest.raises(TimeoutError):
        asyncio.run(
            run(e, t, ["python", "-I", "-c", "import time;time.sleep(20)"], timeout=0.3)
        )
    e.s.db.close()
