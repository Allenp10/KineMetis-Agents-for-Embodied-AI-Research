import asyncio
import json

import httpx
import pytest

from scripts import phase2_pilot as pilot

PASS = dict(
    verdict="PASS",
    explanation="Consistent.",
    error_location=None,
    proposed_correction=None,
)
FAIL = dict(
    verdict="FAIL",
    explanation="Wrong sign.",
    error_location=2,
    proposed_correction="Reverse the sign.",
)


def event(reply, **kw):
    content = json.dumps(reply) if isinstance(reply, dict) else reply
    return {"done": True, "done_reason": "stop", "message": {"content": content}, **kw}


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (None, "missing"),
        (event(" "), "missing"),
        (event(PASS, done_reason="length"), "truncated"),
        (event(FAIL, done=False), "truncated"),
        (event("{"), "invalid"),
        (event(PASS, done_reason=None), "invalid"),
        (event({**PASS, "error_location": 1}), "invalid"),
        (event({**FAIL, "error_location": True}), "invalid"),
        (event({**FAIL, "error_location": "1"}), "invalid"),
        (event({**FAIL, "explanation": " "}), "invalid"),
        (event({**FAIL, "other": False}), "invalid"),
        (event(json.dumps(PASS).replace("{", '{"verdict":"FAIL",')), "invalid"),
        (event(PASS, message={"tool_calls": [{"name": "read"}]}), "invalid"),
    ],
)
def test_incorrect(data, status):
    result = pilot.classify(data)
    assert result.status == status and result.review is None
    assert not pilot.score(result, "PASS") and not pilot.score(result, "FAIL")


def test_verdict_and_usage():
    for answer in (PASS, FAIL):
        r = pilot.classify(event(answer, prompt_eval_count=25, eval_count=12))
        assert (r.input_tokens, r.output_tokens) == (25, 12)
        assert pilot.score(r, "PASS") + pilot.score(r, "FAIL") == 1
        assert pilot.score(r, answer["verdict"]) == 1


def test_matched_excluded_packets():
    jobs = pilot.requests()
    assert len(jobs) == 4
    assert [(i, a) for i, a, b in jobs] == [
        ("A", "generic"),
        ("A", "supervisor"),
        ("B", "supervisor"),
        ("B", "generic"),
    ]
    assert len({b["options"]["seed"] for _, _, b in jobs}) == 2
    for _, _, body in jobs:
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert "tools" not in body
        assert not any(
            x in str(body)
            for x in ("evaluator.md", "verification-key", "KineMetis-Evaluator-Private")
        )
        assert body["options"]["num_predict"] == 768
        assert body["think"] is False


def test_mock_no_replay_no_tool():
    sent = []

    async def mock(request):
        sent.append(request.url.path)
        if len(sent) == 1:
            raise httpx.ReadTimeout("synthetic")
        return httpx.Response(
            200,
            json=event(
                PASS,
                message={
                    "tool_calls": [{"name": "read", "args": {"path": "../canary"}}]
                },
            ),
        )

    async def run():
        async with httpx.AsyncClient(
            base_url=pilot.URL, transport=httpx.MockTransport(mock)
        ) as client:
            for status in ("missing", "invalid"):
                result = await pilot.invoke(client, pilot.requests()[0][2])
                assert result.status == status

    asyncio.run(run())
    assert sent == ["/api/chat", "/api/chat"]


def test_intents_are_exclusive(tmp_path):
    p = tmp_path / "intent"
    pilot.persist(p, {"attempt": 1})
    with pytest.raises(FileExistsError):
        pilot.persist(p, {"attempt": 2})
    assert json.loads(p.read_text()) == {"attempt": 1}
