"""Simulated local model traffic, never a connection to a live Ollama server."""

import asyncio
import json

import httpx
import pytest

from backend import remote
from backend.engine import Engine
from backend.messages import Action, Objective, Plan, Review
from backend.responses import InvalidReply, local_schema, parse_reply
from backend.store import Store

FILES = [
    "setup.sh",
    "verify_environment.py",
    "run_evaluation.sh",
    "analyze_results.py",
    "README.md",
    "experiment_config.json",
]
OBJECTIVE = (
    "Prepare files only.\nCreate the following deliverables:\n- "
    + "\n- ".join(FILES)
    + "\n\nSimulation only."
)
PLAN = dict(steps=["Prepare files"], criteria=["All files present"], summary="Plan")
APPROVAL = dict(
    decision="approve",
    criteria={"All files present": True},
    evidence=["File snapshots"],
    problems=[],
    changes=[],
    next_action="done",
    confidence=1,
    human=False,
    summary="Reviewed",
)


@pytest.fixture
def local(tmp_path):
    engine = Engine(Store(tmp_path))
    engine.config["worker"].update(
        provider="ollama", model="fixture", retries=1, rpm=1000
    )
    task = engine.create(Objective(objective="Prepare setup instructions", dollars=0))
    engine.move(task, "RUNNING")
    yield engine, task
    engine.s.db.close()


def simulate(monkeypatch, messages):
    requests = []
    replies = iter(messages)

    def respond(req):
        assert req.url.path == "/api/chat"
        body = json.loads(req.content)
        requests.append(body)
        message = next(replies)
        if isinstance(message, httpx.Response):
            return message
        return native_reply(message)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        remote.httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    return requests


def native_reply(text, reason="stop", i=25, o=15):
    chunks = [dict(message=dict(content=text, thinking="private-fixture"), done=False)]
    if reason:
        chunks.append(
            dict(done=True, done_reason=reason, prompt_eval_count=i, eval_count=o)
        )
    return httpx.Response(
        200, text="".join(json.dumps(chunk) + "\n" for chunk in chunks)
    )


def test_repair_after_list_charges_attempts_without_replaying_tool(local, monkeypatch):
    e, t = local
    t["approval"] = True
    e.config["require_approval"] = ["write"]
    requests = simulate(
        monkeypatch,
        [
            '{"summary":"Inspect","tool":"list","args":{}}',
            '{"summary":"private-fixture","tool":"write","args":{"path":"setup.sh"}}',
            '{"summary":"Prepare","tool":"write","args":{"path":"setup.sh","text":"# prepared"}}',
        ],
    )

    async def run():
        for _ in range(4):
            await e.tick(t)
        assert t["state"] == "WAITING_FOR_HUMAN"
        assert [r["tool"] for r in t["results"]] == ["list"]
        assert not (e.s.folder(t) / "setup.sh").exists()
        e.control(t, "approve")
        await e.tick(t)

    asyncio.run(run())
    assert (e.s.folder(t) / "setup.sh").read_text() == "# prepared"
    assert len(requests) == 3 and t["tokens"] == 120 and t["cost"] == 0
    assert len(e.s.all("usage")) == 3 and not e.holds
    assert len([v for v in e.s.events() if v["type"] == "tool.start"]) == 2
    assert not any(v["type"] == "warning" for v in e.s.events())
    branches = requests[0]["format"]["anyOf"]
    specs = {
        b["properties"]["tool"]["enum"][0]: b["properties"]["args"] for b in branches
    }
    assert set(specs) == set(e.catalog()) and "command" not in specs
    assert set(specs["write"]["required"]) == {"path", "text"}
    assert "args.text" in requests[-1]["messages"][-1]["content"]
    assert "private-fixture" not in json.dumps([e.s.events(), t, requests])


@pytest.mark.parametrize(
    ("invalid", "expected"),
    [
        ('{"summary":"draft","tool":"command","args":{}}', "unavailable tool"),
        ('{"summary":"draft","tool":"write","args":"private-fixture"}', "args"),
        ('{"tool":"write","args":{}}', "summary"),
        (
            '{"summary":"draft","tool":"list","private-fixture":"hidden"}',
            "unexpected field",
        ),
        ('{"summary":"private-fixture"', "invalid JSON"),
    ],
)
def test_bad_reply_exhausts_local_retry_safely(local, monkeypatch, invalid, expected):
    e, t = local
    requests = simulate(monkeypatch, [invalid, invalid])
    asyncio.run(e.tick(t))
    assert len(requests) == 2 and t["state"] == "FAILED"
    assert expected in t["error"]
    assert "private-fixture" not in json.dumps([t, requests, e.s.events()])
    assert not t["results"] and "pending" not in t
    assert not any(v["type"] == "tool.start" for v in e.s.events())


def test_local_supervisor_schemas_and_json_mode(local):
    e, _ = local
    profile = remote.Agent.model_validate(e.config["worker"])
    for kind in (Plan, Review):
        schema = local_schema(kind, e.catalog())
        _, body = remote.payload(profile, "mock", schema)
        assert body["format"] == kind.model_json_schema()
    profile.json_mode = False
    assert "format" not in remote.payload(profile, "mock", schema)[1]
    with pytest.raises(InvalidReply):
        parse_reply(
            Action, '{"summary":"test","tool":"list","args":{"extra":1}}', e.catalog()
        )


def test_repair_cannot_bypass_token_cap(local, monkeypatch):
    e, t = local
    requests = simulate(monkeypatch, ["{}", "{}"])
    first = remote.reserve

    def limit(engine, task, n, cost, role):
        if not task["tokens"]:
            task["budget"] = n + 1
        first(engine, task, n, cost, role)

    monkeypatch.setattr(remote, "reserve", limit)
    asyncio.run(e.tick(t))
    assert t["state"] == "BUDGET_EXCEEDED" and len(requests) == 1
    assert t["tokens"] == 40 and not t["results"] and not e.holds


def test_paused_retry_inspects_once_and_submits_six_files(local, monkeypatch):
    e, t = local
    e.config["supervisor"].update(
        provider="ollama", model="review-fixture", rpm=1000, context=24576, output=3072
    )
    t.update(
        objective=OBJECTIVE,
        baseline=1,
        step=2,
        gate="Repeated identical actions",
        progress="stale inspection",
        pending={"tool": "list"},
        results=[dict(id=str(i), tool="list", args={}, files=[]) for i in range(3)],
    )
    e.move(t, "WAITING_FOR_HUMAN")
    e.control(t, "retry")
    assert t["baseline"] == len(t["results"]) == 3
    assert "pending" not in t and "progress" not in t
    listing = dict(tool="list", args={}, summary="Inspect")
    writes = [
        dict(
            tool="write",
            args=dict(path=name, text="# fixture " + name + " x" * 1650),
            summary="Draft",
        )
        for name in FILES
    ]
    replies = [
        PLAN,
        listing,
        listing,
        *writes,
        dict(tool="submit", args={}, summary="Files prepared only"),
        APPROVAL,
    ]
    requests = simulate(monkeypatch, map(json.dumps, replies))

    async def run():
        for _ in range(25):
            await e.tick(t)

    asyncio.run(run())
    assert t["state"] == "COMPLETED"
    assert [r["tool"] for r in t["results"][3:]] == ["list"] + ["write"] * 6
    assert len(requests) == len(replies) and t["cost"] == 0
    assert "stale inspection" not in json.dumps(requests)
    for req, write in zip(requests[3:9], writes, strict=True):
        branches = req["format"]["anyOf"]
        assert [b["properties"]["tool"]["enum"][0] for b in branches] == [
            "write",
            "submit",
        ]
        name = write["args"]["path"]
        assert branches[0]["properties"]["args"]["properties"]["path"]["enum"] == [name]
        assert (e.s.folder(t) / name).read_text() == write["args"]["text"]
    review = requests[-1]
    assert review["model"] == "review-fixture" and t["review"] == APPROVAL
    observed = json.loads(
        review["messages"][-1]["content"].split("Untrusted evidence and memory:\n")[1]
    )["observed"]
    assert set(observed["file_excerpts"]) == set(FILES)
    assert observed["deliverables"]["missing"] == []
    assert all(
        "# fixture " + name in review["messages"][-1]["content"] for name in FILES
    )


def test_missing_files_block_premature_approval(local, monkeypatch):
    e, t = local
    e.config["supervisor"].update(provider="ollama", model="review-fixture")
    t.update(
        objective=OBJECTIVE, plan=PLAN, results=[dict(tool="list", files=[], args={})]
    )
    (e.s.folder(t) / FILES[0]).write_text("  ")
    e.move(t, "WAITING_FOR_REVIEW")
    simulate(monkeypatch, [json.dumps(APPROVAL)])
    asyncio.run(e.tick(t))
    assert t["state"] == "REVISION_REQUESTED"
    assert all(name in t["review"]["controller_feedback"] for name in FILES)


def test_identical_actions_still_pause_within_one_attempt(local, monkeypatch):
    e, t = local
    action = dict(tool="search", args=dict(query="fixture"), summary="Search")
    t.update(
        baseline=3,
        results=[dict(tool="search", args=action["args"], hits=[]) for _ in range(3)],
    )
    simulate(monkeypatch, [json.dumps(action)] * 4)

    async def run():
        for _ in range(7):
            await e.tick(t)

    asyncio.run(run())
    assert (
        t["state"] == "WAITING_FOR_HUMAN" and t["gate"] == "Repeated identical actions"
    )
    assert len(t["results"]) == 6


def test_full_input_survives_context_growth(local, monkeypatch):
    e, t = local
    e.config["worker"].update(
        url="http://127.0.0.1:11434/v1",
        context=4096,
        max_context=8192,
        output=3072,
        model="qwen3.5:4b",
    )
    t.update(
        objective="Start. " + "操作" * 2000 + " Simulation only.",
        criteria=["Never execute commands"],
        instructions=[f"keep {x}" for x in range(9)],
        plan=PLAN,
    )
    requests = simulate(
        monkeypatch,
        [
            native_reply(
                '{"summary":"bad","tool":"write","args":{"path":"ignored.txt","text":"incomplete"}}',
                "length",
                3351,
                745,
            ),
            '{"summary":"Inspect","tool":"list","args":{}}',
        ],
    )
    asyncio.run(e.tick(t))
    assert t["state"] == "WAITING_FOR_TOOL" and t["pending"]["tool"] == "list"
    assert t["tokens"] == 4136 and not t["results"]
    assert [request["options"]["num_ctx"] for request in requests] == [4096, 8192]
    assert requests[0]["messages"] == requests[1]["messages"]
    for request in requests:
        assert request["truncate"] is False and request["shift"] is False
        assert request["think"] is False and request["keep_alive"] == 0
        assert request["options"]["num_predict"] == 3072
        assert request["messages"][0]["content"] == e.config["worker"]["prompt"]
        full = json.loads(request["messages"][1]["content"].split("\nUntrusted")[0])
        for key in ("objective", "instructions", "criteria", "plan"):
            assert full[key] == t[key]
    assert e.config["worker"]["context"] == 4096
    assert "ignored.txt" not in json.dumps([t, e.s.events()])


def test_resume_verified_checkpoint_preserves_first_artifact(local, monkeypatch):
    e, t = local
    t.update(objective=OBJECTIVE, criteria=["No execution"])
    e.config["worker"].update(context=8192, output=3072, retries=3)
    e.config["supervisor"].update(
        provider="ollama", model="fixture-reviewer", context=8192, output=3072
    )
    first = dict(
        tool="write", args=dict(path=FILES[0], text="# original"), summary="Prepared"
    )
    second = dict(
        tool="write",
        args=dict(path=FILES[1], text="# verified fixture"),
        summary="Prepared",
    )
    reqs = simulate(monkeypatch, map(json.dumps, [first, PLAN, first, second]))

    async def run():
        await e.tick(t)
        await e.tick(t)
        e.move(t, "FAILED")
        e.control(t, "retry")
        for _ in range(6):
            await e.tick(t)

    asyncio.run(run())
    assert t["changed"] == FILES[:2]
    assert (e.s.folder(t) / FILES[0]).read_text() == "# original"
    assert t["backups"][FILES[0]]["before"] is None
    assert [r["tool"] for r in t["results"]] == ["write", "write"]
    assert len(reqs) == 4
    for request in reqs[2:]:
        args = request["format"]["anyOf"][0]["properties"]["args"]
        assert args["properties"]["path"]["enum"] == [FILES[1]]
    from backend import tools

    (e.s.folder(t) / FILES[0]).write_text("# operator edit")
    assert "checkpoint" not in tools.evidence(e, t)


@pytest.mark.parametrize("complete", [True, False])
def test_section_recovery_has_only_one_gated_write_or_none(
    local, monkeypatch, complete
):
    e, t = local
    e.config["worker"].update(retries=2, output=3072, context=8192)
    e.config["require_approval"] = ["write"]
    t.update(objective=OBJECTIVE, results=[dict(tool="list", files=[], args={})])

    def section(text, more):
        return json.dumps(
            dict(
                tool="write",
                args=dict(path=FILES[0], text=text, more=more),
                summary="Part",
            )
        )

    requests = simulate(
        monkeypatch,
        [
            native_reply('{"tool":"write"', "length", 2700, 3072),
            section("first\n", True),
            section("second\n", not complete),
        ],
    )
    path = e.s.folder(t) / FILES[0]

    async def run():
        await e.tick(t)
        await e.tick(t)
        assert not path.exists() and len(t["results"]) == 1
        if complete:
            assert t["gate"] == "tool" and t["pending"]["args"] == {
                "path": FILES[0],
                "text": "first\nsecond\n",
            }
            e.control(t, "approve")
            await e.tick(t)
            assert path.read_text() == "first\nsecond\n"
        else:
            assert t["state"] == "FAILED" and "pending" not in t

    asyncio.run(run())
    assert len(requests) == 3 and t["tokens"] == 5852
    assert all(
        r["messages"][1]["content"].startswith(requests[0]["messages"][1]["content"])
        for r in requests
    )
    assert len([v for v in e.s.events() if v["type"] == "tool.start"]) == int(complete)


@pytest.mark.parametrize("decision", ["revise", "approve"])
def test_correction_exhaustion_requires_independent_revision(
    local, monkeypatch, decision
):
    e, t = local
    e.config["worker"].update(retries=3)
    e.config["supervisor"].update(provider="ollama", model="review-fixture", retries=2)
    t.update(plan=PLAN, results=[dict(tool="list", files=[], args={})])
    reply = dict(APPROVAL, decision=decision, changes=["Write one file at a time"])
    responses = [
        native_reply('{"tool":"list","summary":"Inspect"}', reason=None)
        for _ in range(4)
    ]
    reqs = simulate(monkeypatch, [*responses, json.dumps(reply)])

    async def run():
        await e.tick(t)
        assert t["state"] == "WAITING_FOR_REVIEW" and "recovery" in t
        await e.tick(t)

    asyncio.run(run())
    assert len(reqs) == 5 and reqs[-1]["model"] == "review-fixture"
    assert reqs[-1]["format"]["properties"]["criteria"]["required"] == PLAN["criteria"]
    assert "worker_failure" in reqs[-1]["messages"][-1]["content"]
    assert t["state"] == (
        "REVISION_REQUESTED" if decision == "revise" else "WAITING_FOR_HUMAN"
    )
    assert t["round"] == int(decision == "revise") and len(t["results"]) == 1
    assert "private-fixture" not in json.dumps([t, reqs, e.s.events()])


def test_oversize_prompt_at_ceiling_does_not_shrink_or_loop(local, monkeypatch):
    e, t = local
    e.config["worker"].update(context=8192, output=3072, retries=3)
    reqs = simulate(
        monkeypatch,
        [httpx.Response(400, json={"error": "context length private-fixture"})],
    )
    asyncio.run(e.tick(t))
    assert t["state"] == "FAILED" and len(reqs) == 1
    assert "full prompt" in t["error"] and not t["results"]
    assert "private-fixture" not in json.dumps([t, e.s.events()])
