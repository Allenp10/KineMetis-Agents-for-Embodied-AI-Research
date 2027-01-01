import asyncio
import json
import socket
import time

import pytest
import uvicorn
from conftest import local_client
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_flow import H, wait
from test_research import terminal

from backend import accounting, cli
from backend.engine import Engine
from backend.main import create_app
from backend.messages import Objective
from backend.store import Store


def test_scoped_reservations(tmp_path):
    e = Engine(Store(tmp_path))
    a, b = [e.create(Objective(objective="test roles")) for _ in range(2)]
    accounting.update(
        e,
        accounting.Change.model_validate(
            {"worker": {"tokens": 12, "dollars": 1}, "daily": {"dollars": 2}}
        ),
    )
    accounting.reserve(e, a, 10, 0.95, "worker")
    with pytest.raises(OverflowError):
        accounting.reserve(e, b, 3, 0, "worker")
    assert b["gate"] == "worker tokens limit exceeded"
    with pytest.raises(OverflowError):
        accounting.reserve(e, b, 1, 0.1, "worker")
    assert b["gate"] == "worker dollars limit exceeded"
    with pytest.raises(OverflowError):
        accounting.reserve(e, b, 1, 1.1, "supervisor")
    assert b["gate"] == "daily dollars limit exceeded"
    accounting.reserve(e, b, 2, 1, "supervisor")
    data = accounting.balances(e, a)["scopes"]
    assert data["project"]["tokens"]["reserved"] == 12
    assert data["task"]["tokens"]["reserved"] == 10
    assert data["supervisor"]["dollars"]["reserved"] == 1
    assert data["daily"]["dollars"]["remaining"] == pytest.approx(0.05)
    e.s.db.close()


@pytest.mark.parametrize("state", ["PLANNING", "CANCELLED"])
def test_recovered_hold_counts_once_and_daily_rolls_over(tmp_path, state):
    e = Engine(Store(tmp_path))
    t = e.create(Objective(objective="inspect after restart"))
    t.update(
        active=True,
        state=state,
        reservation={
            "id": "once",
            "agent": "supervisor",
            "at": time.time() - 86401,
            "cost": 1,
            "tokens": 60,
        },
    )
    e.s.log(t, "supervisor", "reserved", "simulated interrupted call")
    e.s.db.close()
    for _ in range(2):
        e = Engine(Store(tmp_path))
        data = accounting.balances(e)["scopes"]
        assert data["daily"]["dollars"]["used"] == 0
        assert data["project"]["dollars"]["used"] == 1
        assert data["supervisor"]["tokens"]["used"] == 60
        assert e.s.tasks[t["id"]]["state"] == (
            "CANCELLED" if state == "CANCELLED" else "WAITING_FOR_HUMAN"
        )
        assert not e.s.tasks[t["id"]]["active"]
        e.s.db.close()


def test_task_pauses_and_policy_persists(tmp_path):
    with local_client(tmp_path, 0.005, H) as c:
        before = c.get("/api/state").json()["config"]
        for patch in [
            {"project": {"tokens": 0}},
            {"daily": {"tokens": -1}},
            {"worker": {"dollars": False}},
            {"agent": {}},
            {"worker": None},
            {},
        ]:
            assert c.patch("/api/budget", json=patch).status_code in (400, 422)
        limits = {
            "worker": {"tokens": 0},
            "project": {"dollars": 8},
            "daily": {"tokens": 100000},
        }
        c.patch("/api/budget", json=limits).raise_for_status()
        assert c.put("/api/settings", json=before).status_code == 409
        task = c.post(
            "/api/tasks", json={"objective": "test budget private name"}
        ).json()
        t = wait(c, "BUDGET_EXCEEDED")
        assert t["gate"] == "worker tokens limit exceeded"
        assert not any(
            x["agent"] == "worker" for x in c.get("/api/state").json()["usage"]
        )
        target = "/api/budget/tasks/" + task["id"]
        c.patch(target, json={"dollars": 2}).raise_for_status()
        audit = c.get("/api/budget/audit").json()
        assert any(x["type"] == "budget.blocked" for x in audit["events"])
        assert "private name" not in json.dumps(c.get("/api/gateway/tasks").json())
    with local_client(tmp_path, 0.005, H) as c:
        caps = c.get("/api/budget?task_id=" + task["id"]).json()["scopes"]
        assert (
            caps["worker"]["tokens"]["limit"] == 0
            and caps["task"]["dollars"]["limit"] == 2
        )
        c.patch("/api/budget", json={"worker": {"tokens": None}}).raise_for_status()
        assert terminal(c)["state"] == "BUDGET_EXCEEDED"
        c.post("/api/tasks/" + task["id"] + "/resume", json={}).raise_for_status()
        assert wait(c, "COMPLETED")["cost"] == 0


def test_cli_and_paid_consent():
    calls = []

    async def request(*args):
        calls.append(args)

    def run(*args):
        return asyncio.run(cli.dispatch(cli.parser().parse_args(args), request))

    for cmd in [
        "research run --configured --budget-usd 2",
        "research run --allow-paid --budget-usd 2",
        "research run --protocol reach --configured",
        "mcp serve --allow-study grid --grant-id example1",
        "mcp serve --role engineer --allow-study grid",
        "budget agent engineer --clear --usd 1",
        "budget status --task ../../../settings",
    ]:
        with pytest.raises(ValueError):
            run(*cmd.split())
    assert not calls
    run("budget", "agent", "engineer", "--usd", "0", "--tokens", "100")
    assert calls[-1] == (
        "PATCH",
        "/api/budget",
        {"worker": {"tokens": 100, "dollars": 0}},
    )
    run("budget", "set", "--project-usd", "7", "--daily-usd", "2")
    assert calls[-1][-1] == {"project": {"dollars": 7}, "daily": {"dollars": 2}}


def test_grant_survives_restart(tmp_path):
    data = dict(grant_id="trial-001", protocol="grid")
    with local_client(tmp_path, 0.005, H) as c:
        url = "/api/gateway/studies"
        assert c.post(url, json={**data, "configured": True}).status_code == 422
        result = c.post(url, json=data).json()
        assert c.post(url, json=data).status_code == 409
        t = terminal(c, result["id"])
        assert t["state"] == "COMPLETED" and not t["research"]["config"]["configured"]
        assert "delta" in c.get("/api/gateway/tasks/" + t["id"]).json()["result"]
    with local_client(tmp_path, 0.005, H) as c:
        assert c.post(url, json={**data, "protocol": "reach"}).status_code == 409
        assert len(c.get("/api/state").json()["tasks"]) == 1


def test_mcp_stdio_and_cli_on_disposable_controller(tmp_path):
    async def exercise():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(
                uvicorn.Config(
                    create_app(tmp_path, 0.01), log_level="error", access_log=False
                )
            )
            task = asyncio.create_task(server.serve(sockets=[sock]))
            args = ["--port", str(port), "--data-dir", str(tmp_path)]

            async def run(*command):
                return await cli.execute(cli.parser().parse_args([*args, *command]))

            try:
                async with asyncio.timeout(10):
                    while not server.started:
                        await asyncio.sleep(0.02)
                result = await run("budget", "agent", "engineer", "--usd", "2")
                assert result["scopes"]["worker"]["dollars"]["limit"] == 2

                async def session_test(*extra):
                    config = await run("mcp", "config", *extra)
                    assert ".operator-token" not in json.dumps(config)
                    params = StdioServerParameters(
                        **next(iter(config["mcpServers"].values())), cwd=str(tmp_path)
                    )
                    async with (
                        stdio_client(params) as streams,
                        ClientSession(*streams) as session,
                    ):
                        await session.initialize()
                        tools = {v.name for v in (await session.list_tools()).tools}
                        assert ("run_study" in tools) == bool(extra)
                        assert (
                            await session.call_tool("budget_status", {})
                        ).structuredContent == result
                        for name in (
                            "approve",
                            "budget_set",
                            "run_study",
                            "task_status",
                        ):
                            denied = await session.call_tool(
                                name, {"hidden": "private-fixture"}
                            )
                            assert denied.isError and "private-fixture" not in str(
                                denied
                            )
                        if not extra:
                            assert (await session.call_tool("run_study", {})).isError
                            return
                        created = (
                            await session.call_tool("run_study", {})
                        ).structuredContent
                        assert created["protocol"] == "grid"
                        assert (await session.call_tool("run_study", {})).isError
                        assert (
                            len(
                                (
                                    await session.call_tool("list_tasks", {})
                                ).structuredContent["tasks"]
                            )
                            == 1
                        )
                        for _ in range(100):
                            record = await run("research", "status", created["id"])
                            if record["state"] == "COMPLETED":
                                break
                            await asyncio.sleep(0.1)
                        assert record["state"] == "COMPLETED"
                        status = await session.call_tool(
                            "task_status", {"task_id": created["id"]}
                        )
                        assert status.structuredContent == record

                assert await run("mcp", "call", "budget_status") == result
                assert await run("mcp", "call", "compute_status") == await run(
                    "budget", "compute"
                )
                await session_test()
                await session_test(
                    "--role",
                    "engineer",
                    "--allow-study",
                    "grid",
                    "--grant-id",
                    "stdio-001",
                )
            finally:
                server.should_exit = True
                await task

    asyncio.run(exercise())


def test_invalid_usage_cannot_offset_spending():
    rates = [8, 0.4, 40]
    m = accounting.measure(
        {
            "input_tokens": -2,
            "output_tokens": 10,
            "total_tokens": -100,
            "input_tokens_details": "invalid",
        },
        "prompt",
        "response",
        rates,
    )
    assert m["estimated"] and m["tokens"] >= 10 and m["cost"] >= 0
    m = accounting.measure(
        {"input_tokens": 15, "output_tokens": 5, "total_tokens": 1}, "", "", rates
    )
    assert m["tokens"] == 20
