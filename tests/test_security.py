"""Local-only security regressions. No live provider or Docker access."""

import asyncio
import os
import stat

import pytest
from conftest import local_client
from fastapi.testclient import TestClient

from backend import process, remote, security, tools
from backend.engine import Engine
from backend.main import create_app
from backend.messages import Action, Objective
from backend.settings import Agent
from backend.store import Store, clean, uid


def test_private_routes_and_rotation(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8765") as c:
        for path in (
            "/",
            "/index.html",
            "/docs",
            "/openapi.json",
            "/api/state",
            "/api/events",
            "/api/files/example",
            "/api/live",
            "/api/runtime",
        ):
            response = c.get(path)
            assert response.status_code == 401
            assert response.headers["cache-control"] == "no-store"
        assert (
            c.post("/api/tasks", json={}, headers={"X-Control": "1"}).status_code == 401
        )
        password = security.operator_token(tmp_path)
        assert c.get("/api/state", auth=("other", password)).status_code == 401
        response = c.get("/api/state", auth=("operator", password))
        assert response.is_success
        assert password not in response.text
        assert response.headers["referrer-policy"] == "no-referrer"
    path = tmp_path / security.TOKEN_FILE
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.unlink()
    with local_client(tmp_path) as c:
        assert (
            c.get(
                "/api/state", headers={"Authorization": "Bearer " + password}
            ).status_code
            == 401
        )
        assert c.get("/api/state").is_success


def test_invalid_token_file(tmp_path):
    path = tmp_path / security.TOKEN_FILE
    path.write_text("invalid")
    with pytest.raises(RuntimeError):
        security.operator_token(tmp_path)


def test_authenticated_requests_still_require_local_origin(tmp_path):
    with local_client(tmp_path, headers={"X-Control": "1"}) as c:
        for headers in (
            {"Origin": "null"},
            {"Origin": "http://127.0.0.1:1234"},
            {"Host": "testserver"},
            {"Sec-Fetch-Site": "same-site"},
        ):
            assert c.post("/api/tasks", headers=headers, json={}).status_code == 403
        assert c.get("/api/state").json()["tasks"] == []


def test_config_cannot_enable_server_permissions(tmp_path):
    with local_client(tmp_path, headers={"X-Control": "1"}) as c:
        cfg = c.get("/api/state").json()["config"]
        assert cfg["execution"] == "disabled"
        assert c.put("/api/settings", json=cfg).status_code == 200
        assert (
            c.put("/api/settings", json=cfg | {"execution": "host"}).status_code == 403
        )
        assert (
            c.put("/api/settings", json=cfg | {"execution": "docker"}).status_code
            == 200
        )
        cfg["worker"].update(provider="openai", model="gpt-6.3-astra")
        assert c.put("/api/settings", json=cfg).status_code == 403
        cfg["worker"].update(provider="ollama", url="https://example.org/v1")
        assert c.put("/api/settings", json=cfg).status_code == 403
        cfg["worker"].update(
            provider="mock", url="", prompt=security.operator_token(tmp_path)
        )
        assert c.put("/api/settings", json=cfg).status_code == 400


def test_compatible_destination_and_local_key_binding(monkeypatch):
    url = "https://example.org/v1"
    assert not security.provider_allowed("compatible", url)
    monkeypatch.setenv("KINEMETIS_COMPATIBLE_URL", url)
    assert security.provider_allowed("compatible", url + "/")
    assert not security.provider_allowed("compatible", url + "/extra")
    assert not security.provider_allowed("ollama", url)
    local = "http://127.0.0.1:11434/v1"
    assert security.provider_allowed("ollama", local)
    monkeypatch.setenv("OLLAMA_API_KEY", "fixture")
    assert not security.provider_allowed("ollama", local)
    monkeypatch.setenv("KINEMETIS_OLLAMA_URL", local)
    assert security.provider_allowed("ollama", local)


def test_hosted_block_precedes_transport(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    def unexpected(**kwargs):
        pytest.fail("Transport was constructed")

    monkeypatch.setattr(remote.httpx, "AsyncClient", unexpected)
    a = Agent(provider="openai", role="worker", model="fixture", prompt="test")
    with pytest.raises(PermissionError):
        asyncio.run(remote.stream(a, "test", {}, None))


def test_disabled_commands_and_docker_failure(tmp_path, monkeypatch):
    e = Engine(Store(tmp_path))
    t = e.create(Objective(objective="Controller policy"))
    t["call"] = uid()
    t["grant"] = t["call"]
    action = Action(summary="test", tool="python", args={"args": ["-V"]})
    launches = []

    async def missing(*args, **kwargs):
        launches.append((args, kwargs))
        raise FileNotFoundError

    monkeypatch.setattr(process.asyncio, "create_subprocess_exec", missing)
    for mode in ("disabled", "host"):
        e.config["execution"] = mode
        assert not set(e.catalog()).intersection(tools.COMMANDS)
        with pytest.raises(PermissionError):
            asyncio.run(tools.execute(e, t, action))
        with pytest.raises(PermissionError):
            asyncio.run(process.run(e, t, ["python", "-V"]))
    assert not launches
    e.config["execution"] = "docker"
    with pytest.raises(FileNotFoundError):
        asyncio.run(tools.execute(e, t, action))
    assert len(launches) == 1
    args, options = launches[0]
    assert args[:2] == ("docker", "run")
    assert {"--read-only", "--network=none", "--cap-drop=ALL", "--pull=never"} <= set(
        args
    )
    assert args[args.index("--user") + 1].split(":")[0] != "0"
    assert not any(k.endswith("_API_KEY") for k in options["env"])
    e.s.db.close()


def test_fresh_approval_after_restart(tmp_path):
    e = Engine(Store(tmp_path))
    t = e.create(Objective(objective="Restart", approval=True))
    t.update(call=uid(), pending={"tool": "validate", "summary": "Check route"})
    t["grant"] = t["call"]
    e.move(t, "WAITING_FOR_TOOL")
    e.s.db.close()
    e = Engine(Store(tmp_path))
    t = e.s.tasks[t["id"]]
    asyncio.run(e.tick(t))
    assert "grant" not in t and t["state"] == "WAITING_FOR_HUMAN"
    e.s.db.close()


def test_artifact_lookup_uses_exact_workspace_entries(tmp_path):
    with local_client(tmp_path, headers={"X-Control": "1"}) as c:
        task = c.post(
            "/api/tasks", json={"objective": "Test downloads", "assignee": "human"}
        ).json()
        root = tmp_path / "work" / task["id"]
        (root / "reports").mkdir(parents=True, exist_ok=True)
        name = "reports/results #1 & 2.txt"
        (root / name).write_text("completed")
        endpoint = "/api/files/" + task["id"]
        assert name in c.get(endpoint).json()
        for download in (True, False):
            res = c.get(endpoint, params={"name": name, "download": download})
            assert res.status_code == 200 and res.text == "completed"
        for missing in ("reports", "reports/absent.txt", name.upper()):
            assert c.get(endpoint, params={"name": missing}).status_code == 404
        assert c.get(endpoint, params={"name": "reports/.hidden"}).status_code == 400


def test_redaction(tmp_path):
    token = security.operator_token(tmp_path)
    for text in [
        token,
        "ghp_" + "x" * 32,
        "https://person:fixture@example.org/",
        'password="fixture"',
        "Basic " + "a" * 35,
    ]:
        assert text not in clean(text)
    assert clean(
        {"client_secret": "hidden", "access_token": "hidden", "note": "ok"}
    ) == {"note": "ok"}


def test_stored_blocked_profile_pauses_before_request(tmp_path):
    e = Engine(Store(tmp_path))
    e.config["supervisor"].update(provider="deepseek", model="deepseek-v4-pro")
    t = e.create(Objective(objective="Review gate"))
    e.move(t, "PLANNING")
    asyncio.run(e.tick(t))
    assert t["state"] == "PAUSED" and t["resume"] == "PLANNING"
    assert not t["active"] and not e.s.all("usage")
    e.config["supervisor"].update(provider="mock", model="offline")
    e.control(t, "resume")
    asyncio.run(e.tick(t))
    assert t["state"] == "QUEUED" and not t["gate"]
    e.s.db.close()


def test_redaction_across_output_blocks(tmp_path, monkeypatch):
    monkeypatch.setenv("KINEMETIS_ALLOW_HOST", "1")
    e = Engine(Store(tmp_path))
    e.config["execution"] = "host"
    t = e.create(Objective(objective="Split output"))
    t["call"] = uid()
    value = "km_" + "x" * 43
    command = "print('A'*4090 + 'km_' + 'x'*43)"
    result = asyncio.run(process.run(e, t, ["python", "-I", "-c", command]))
    assert result["stdout"].strip().endswith("[redacted]")
    assert value not in result["stdout"] and value not in str(e.s.events())
    e.s.db.close()
