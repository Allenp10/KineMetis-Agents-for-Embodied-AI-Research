import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.security import operator_token


def local_client(directory, delay=0.35, headers=None):
    return TestClient(
        create_app(directory, delay),
        base_url="http://127.0.0.1:8765",
        headers={
            "Authorization": "Bearer " + operator_token(directory),
            **(headers or {}),
        },
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for role in ["WORKER", "SUPERVISOR"]:
        monkeypatch.setenv(role + "_PROVIDER", "mock")
        monkeypatch.setenv(role + "_MODEL", "offline")
        monkeypatch.delenv(role + "_URL", raising=False)
    for p in ["OPENAI", "DEEPSEEK", "COMPATIBLE", "OLLAMA", "VLLM"]:
        monkeypatch.delenv(p + "_API_KEY", raising=False)
    monkeypatch.delenv("PROJECTS_DIR", raising=False)
    for name in (
        "ALLOW_HOST",
        "ALLOW_HOSTED",
        "ALLOW_LIBERO",
        "COMPATIBLE_URL",
        "OLLAMA_URL",
        "VLLM_URL",
    ):
        monkeypatch.delenv("KINEMETIS_" + name, raising=False)
    monkeypatch.delenv("RESEARCH_HOSTS", raising=False)
