import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for role in ["WORKER", "SUPERVISOR"]:
        monkeypatch.setenv(role + "_PROVIDER", "mock")
        monkeypatch.setenv(role + "_MODEL", "offline")
        monkeypatch.delenv(role + "_URL", raising=False)
    for p in ["OPENAI", "DEEPSEEK", "COMPATIBLE", "OLLAMA", "VLLM"]:
        monkeypatch.delenv(p + "_API_KEY", raising=False)
    monkeypatch.delenv("PROJECTS_DIR", raising=False)
