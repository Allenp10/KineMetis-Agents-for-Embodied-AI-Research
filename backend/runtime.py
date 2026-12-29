"""Local capabilities. Only probe the fixed loopback service, never user-supplied URLs."""

import os
from pathlib import Path

import httpx

from .security import host_enabled
from .settings import ROOT
from .store import clean


def rl_python() -> Path:
    return (
        ROOT / ".venv-rl" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )


def rl_available() -> bool:
    return rl_python().is_file() and (ROOT / ".venv-rl" / ".installed").is_file()


async def capabilities():
    models = []
    reachable = False
    try:
        async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
            result = await client.get("http://127.0.0.1:11434/api/tags")
            result.raise_for_status()
            models = [
                x["name"]
                for x in result.json()["models"]
                if isinstance(x.get("name"), str)
                and "cloud" not in x["name"].lower()
                and not x.get("remote_host")
            ]
            reachable = True
    except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError):
        pass
    return clean(
        dict(
            host_enabled=host_enabled(),
            hosted_enabled=os.getenv("KINEMETIS_ALLOW_HOSTED") == "1",
            compatible_enabled=bool(os.getenv("KINEMETIS_COMPATIBLE_URL")),
            cartpole=rl_available(),
            ollama=reachable,
            models=models,
            openai=bool(os.getenv("OPENAI_API_KEY")),
            deepseek=bool(os.getenv("DEEPSEEK_API_KEY")),
        )
    )
