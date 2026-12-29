"""Operator-selected, read-only source imports. Copy text only into private workspaces."""

import os
from pathlib import Path

from . import tools
from .settings import ROOT
from .store import clean


def available():
    options = {
        "Navigation example": ROOT / "examples/navigation",
        "CartPole PPO (optional)": ROOT / "examples/cartpole",
    }
    if source := os.getenv("PROJECTS_DIR"):
        root = Path(source).resolve()
        for p in root.iterdir():
            if (
                p.is_dir()
                and p.resolve() == p
                and not p.name.startswith(".")
                and clean(p.name) == p.name
            ):
                options[p.name] = p
    return options


def import_project(s, t):
    source = available().get(t["source"])
    if not source:
        raise ValueError("Unknown source")
    root = s.folder(t)
    total = 0
    copied = []
    for name in tools.files(source):
        p = tools.path(source, name)
        if (
            p.suffix.lower()
            not in {
                ".py",
                ".md",
                ".cpp",
                ".c",
                ".h",
                ".hpp",
                ".toml",
                ".txt",
                ".rs",
                ".ts",
                ".tsx",
                ".json",
                ".yaml",
                ".yml",
                ".cmake",
                ".xml",
                ".urdf",
            }
            or p.stat().st_size > 250000
        ):
            continue
        if any(
            k in p.name.lower()
            for k in ["secret", "credential", "token", "password", "private_key"]
        ):
            continue
        data = tools.read(p, 250000)
        if data != clean(data) or "\ufffd" in data:
            continue
        total += len(data)
        if total > 10000000:
            raise ValueError("Project import limit")
        dest = tools.path(root, name)
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data.encode())
        copied.append(name)
    return copied
