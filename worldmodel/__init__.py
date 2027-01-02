"""World model research code. Runs in the Linux GPU environment and never imports backend."""

import hashlib
from pathlib import Path

CODE = Path(__file__).resolve().parent


def sources(folder=CODE):
    return sorted([*folder.glob("*.py"), folder / "run.sh"], key=lambda p: p.name)


def code_digest(folder=CODE):
    """One hash over every source file. The controller and each job compute it alike."""
    total = hashlib.sha256()
    for path in sources(folder):
        total.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return total.hexdigest()
