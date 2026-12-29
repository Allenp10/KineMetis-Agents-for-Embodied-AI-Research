import asyncio

import pytest

from backend import tools
from backend.engine import Engine
from backend.messages import Action, Objective
from backend.store import Store, uid


def test_files(tmp_path, monkeypatch):
    monkeypatch.setenv("KINEMETIS_ALLOW_HOST", "1")
    e = Engine(Store(tmp_path))
    e.config["execution"] = "host"
    t = e.create(Objective(objective="hello"))

    def call(tool, **args):
        t["call"] = uid()
        a = Action(tool=tool, args=args, summary="test")
        if tools.gate(e, t, a):
            t["grant"] = t["call"]
        return asyncio.run(tools.execute(e, t, a))

    for f in ("../x", "C:/x", ".env", "a/.git/config", "//unc", "a\\x", "con.txt"):
        with pytest.raises(ValueError):
            call("write", path=f, text="bad")
    call("write", path="a/main.py", text="print(42)")
    assert "42" in call("python", args=["a/main.py"])["stdout"]
    call("edit", path="a/main.py", old="42", new="10")
    call("rollback", path="a/main.py")
    assert "42" in call("read", path="a/main.py")["text"]
    with pytest.raises(PermissionError):
        t["call"] = uid()
        asyncio.run(
            tools.execute(
                e,
                t,
                Action(tool="command", summary="test", args={"argv": ["echo", "hi"]}),
            )
        )
    e.s.db.close()
