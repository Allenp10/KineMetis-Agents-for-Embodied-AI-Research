import pytest
from conftest import local_client
from test_flow import H

from backend import memory
from backend.store import Store


def test_protected_summary_and_linked_notes(tmp_path):
    s = Store(tmp_path)
    original = memory.save(s, None, "Prior paired training result", "shared", "taskid")
    s.db.close()
    with local_client(tmp_path, headers=H) as c:
        url = "/api/memory"
        data = {"text": "Operator observation", "scope": "worker"}
        assert c.put(url, json=dict(data, id=original["id"])).status_code == 400
        assert c.put(url, json=dict(data, text="  ")).status_code == 422
        assert c.put(url, json=dict(data, source="taskid")).status_code == 422
        note = c.put(url, json=dict(data, reference=original["id"])).json()
        assert note["source"] == "operator" and note["source_task"] == "taskid"
        assert c.put(url, json=dict(data, reference=note["id"])).status_code == 400
        changed = c.put(url, json=dict(data, id=note["id"], text="Edited note")).json()
        assert changed["reference"] == original["id"]
        assert c.get(url + "?q=TRAINING+paired&origin=task").json()["items"] == [
            original
        ]
        assert c.get(url + "?origin=operator&scope=worker").json()["items"] == [changed]
        assert c.get(url + "?scope=supervisor").json()["items"] == []
        assert c.get(url + "?q=%25").json()["items"] == []


def test_page_and_scope_isolation(tmp_path):
    s = Store(tmp_path)
    try:
        for i in range(26):
            memory.save(s, None, "CartPole " + str(i), "worker", "operator")
        memory.save(s, None, "Unrelated", "shared", "operator")
        first = memory.page(s)
        second = memory.page(s, offset=24)
        assert first["more"] and not second["more"]
        assert len({m["id"] for m in first["items"] + second["items"]}) == 27
        task = {"objective": "Evaluate CartPole"}
        assert memory.recall(s, task, "supervisor") == []
        assert len(memory.recall(s, task, "worker")) == 4
        with pytest.raises(ValueError):
            memory.edit(
                s, memory.Note(id="missing", scope="project", text="New content")
            )
    finally:
        s.db.close()
