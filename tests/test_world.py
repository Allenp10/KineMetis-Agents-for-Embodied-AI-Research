"""The World Models API serves only listed, unchanged files. Synthetic data only."""

import json

import pytest
from conftest import local_client
from world_fixture import write


@pytest.fixture
def saved(tmp_path, monkeypatch):
    folder = tmp_path / "world"
    monkeypatch.setenv("WORLD_MODELS_DIR", str(folder))
    with local_client(tmp_path) as client:
        yield folder, client


def test_page_reports_when_nothing_is_saved(saved):
    _, client = saved
    assert client.get("/api/world-model").json() == {
        "ready": False,
        "export": None,
        "sha256": None,
    }
    assert client.get("/api/world-model/files/demo_1.png").status_code == 404


def test_saved_forecasts_are_served_with_their_label(saved):
    folder, client = saved
    made = write(folder)
    got = client.get("/api/world-model").json()
    assert got["ready"] and got["export"]["synthetic"] is True
    assert got["export"] == made
    for key, kind in (("sheet", "image/png"), ("paths", "application/octet-stream")):
        name = made["recordings"][0][key]["name"]
        response = client.get("/api/world-model/files/" + name)
        assert response.content == (folder / name).read_bytes()
        assert response.headers["content-type"] == kind
    assert client.get(
        "/api/world-model", headers={"Authorization": ""}
    ).status_code in (
        401,
        403,
    )


def test_changed_or_unlisted_files_are_refused(saved):
    folder, client = saved
    made = write(folder)
    (folder / "extra.bin").write_bytes(b"x")
    for name in ("extra.bin", "manifest.json", "..%2Fcontrol.db", "demo_9.png"):
        assert client.get("/api/world-model/files/" + name).status_code == 404
    name = made["recordings"][0]["paths"]["name"]
    raw = bytearray((folder / name).read_bytes())
    raw[0] ^= 1
    (folder / name).write_bytes(raw)
    assert client.get("/api/world-model/files/" + name).status_code == 409
    (folder / name).unlink()
    assert client.get("/api/world-model/files/" + name).status_code == 409


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"format": 1},
        {"format": 3},
        {"surprise": 1},
        {"recordings": []},
    ],
)
def test_test_recordings_and_damaged_exports_are_refused(saved, change):
    folder, client = saved
    made = write(folder)
    (folder / "manifest.json").write_text(json.dumps(made | change))
    response = client.get("/api/world-model")
    assert response.status_code == 409
    assert str(folder) not in response.text
