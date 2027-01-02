"""Campaigns: fixed tries, one repeat on kept recordings, and a test set that opens once."""

import io
import json
import sqlite3
import zipfile
from dataclasses import replace

import pytest
from conftest import local_client
from test_flow import H
from test_world_study import client, faults, find, proposing, until  # noqa: F401

from backend import (
    campaign,
    cli,
    gateway,
    mcp_gateway,
    openings,
    rules,
    study,
    world,
    world_review,
    world_study,
)
from backend.engine import Engine
from backend.lifecycle import STOP
from backend.store import Store
from worldmodel.datasets import DATASETS

URL = "/api/world-model/campaigns"


def begin(client, **options):  # noqa: F811
    response = client.post(URL, json={"data": "practice", "seed": 0} | options)
    assert response.status_code == 200, response.text
    return response.json()["id"]


def finish(client, seconds=90, **options):  # noqa: F811
    t = until(client, begin(client, **options), seconds=seconds)
    assert t["state"] == "COMPLETED", t["gate"]
    return t


def steps(folder, key):
    """What the permanent table says about one campaign."""
    db = sqlite3.connect(folder / "data/control.db")
    sql = "SELECT step,data,task FROM openings WHERE campaign=? ORDER BY created"
    rows = db.execute(sql, (key,)).fetchall()
    db.close()
    return rows


# The whole way, with a stand-in for every Linux job.


def test_a_lucky_try_of_a_useless_idea_is_not_reported_as_a_win(
    client,  # noqa: F811
    faults,  # noqa: F811
    tmp_path,
):
    faults(**{"export_1@3": "better"})
    t = finish(client, data="practice_random", tries=3)
    r = t["research"]
    assert [x["status"] for x in r["tries"]] == [
        "not better",
        "looks better",
        "not better",
    ]
    assert r["conclusion"] == "repeat failed" and r["best"] == 2
    assert r["finding"].startswith("Not confirmed. In try 2 of 3, the model trained on")
    assert "did not bear that out" in r["finding"] and r["finding"] in t["report"]
    # The repeat ran once, unchanged, with new seeds on the second set. The test set stayed shut.
    again = find(client, r["repeat"]["task"])["research"]
    lucky = find(client, r["tries"][1]["task"])["research"]
    assert again["config"]["data"] == "practice_random_kept"
    assert again["config"]["seeds"] == [9, 10, 11]
    assert all(again["config"][k] == lucky["config"][k] for k in world_study.SHARED)
    assert steps(tmp_path, t["id"]) == [
        ("repeat", "practice_random_kept", r["repeat"]["task"])
    ]
    assert not any(j["stage"] == "unseal" for j in again["jobs"])
    assert "The test recordings were not opened." in t["report"]
    # Nobody can look at the kept recordings, also after they were used.
    url = f"/api/world-model?study={r['repeat']['task']}"
    assert client.get(url).status_code == 404
    page = f"/api/world-model?study={r['tries'][1]['task']}"
    assert client.get(page).status_code == 200
    # The general file browser hides them too, and still shows those of a try.
    for key, seen in ((r["repeat"]["task"], False), (r["tries"][1]["task"], True)):
        names = client.get(f"/api/files/{key}").json()
        assert "seeds.json" in names
        assert any(n.startswith("forecasts/") for n in names) == seen
        made = client.get(f"/api/files/{key}?name=forecasts/manifest.json")
        assert made.status_code == (200 if seen else 404)
    state = client.get("/api/state").json()
    assert not state["memory"]
    summary = client.get(f"/api/gateway/tasks/{t['id']}").json()
    assert summary["protocol"] == "world_campaign"
    assert summary["finding"] == r["finding"]
    assert summary["campaign"]["conclusion"] == "repeat failed"
    assert summary["campaign"]["tries_done"] == 3
    one = client.get(f"/api/gateway/tasks/{r['tries'][1]['task']}").json()
    assert one["finding"].endswith("so it is not confirmed.")


def test_an_idea_that_helps_is_confirmed_and_the_test_set_opens_once(client, tmp_path):  # noqa: F811
    t = finish(client, tries=1)
    r = t["research"]
    assert r["conclusion"] == "confirmed"
    assert r["finding"].startswith("Confirmed. The model trained on real actions")
    again = find(client, r["repeat"]["task"])
    jobs = again["research"]["jobs"]
    assert [j["status"] for j in jobs] == ["done"] * 21
    assert [j["id"] for j in jobs[14:]] == [
        "unseal",
        *(f"test-forecast-{s}" for s in (3, 4, 5)),
        "test-score",
        "test-recheck",
        "test-export",
    ]
    assert steps(tmp_path, t["id"]) == [
        ("repeat", "practice_kept", again["id"]),
        ("test", "practice_kept", again["id"]),
    ]
    # The repeat was checked and its opening was written down before anything was opened.
    events = client.get(f"/api/events?task={again['id']}").json()
    kinds = [(x["type"], x.get("job")) for x in events]
    checked = next(i for i, x in enumerate(events) if x["type"] == "verified")
    assert events[checked]["more"][0] == "unseal"
    assert checked < kinds.index(("intent", "unseal"))
    v = again["research"]["verified"]
    assert v["test"]["outcome"] == "Improved"
    assert r["repeat"]["test"]["better"] and r["training_range"][0] > 0
    assert "opened once" in again["report"]
    # Opened test recordings have no pictures, and the page cannot read them.
    place = tmp_path / "data/work" / again["id"] / "test/forecasts"
    assert {p.suffix for p in place.iterdir()} == {".bin", ".json"}
    with pytest.raises(ValueError, match="other recordings"):
        world.read(place)
    files = f"/api/files/{again['id']}"
    assert not [n for n in client.get(files).json() if n.startswith("test/")]
    assert client.get(files + "?name=test/forecasts/manifest.json").status_code == 404
    # The evidence holds every study and can be exported as long as nothing changed.
    url = f"/api/research/{t['id']}/bundle"
    with zipfile.ZipFile(io.BytesIO(client.get(url).content)) as z:
        names = set(z.namelist())
        record = json.loads(z.read("evidence.json"))
    assert {"report.md", "rules.py", "try-01/seeds.json", "repeat/report.md"} <= names
    assert "repeat/test/forecasts/manifest.json" in names
    assert [x["step"] for x in record["openings"]] == ["repeat", "test"]
    seeds = tmp_path / "data/work" / again["id"] / "test/seeds.json"
    seeds.write_bytes(seeds.read_bytes() + b" ")
    assert client.get(url).status_code == 409


def test_closing_the_app_loses_no_try_and_repeats_none(tmp_path, faults):  # noqa: F811
    faults(**{"train_candidate_3_1@3": "hang"})
    with local_client(tmp_path / "data", 0.005, H) as app:
        key = begin(app, tries=2)

        def training(t):
            tries = t["research"]["tries"]
            if len(tries) < 2:
                return False
            jobs = find(app, tries[1]["task"])["research"]["jobs"]
            return any((j["progress"] or {}).get("step") == 50 for j in jobs)

        until(app, key, training)
        before = find(app, key)["research"]["tries"]
    with local_client(tmp_path / "data", 0.005, H) as app:
        t = until(app, key, seconds=90)
        assert t["state"] == "COMPLETED", t["gate"]
        r = t["research"]
        assert [x["task"] for x in r["tries"]] == [x["task"] for x in before]
        assert r["conclusion"] == "confirmed"
        tasks = app.get("/api/state").json()["tasks"]
        assert len(tasks) == 4, "The campaign, two tries and one repeat"


# Every other case, with finished studies put in place by hand.


@pytest.fixture
def e(tmp_path, monkeypatch):
    monkeypatch.setattr(world_study, "available", lambda: True)
    made = Engine(Store(tmp_path / "data"))
    yield made
    made.s.db.close()


def measured(outcome="Improved", differences=(2.0, 2.1, 1.9), low=1.0, test=None):
    """What one study measured. Only the values that a campaign reads are realistic."""
    both = {"label": "A", "words": "one"}, {"label": "B", "words": "other"}
    return {
        "models": dict(zip(("candidate", "baseline"), both, strict=True)),
        "compare": "actions",
        "horizon": 10,
        "outcome": outcome,
        "differences": list(differences),
        "delta": round(sum(differences) / 3, 3),
        "interval": [low, 4.0],
        "synthetic": True,
    } | ({"test": test} if test else {})


TIED = measured("Tied", (1.0, -1.0, 0.2), -0.5)


def start(e, **options):
    request = campaign.Request.model_validate({"data": "practice", "seed": 0} | options)
    return campaign.create(e, request)


def end(e, c, v=None, state="WAITING_FOR_HUMAN"):
    """Finish a study with these measurements, or without a result."""
    if v:
        c["research"].update(verified=v, phase="Complete")
    c["gate"] = "" if v else "A saved file changed."
    e.move(c, "COMPLETED" if v else state)


def play(e, t, *results):
    """Let the campaign run through these results. Returns the studies it started."""
    made = []
    for v in results:
        campaign.dispatch(e)
        c = campaign.open_study(e, t)
        assert c, (t["state"], t["gate"], t.get("error"))
        made.append(c)
        end(e, c, v)
    campaign.dispatch(e)
    return made


def better(low, **more):
    return measured(low=low, **more)


@pytest.mark.parametrize(
    "results,conclusion,words",
    [
        ([TIED, TIED], "nothing found", "None of 2 tries looked better"),
        ([None, None], "no result", "None of the 2 tries gave a result"),
        ([better(1), None, None], "repeat unfinished", "gave no result. A saved file"),
        ([better(1), TIED, TIED], "repeat failed", "did not bear that out"),
        (
            [better(1), TIED, better(1, test=TIED)],
            "test failed",
            "but the test recordings did not",
        ),
        (
            [better(1), TIED] + [better(1, differences=(0.1, 0.1, 6), test=better(1))],
            "training luck",
            "differ too much to rule out luck",
        ),
        ([better(1), None, better(1, test=better(1))], "confirmed", "in try 1 of 2"),
    ],
)
def test_every_way_a_campaign_can_end(e, results, conclusion, words):
    t = start(e, tries=2)
    play(e, t, *results)
    r = t["research"]
    assert t["state"] == "COMPLETED", t.get("error")
    assert r["conclusion"] == conclusion and words in r["finding"]
    assert r["finding"].startswith("Confirmed. ") == (conclusion == "confirmed")
    assert r["finding"] in t["report"] and t["report"].count("| Try |") == 1


def test_a_repeat_that_fails_while_the_test_set_is_scored_is_not_confirmed(e):
    t = start(e, tries=1)
    (again,) = play(e, t, better(1))[1:] or [campaign.open_study(e, t)]
    # It held, the test recordings were opened, and then one of those jobs failed.
    again["research"].update(verified=better(1), phase="Run")
    end(e, again)
    campaign.dispatch(e)
    assert t["research"]["conclusion"] == "test unfinished"
    assert "scoring the test recordings gave no result" in t["research"]["finding"]


def test_the_safest_try_is_repeated_and_not_the_largest_lead(e):
    t = start(e, tries=4)
    big = measured(differences=(9.0, 9.0, 9.0), low=0.2)
    made = play(e, t, big, better(0.9), better(0.9), TIED)
    again = campaign.open_study(e, t)
    assert campaign.part(again) == {"id": t["id"], "role": "repeat", "number": 2}
    assert [c["research"]["config"]["seeds"][0] for c in made] == [0, 3, 6, 9]
    assert again["research"]["config"]["seeds"] == [12, 13, 14]


def test_ideas_take_turns_and_the_repeat_keeps_every_setting(e):
    ideas = [
        {"compare": "history", "candidate": 5, "history": 2},
        {"compare": "encoder", "candidate": "blurred", "updates": 200},
    ]
    t = start(e, ideas=ideas, tries=3)
    made = play(e, t, TIED, better(1), TIED)
    compared = [c["research"]["config"]["compare"] for c in made]
    assert compared == ["history", "encoder", "history"]
    again = campaign.open_study(e, t)["research"]
    tried = made[1]["research"]
    names = ("compare", "candidate", *world_study.SHARED)
    assert {k: again["config"][k] for k in names} == {
        k: tried["config"][k] for k in names
    }
    # Neither agent can change a repeat, not even by shortening the training.
    assert again["choices"] == {} and again["config"]["open"] == []
    assert tried["config"]["open"] == [] and list(tried["choices"]) == ["updates"]


def test_every_try_counts_and_none_is_replaced(e):
    t = start(e, tries=4)
    play(e, t, TIED, None)
    c = campaign.open_study(e, t)
    e.control(c, "cancel")
    play(e, t, better(1))
    r = t["research"]
    assert [x["status"] for x in r["tries"]] == [
        "not better",
        "no result",
        "no result",
        "looks better",
    ]
    assert r["tries"][1]["note"] == "A saved file changed."
    assert r["tries"][2]["note"] == "It was stopped."
    assert campaign.part(campaign.open_study(e, t))["role"] == "repeat"


def test_three_tries_in_a_row_without_a_result_stop_and_ask(e):
    t = start(e, tries=7)
    play(e, t, TIED, None, None, None)
    assert t["state"] == "PAUSED" and "Three tries in a row" in t["gate"]
    campaign.dispatch(e)
    assert not campaign.open_study(e, t)
    e.control(t, "resume")
    # The count starts again, so one more failure is not enough.
    play(e, t, None, None)
    assert t["state"] == "RUNNING"
    assert campaign.part(campaign.open_study(e, t))["number"] == 7


def test_the_last_tries_may_fail_without_a_question(e):
    t = start(e, tries=3)
    play(e, t, None, None, None)
    assert t["state"] == "COMPLETED"
    assert t["research"]["conclusion"] == "no result"


def test_a_campaign_pauses_resumes_and_stops_with_its_study(e):
    t = start(e, tries=2)
    campaign.dispatch(e)
    c = campaign.open_study(e, t)
    e.control(t, "pause")
    assert (t["state"], c["state"]) == ("PAUSED", "PAUSED")
    campaign.dispatch(e)
    e.control(t, "resume")
    assert (t["state"], c["state"]) == ("RUNNING", "PLANNING")
    # The other way round: a study that pauses takes its campaign along, with the reason.
    c["resume"] = c["state"]
    c["gate"] = "The GPU stayed too hot."
    e.move(c, "PAUSED")
    campaign.dispatch(e)
    assert t["state"] == "PAUSED" and t["gate"] == c["gate"]
    e.control(c, "resume")
    campaign.dispatch(e)
    assert t["state"] == "RUNNING" and not t["gate"]
    # A study that is still stopping keeps the campaign paused, and cannot be resumed yet.
    c.update(active=True)
    e.control(t, "pause")
    campaign.dispatch(e)
    assert t["state"] == "PAUSED" and c["pause"]
    with pytest.raises(ValueError, match="still stopping"):
        e.control(t, "resume")
    e.control(t, "cancel")
    assert (t["state"], c["state"]) == ("CANCELLED", "CANCELLED")
    campaign.dispatch(e)
    assert not campaign.open_study(e, t) and len(e.s.tasks) == 2
    for command in ("retry", "override", "approve"):
        with pytest.raises(ValueError):
            e.control(t, command)


def test_a_crash_between_permission_and_repeat_uses_the_same_permission(e, monkeypatch):
    t = start(e, tries=1)
    campaign.dispatch(e)
    end(e, campaign.open_study(e, t), better(1))

    def crash(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(world_study, "queue", crash)
        with pytest.raises(KeyboardInterrupt):
            campaign.dispatch(e)
    e.s.db.commit()
    line = openings.get(e.s, t["id"], "repeat")
    assert line["task"] not in e.s.tasks
    campaign.dispatch(e)
    assert campaign.open_study(e, t)["id"] == line["task"]


def test_a_broken_campaign_does_not_stop_the_scheduler(e, monkeypatch):
    t = start(e, tries=1)
    monkeypatch.setattr(campaign, "studies", lambda *_: 1 / 0)
    campaign.dispatch(e)
    assert t["state"] == "FAILED" and t["error"] == "ZeroDivisionError"


def test_rules_that_changed_during_a_campaign_end_it(e, monkeypatch):
    t = start(e, tries=1)
    campaign.dispatch(e)
    monkeypatch.setattr(campaign, "source", lambda: "0" * 64)
    end(e, campaign.open_study(e, t), better(1))
    campaign.dispatch(e)
    assert t["state"] == "WAITING_FOR_HUMAN" and "rules changed" in t["gate"]
    assert not openings.get(e.s, t["id"], "repeat")


# The GPU limit covers the whole campaign.


@pytest.fixture
def real(monkeypatch):
    """Recordings on the GPU that have a second set. Today only practice data does."""
    about = DATASETS["table_center"]
    kept = replace(about, label="Second set", kept=True)
    monkeypatch.setitem(DATASETS, "table_kept", kept)
    monkeypatch.setitem(DATASETS, "table_center", replace(about, repeat="table_kept"))
    return {"data": "table_center", "allow_gpu": True}


def test_the_repeat_has_its_time_set_aside(e, real, monkeypatch):
    plan = campaign.preview(e, campaign.Request(**real, tries=5))
    config = {"data": "table_center", "gpu_minutes": plan["least"]}
    config |= {"ideas": [campaign.settings_of({"research": {"config": config}})]}
    config |= {"repeat_data": "table_kept", "study": None}
    one = campaign.minutes(config["ideas"][0], "table_center")
    aside = campaign.reserve(config)
    assert plan["least"] == one + aside and one < aside < 2 * one
    assert plan["minutes"] < plan["suggested"] <= 2880
    # Practice uses no GPU, and still says how long it takes.
    practice = campaign.preview(e, campaign.Request(data="practice", tries=5))
    assert practice["minutes"] > 10 and practice["least"] == practice["suggested"] == 0
    with pytest.raises(ValueError, match=f"at least {plan['least']} minutes"):
        start(e, **real, tries=5, gpu_minutes=plan["least"] - 1)
    with pytest.raises(ValueError, match="Approve the GPU time"):
        start(e, **real | {"allow_gpu": False}, gpu_minutes=plan["least"])
    # Room for two tries and the repeat. Each study uses what it was estimated to need.
    limit = 2 * one + aside
    t = start(e, **real, tries=5, gpu_minutes=limit)
    monkeypatch.setattr(
        campaign, "spent", lambda e, t: one * len(t["research"]["tries"])
    )
    made = play(e, t, better(1), TIED)
    again = campaign.open_study(e, t)
    r = t["research"]
    assert campaign.part(again)["role"] == "repeat" and len(r["tries"]) == 2
    assert "left no room for another try" in r["ended"]
    given = [c["research"]["config"]["gpu_minutes"] for c in (*made, again)]
    assert given == [2 * one, one, aside]
    end(e, again, better(1, test=better(1)) | {"synthetic": False})
    campaign.dispatch(e)
    assert r["conclusion"] == "confirmed" and "2 of 5 planned" in t["report"]
    # Only the campaign speaks for its studies in the shared memory.
    notes = e.s.all("memory")
    assert len(notes) == 1 and r["finding"] in notes[0]["text"]


def test_more_time_for_a_study_is_more_time_for_its_campaign(e, real, monkeypatch):
    least = campaign.preview(e, campaign.Request(**real, tries=1))["least"]
    t = start(e, **real, tries=2, gpu_minutes=least)
    campaign.dispatch(e)
    c = campaign.open_study(e, t)
    monkeypatch.setattr(campaign, "spent", lambda *_: 0)
    before = campaign.left(e, t)
    c["research"]["granted"] += 50 * 60
    assert campaign.left(e, t) == before + 50


# Nothing else can use the kept recordings or open the test set.


def test_no_request_can_name_the_kept_recordings(client):  # noqa: F811
    kept = {k for k, d in DATASETS.items() if d.kept}
    assert kept == {"practice_kept", "practice_random_kept"}
    shown = client.get("/api/world-model/studies").json()["options"]
    assert not kept & {o["id"] for o in shown}
    assert {o["id"] for o in shown if o["repeat"]} == {"practice", "practice_random"}
    for name in kept:
        study_ = {"data": name}
        grant = {"grant_id": "kept-data-1", "protocol": "world_study", "study": study_}
        plan = grant | {"protocol": "world_campaign", "campaign": study_}
        plan.pop("study")
        for url, body in (
            ("/api/world-model/studies", study_),
            ("/api/world-model/studies/preview", study_),
            (URL, study_),
            (URL + "/preview", study_),
            ("/api/gateway/studies", grant),
            ("/api/gateway/studies", plan),
        ):
            assert client.post(url, json=body).status_code == 422
    assert not client.get("/api/state").json()["tasks"]


@pytest.mark.parametrize("changes", [{"data": "practice_kept"}, {"updates": 100}])
def test_no_agent_can_change_a_repeat(e, monkeypatch, changes):
    import asyncio

    t = start(e, tries=1, ideas=[{"updates": 200}])
    play(e, t, better(1))
    again = campaign.open_study(e, t)
    proposing(monkeypatch, changes)
    asyncio.run(e.tick(again))
    assert again["state"] == "WAITING_FOR_HUMAN"
    assert "outside your limits" in again["gate"] and again["research"]["jobs"] == []


def test_a_study_cannot_give_itself_permission(e):
    idea = world_study.Idea()
    kept = idea.settings("practice_kept", [0, 1, 2], 0)
    for claim in (None, {"id": "0" * 12, "role": "try", "number": 1}):
        with pytest.raises(ValueError, match="kept for the repeat"):
            world_study.queue(e, kept, claim)
    # A study that only says it is a repeat can be saved, and then none of its jobs start.
    t = start(e, tries=1)
    forged = world_study.queue(e, kept, {"id": t["id"], "role": "repeat", "number": 1})
    forged["research"]["code"] = "0" * 64
    first = {"stage": "check", "checkpoint": None}
    with pytest.raises(ValueError, match="not opened"):
        world_study.start(e, forged, first, "check-1.json")
    # The same for the test recordings, also for a study on the usual recordings.
    usual = world_study.queue(e, idea.settings("practice", [0, 1, 2], 0))
    usual["research"]["code"] = "0" * 64
    assert world_study.start(e, usual, first, "check-1.json")[1]["opening"] is None
    for job in (
        first | {"stage": "unseal"},
        first | {"stage": "forecast", "part": "test"},
    ):
        with pytest.raises(ValueError, match="not opened"):
            world_study.start(e, usual, job, "job-1.json")


def test_only_a_repeat_that_held_opens_the_test_recordings(e):
    t = start(e, tries=1)
    (tried,) = play(e, t, better(1))
    again = campaign.open_study(e, t)
    assert world_study.more(e, tried, better(1)) == []
    assert world_study.more(e, again, TIED) == []
    assert not openings.get(e.s, t["id"], "test")
    jobs = world_study.more(e, again, better(1))
    assert jobs[0]["stage"] == "unseal"
    assert openings.permit(e.s, again, "test")["task"] == again["id"]
    # The jobs are not in the record here, as after a crash. A second opening is still refused.
    with pytest.raises(ValueError, match="cannot take that step again"):
        world_study.more(e, again, better(1))


def test_the_table_allows_each_step_once_and_never_forgets(e):
    def write(step, data="kept", task="t", how="INSERT"):
        with e.s.db:
            sql = f"{how} INTO openings VALUES('c',?,?,?,1)"
            e.s.db.execute(sql, (step, data, task))

    for refused in (
        ("test",),  # no repeat yet
        ("peek",),
    ):
        with pytest.raises(sqlite3.IntegrityError):
            write(*refused)
    write("repeat")
    for step, more in (
        ("repeat", {"task": "u"}),
        ("repeat", {"task": "u", "how": "INSERT OR REPLACE"}),
        ("test", {"task": "u"}),
        ("test", {"data": "other"}),
    ):
        with pytest.raises(sqlite3.IntegrityError):
            write(step, **more)
    write("test")
    for sql in (
        "INSERT OR REPLACE INTO openings VALUES('c','test','kept','t',2)",
        "UPDATE openings SET task='u'",
        "DELETE FROM openings",
    ):
        with pytest.raises(sqlite3.IntegrityError), e.s.db:
            e.s.db.execute(sql)
    assert e.s.db.execute("SELECT count(*) FROM openings").fetchone() == (2,)


# One study that is already finished can be repeated too.


def test_a_finished_study_can_be_repeated_once(e):
    def single(v):
        c = world_study.create(e, world_study.Request(data="practice"))
        end(e, c, v)
        return c

    good, poor = single(better(1)), single(TIED)
    for key, text in (
        ("0" * 12, "Choose a finished study"),
        (poor["id"], "did not look better"),
    ):
        with pytest.raises(ValueError, match=text):
            campaign.create(e, campaign.Request(study=key))
    for extra in ({"tries": 2}, {"data": "practice"}, {"ideas": [{}]}):
        with pytest.raises(ValueError, match="already fixes"):
            campaign.Request(study=good["id"], **extra)
    with pytest.raises(ValueError, match="other seeds"):
        campaign.create(e, campaign.Request(study=good["id"], seed=2))
    t = campaign.create(e, campaign.Request(study=good["id"]))
    (again,) = play(e, t, better(1, test=better(1)))
    assert campaign.part(again)["role"] == "repeat"
    assert again["research"]["config"]["seeds"] == [3, 4, 5]
    r = t["research"]
    assert r["conclusion"] == "confirmed" and "in the only try" in r["finding"]
    assert [x["task"] for x in r["tries"]] == [good["id"]]
    assert "1 other finished studies" in t["report"]
    with pytest.raises(ValueError, match="already repeated"):
        campaign.create(e, campaign.Request(study=good["id"]))
    with pytest.raises(ValueError, match="not part of a campaign"):
        campaign.create(e, campaign.Request(study=again["id"]))


def test_running_a_lucky_try_again_earns_no_second_repeat(e):
    """The same settings and seed give the same model, so a copy is no new evidence."""
    t = start(e, tries=2, ideas=[{}, {"compare": "history", "candidate": 5}])
    play(e, t, TIED, better(1), TIED)
    assert t["research"]["conclusion"] == "repeat failed"

    def copy(seeds, **idea):
        idea = idea or {"compare": "history", "candidate": 5}
        c = world_study.create(
            e, world_study.Request(data="practice", seeds=seeds, **idea)
        )
        end(e, c, better(1))
        return campaign.Request(study=c["id"])

    for seeds in ([3, 4, 5], [5, 30, 31]):
        with pytest.raises(ValueError, match="shares its settings and a seed"):
            campaign.preview(e, copy(seeds))
    # Other settings or only new seeds make it another try.
    campaign.preview(e, copy([3, 4, 5], compare="history", candidate=4))
    campaign.preview(e, copy([32, 33, 34]))
    # A search cannot run into it either.
    idea = {"ideas": [{"compare": "history", "candidate": 5}], "tries": 2}
    for seed, number in ((3, 1), (0, 2)):
        with pytest.raises(ValueError, match=f"Try {number} shares its settings"):
            start(e, seed=seed, **idea)
    start(e, seed=6, **idea)


def test_a_cancelled_repeat_counts_as_used(e):
    c = world_study.create(e, world_study.Request(data="practice"))
    end(e, c, better(1))
    t = campaign.create(e, campaign.Request(study=c["id"]))
    e.control(t, "cancel")
    # Nothing was repeated yet, so the study may still be.
    t = campaign.create(e, campaign.Request(study=c["id"]))
    campaign.dispatch(e)
    e.control(t, "cancel")
    with pytest.raises(ValueError, match="already repeated"):
        campaign.create(e, campaign.Request(study=c["id"]))


def test_what_cannot_work_is_refused_before_anything_runs(e, real):
    for body, text in (
        ({"ideas": [{}, {"compare": "actions"}]}, "same idea twice"),
        ({"ideas": [{"history": 9}]}, "from 1 to 5"),
        ({"gpu_minutes": 30}, "does not use the GPU"),
        ({"seed": 9990, "tries": 4}, "lower first seed"),
    ):
        with pytest.raises(ValueError, match=text):
            start(e, **body)
    with pytest.raises(ValueError, match="GPU limit of at least"):
        start(e, **real)
    for body in ({"tries": 21}, {"tries": 0}, {"ideas": []}, {"other": 1}):
        with pytest.raises(ValueError):
            start(e, **body)
    assert not e.s.tasks
    # Real recordings have no second set yet.
    DATASETS["table_center"] = replace(DATASETS["table_center"], repeat="")
    with pytest.raises(ValueError, match="no second set"):
        start(e, **real, gpu_minutes=2000)


def test_one_study_or_campaign_at_a_time(e):
    t = start(e, tries=1)
    with pytest.raises(ValueError, match="A campaign is already open"):
        world_study.create(e, world_study.Request(data="practice"))
    with pytest.raises(ValueError, match="A campaign is already open"):
        start(e)
    e.control(t, "cancel")
    world_study.create(e, world_study.Request(data="practice"))
    with pytest.raises(ValueError, match="A study is already open"):
        start(e)


def test_seeds_start_where_earlier_studies_stopped(e):
    assert campaign.preview(e, campaign.Request(data="practice"))["seeds"][0][0] == 0
    c = world_study.create(e, world_study.Request(data="practice", seeds=[4, 9, 7]))
    end(e, c, TIED)
    plan = campaign.preview(e, campaign.Request(data="practice", tries=2))
    assert plan["seeds"] == [[10, 11, 12], [13, 14, 15]]
    assert plan["repeat_seeds"] == [16, 17, 18] and plan["earlier"] == 0
    assert campaign.preview(e, campaign.Request(data="practice_random"))["seeds"][
        0
    ] == [
        0,
        1,
        2,
    ]
    assert len(e.s.tasks) == 1, "A preview starts nothing"


def test_rules():
    tries = {1: TIED, 2: better(0.5), 3: better(0.9), 4: better(0.9), 5: TIED}
    assert rules.best(tries) == 3 and rules.best({1: TIED}) is None
    one, two = ({"differences": d} for d in ([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]))
    assert rules.training_range(one, two) == [2.0, 2.0]
    low, high = rules.training_range(one, one)
    assert low == pytest.approx(2 - 4.303 / 3**0.5, abs=1e-3)
    assert high == pytest.approx(2 + 4.303 / 3**0.5, abs=1e-3)


def test_one_study_never_calls_itself_confirmed():
    v = measured() | {"recordings": 8, "reader_mm": {"candidate": 1, "baseline": 1}}
    for role in (None, "try"):
        assert world_review.finding(v, role).endswith("so it is not confirmed.")
    assert "confirmed" not in world_review.finding(v | TIED | {"recordings": 8})
    both = v | {"test": v}
    text = world_review.finding(both, "repeat")
    assert text.startswith("Repeat with new seeds") and "8 test recordings" in text
    assert "confirmed" not in text


def test_old_campaigns_keep_the_rules_they_had(e, monkeypatch):
    t = start(e, tries=1)
    play(e, t, TIED)
    (tried,) = campaign.own(e, t)
    monkeypatch.setattr(world_study, "bundle_files", lambda *_: {"report.md": b""})
    assert b"def conclude" in campaign.bundle_files(e, t)["rules.py"]
    with monkeypatch.context() as patch:
        # A later version of the app, with other rules.
        patch.setattr(campaign, "source", lambda: "0" * 64)
        patch.setattr(rules, "conclude", lambda *_: "confirmed")
        campaign.bundle_files(e, t)
    # With the same rules, the answer has to follow from the studies.
    tried["research"]["verified"] = better(1)
    with pytest.raises(ValueError, match="does not follow"):
        campaign.bundle_files(e, t)
    tried["research"]["verified"] = TIED
    (e.s.folder(t) / "rules.py").write_text("")
    with pytest.raises(ValueError, match="rules of this campaign changed"):
        campaign.bundle_files(e, t)


# From the command line, and through the grant of an outside assistant.


def sent(e, command):
    """Run one command against this engine instead of a running app."""
    import asyncio

    async def request(method, path, body=None):
        assert (method, path) == ("POST", URL)
        return campaign.create(e, campaign.Request.model_validate(body))

    args = cli.parser().parse_args(command.split())
    return asyncio.run(cli.dispatch(args, request))


def test_campaigns_start_from_the_command_line(e):
    run = "research run --protocol world_campaign"
    for wrong in (
        "",
        "--data practice --seeds 1 2 3",
        "--data practice --allow-gpu",
        "--data practice --confirm 0123456789ab",
        "--confirm nonsense",
        "--data practice --panel",
    ):
        with pytest.raises(ValueError):
            sent(e, f"{run} {wrong}")
    for other in ("world_study --data practice --tries 2", "grid --tries 2"):
        with pytest.raises(ValueError):
            sent(e, f"research run --protocol {other}")
    with pytest.raises(SystemExit):
        sent(e, f"{run} --data practice_kept")
    made = sent(
        e, f"{run} --data practice --tries 4 --seed 5 --compare history --candidate 5"
    )
    shown = made["campaign"]
    assert made["protocol"] == "world_campaign" and shown["tries"] == 4
    assert shown["ideas"][0]["models"] == ["5 past frames", "3 past frames"]
    t = e.s.tasks[made["id"]]
    assert t["research"]["config"]["seeds"][3] == [14, 15, 16]
    play(e, t, better(1), TIED, TIED, TIED)
    e.control(t, "cancel")
    single = world_study.create(e, world_study.Request(data="practice"))
    end(e, single, better(1))
    made = sent(e, f"{run} --confirm {single['id']}")
    assert e.s.tasks[made["id"]]["research"]["config"]["study"] == single["id"]


@pytest.mark.parametrize(
    "options,words",
    [
        ("--data practice --tries 2 --compare history --candidate 5", "Makes 2 tries"),
        ("--data practice_random", "Makes 3 tries"),
        ("--confirm 0123456789ab", "Repeats finished study 0123456789ab once"),
    ],
)
def test_an_assistant_can_start_a_campaign_but_not_change_it(e, options, words):
    import asyncio

    from mcp import types

    command = "--role engineer --allow-study world_campaign --grant-id campaign-01"
    args = cli.parser().parse_args(f"mcp config {command} {options}".split())
    asyncio.run(cli.dispatch(args, None))
    chosen = cli.world_choice(args, campaign.STUDY)
    grant = gateway.Grant(
        grant_id="campaign-01", protocol="world_campaign", campaign=chosen
    )
    # The command for the assistant carries the operator's choices and nothing else.
    launched = mcp_gateway.launch_config(args, grant)["args"][2:]
    again = cli.parser().parse_args(launched)
    assert cli.world_choice(again, campaign.STUDY) == chosen
    server = mcp_gateway.build_server(None, "engineer", grant)
    listed = asyncio.run(
        server.request_handlers[types.ListToolsRequest](
            types.ListToolsRequest(method="tools/list")
        )
    )
    tool = next(x for x in listed.root.tools if x.name == "run_study")
    assert words in tool.description and not tool.inputSchema.get("properties")
    if "confirm" not in options:
        made = gateway.submit(e, grant)
        assert made["campaign"]["phase"] == "Search"
        with pytest.raises(Exception, match="already open"):
            gateway.submit(e, grant.model_copy(update={"grant_id": "campaign-02"}))
        e.control(e.s.tasks[made["id"]], "cancel")
        with pytest.raises(Exception, match="Grant already used"):
            gateway.submit(e, grant)
    for bad in ({"campaign": None}, {"study": {"data": "practice"}}):
        with pytest.raises(ValueError):
            gateway.Grant.model_validate(grant.model_dump() | bad)


def test_finished_states_are_the_ones_the_app_knows():
    assert campaign.CLOSED < STOP and study.RESUMES == 3
