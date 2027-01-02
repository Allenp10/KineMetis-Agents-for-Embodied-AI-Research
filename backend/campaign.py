"""A campaign: several tries at finding something better, and one repeat of the best of them.

Anyone who tries often enough finds something that looks better by luck. So the number of tries is
fixed before the first one, every try stays on the list, and the best one has to hold again with
new seeds on recordings that no search may use. Only then are the test recordings of that set
opened, once. The controller applies the rules in `rules.py`. No agent takes part in that.

Every try and the repeat is an ordinary study that carries the ID of its campaign. What a campaign
has done is read from those studies, so a restart cannot lose one or run one twice. They run one
at a time. A campaign pauses, resumes and stops together with its open study.
"""

import json
import math
from pathlib import Path

from pydantic import Field, model_validator

from worldmodel.datasets import DATASETS

from . import lifecycle, memory, openings, research, rules, world_review, world_study
from .lifecycle import STOP
from .messages import Objective, Strict
from .store import clean, uid
from .verification import digest

STUDY = world_study.CAMPAIGN
CLOSED = world_study.CLOSED
MARGIN = 4 / 3  # A hot GPU needs longer breaks than the estimates assume.
LONGEST = 720  # GPU minutes for one study
STREAK = 3  # tries in a row without a result before the operator is asked
RULES = [
    "A try is a full study with its own three seeds. It looks better only if the new version has the lower error in all three training runs and the 95% range of its lead over the recordings is above zero.",
    "The number of tries is fixed before the first one. Every try counts, also if it fails or is stopped.",
    "The best try is repeated once, with the same settings, three new seeds and recordings that no search may use. It has to look better again.",
    "Only then are the test recordings of that set opened, once. The same models have to look better on those too.",
    "The lead over both sets of recordings must also stay above zero in the 95% range across the three training runs.",
    "Anything less is not confirmed, and there is no second repeat.",
]


class Request(Strict):
    """Everything the operator fixes before the first try. Nothing can be changed after that."""

    data: world_study.Data = "table_center"
    ideas: list[world_study.Idea] = Field(
        default_factory=lambda: [world_study.Idea()], min_length=1, max_length=6
    )
    tries: int = Field(default=3, ge=1, le=20)  # in total, taking the ideas in turn
    # A finished study that looked better. It counts as the only try, and only the repeat runs.
    study: str | None = Field(default=None, pattern=r"^[0-9a-f]{12}$")
    seed: int | None = Field(default=None, ge=0, le=9999)  # the first one
    gpu_minutes: int = Field(default=0, ge=0, le=2880)
    allow_gpu: bool = False

    @model_validator(mode="after")
    def one_kind(self):
        if self.study and self.model_fields_set & {"data", "ideas", "tries"}:
            raise ValueError("A finished study already fixes the data and the idea.")
        return self


def belongs(t):
    return (t.get("research") or {}).get("study") == STUDY


def part(t):
    """What a study is in its campaign, or an empty dictionary."""
    return (t.get("research") or {}).get("campaign") or {}


def studies(e, t):
    """The tries by number, and the repeat if there is one."""
    config, mine = t["research"]["config"], own(e, t)
    tries = {part(c)["number"]: c for c in mine if part(c)["role"] == "try"}
    if config["study"]:
        tries[1] = e.s.tasks[config["study"]]
    again = [c for c in mine if part(c)["role"] == "repeat"]
    return dict(sorted(tries.items())), again[0] if again else None


def open_study(e, t):
    """The study that is running or paused now."""
    return next((c for c in own(e, t) if c["state"] not in CLOSED), None)


def settings_of(t):
    """The idea that a finished study tested. The first studies only compared actions."""
    config = t["research"]["config"]
    known = {"compare": "actions", "candidate": None}
    known |= world_study.usual(config["data"])
    return {k: config.get(k, v) for k, v in known.items()}


def finished(e, key):
    """A study that may be repeated. Raises ValueError with the reason if it may not."""
    t = e.s.tasks.get(key, {})
    r = t.get("research") or {}
    if r.get("study") != world_study.STUDY or part(t) or t["state"] != "COMPLETED":
        raise ValueError("Choose a finished study that is not part of a campaign.")
    if not rules.looks_better(r["verified"]):
        raise ValueError(
            "The new version did not look better in that study, so there is nothing to repeat."
        )
    return t


def repeated(e, data, idea, seeds):
    """Whether a try with these settings and any of these seeds already had its repeat.

    The same settings and seed always give the same model. So running a lucky try again and
    repeating the copy would give the same luck a second chance.
    """
    for t in e.s.tasks.values():
        if not belongs(t) or t["research"]["config"]["data"] != data:
            continue
        if again := studies(e, t)[1]:
            config, i = t["research"]["config"], part(again)["number"] - 1
            same = config["ideas"][i % len(config["ideas"])] == idea
            if same and set(config["seeds"][i]) & set(seeds):
                return True
    return False


def unused(e, data):
    """The first seed above every seed that was used on these recordings."""
    used = [-1]
    for t in e.s.tasks.values():
        r = t.get("research") or {}
        if r.get("study") == world_study.STUDY and r["config"]["data"] == data:
            used += r["config"]["seeds"]
    return max(used) + 1


def minutes(idea, data, test=False):
    """GPU minutes to allow for one study of this idea."""
    config = idea | {"data": data, "seeds": [0, 1, 2]}
    return math.ceil(MARGIN * world_study.need(config, test))


def ideas_of(request):
    """Every setting of each idea in a request. Raises ValueError if one cannot work."""
    limit = LONGEST if DATASETS[request.data].device == "cuda" else 0
    names = ("compare", "candidate", *world_study.SHARED)
    made = [idea.settings(request.data, [0, 1, 2], limit) for idea in request.ideas]
    made = [{k: getattr(idea, k) for k in names} for idea in made]
    if any(made.count(idea) > 1 for idea in made):
        raise ValueError("You listed the same idea twice.")
    return made


def told(request):
    """One sentence for an outside assistant, which can start this but not change it."""
    if request.study:
        return f"Repeats finished study {request.study} once on recordings that no search used."
    config = {"data": request.data, "ideas": ideas_of(request)}
    return f"{question(config)} Makes {request.tries} tries, then repeats the best one on recordings that no search used."


def fixed(e, request):
    """Everything that is decided before the first try. Raises ValueError if it cannot work."""
    earlier = finished(e, request.study) if request.study else None
    data = earlier["research"]["config"]["data"] if earlier else request.data
    about = DATASETS[data]
    if not about.repeat:
        raise ValueError(
            "There is no second set of these recordings yet, so nothing could be confirmed."
        )
    limit = LONGEST if about.device == "cuda" else 0
    start = unused(e, data) if request.seed is None else request.seed
    if earlier:
        tries, seeds = 1, [earlier["research"]["config"]["seeds"]]
        ideas, new = [settings_of(earlier)], range(start, start + 3)
    else:
        tries = request.tries
        seeds = [[start + 3 * i + k for k in range(3)] for i in range(tries)]
        ideas, new = ideas_of(request), range(start + 3 * tries, start + 3 * tries + 3)
    if new[-1] > 9999:
        raise ValueError("Choose a lower first seed.")
    if set(new) & set(seeds[0]):
        raise ValueError("The repeat needs other seeds than the study.")
    for i, three in enumerate(seeds):
        if repeated(e, data, ideas[i % len(ideas)], three):
            if earlier:
                raise ValueError(
                    "That study was already repeated, or one that shares its settings and a seed. A second repeat would give luck a second chance."
                )
            raise ValueError(
                f"Try {i + 1} shares its settings and a seed with a try that was already repeated. Choose a higher first seed."
            )
    for idea in ideas:
        # The same settings must be possible on the kept recordings.
        world_study.Idea.model_validate(idea).settings(about.repeat, list(new), limit)
    return dict(
        data=data,
        repeat_data=about.repeat,
        ideas=ideas,
        tries=tries,
        seeds=seeds,
        repeat_seeds=list(new),
        study=request.study,
        gpu_minutes=request.gpu_minutes,
    )


def reserve(config):
    """GPU minutes set aside for the repeat and the test recordings."""
    return max(minutes(idea, config["repeat_data"], True) for idea in config["ideas"])


def least(config):
    """The smallest GPU limit that allows one try and its repeat."""
    first = 0 if config["study"] else minutes(config["ideas"][0], config["data"])
    return first + reserve(config)


def words(config):
    """Labels for the page: both versions of each idea, and what they share."""
    return [
        world_study.about(idea | {"data": config["data"]}) for idea in config["ideas"]
    ]


def question(config):
    ideas = words(config)
    start = "Practice. " if DATASETS[config["data"]].synthetic else ""
    if len(ideas) > 1:
        return f"{start}Does any of {len(ideas)} ideas help a world model predict the bowl?"
    asked = world_review.question(config["ideas"][0]["compare"], *ideas[0]["models"])
    return f"{start}{asked}"


def preview(e, request):
    """What a request would run, before anything starts. Raises ValueError if it cannot."""
    config = fixed(e, request)
    data, kept = config["data"], config["repeat_data"]
    gpu = DATASETS[data].device == "cuda"
    turns = [config["ideas"][i % len(config["ideas"])] for i in range(config["tries"])]
    search = [] if config["study"] else turns

    def total(time):
        again = max(time(idea, kept, True) for idea in config["ideas"])
        return sum(time(idea, data, False) for idea in search) + again

    def usual(idea, on, test):
        return world_study.need(idea | {"data": on, "seeds": [0, 1, 2]}, test)

    return dict(
        question=question(config),
        ideas=words(config),
        tries=config["tries"],
        seeds=config["seeds"],
        repeat_seeds=config["repeat_seeds"],
        repeat_data=DATASETS[kept].label,
        earlier=openings.earlier(e.s, kept),
        minutes=total(usual),
        least=least(config) if gpu else 0,
        suggested=min(2880, -(-total(minutes) // 10) * 10) if gpu else 0,
    )


def allowed(e, request):
    """The plan of a campaign that may start now. Raises ValueError with the reason if not."""
    config = fixed(e, request)
    if DATASETS[config["data"]].device != "cuda":
        if config["gpu_minutes"]:
            raise ValueError("Practice data does not use the GPU.")
    elif config["gpu_minutes"] < least(config):
        what = "the repeat" if config["study"] else "one try and its repeat"
        raise ValueError(
            f"Set a GPU limit of at least {least(config)} minutes. That covers {what} on new recordings."
        )
    world_study.ready(e, config["data"], request.allow_gpu)
    return config


def create(e, request):
    """Queue one campaign. Everything after this happens without another command."""
    config = allowed(e, request)
    return e.create(
        Objective(objective=question(config), demo="training", dollars=0),
        research=dict(
            study=STUDY,
            config=config | {"negotiate": False, "configured": False},
            about=words(config),
            method="\n".join(RULES),
            rules=source(),
            team={},
            runs=[],
            tries=[],
            repeat=None,
            conclusion=None,
            phase="Search",
        ),
    )


def source():
    return digest(Path(rules.__file__).read_bytes())


def control(e, t, cmd, msg=""):
    """Pause, resume and cancel also reach the study that is open now."""
    c = open_study(e, t)
    if cmd == "resume" and c and c.get("pause"):
        raise ValueError("The study is still stopping. Try again in a moment.")
    lifecycle.control(e, t, cmd, msg)
    if not c:
        return
    if (
        (cmd == "pause" and c["state"] not in STOP)
        or (cmd == "resume" and c["state"] in ("PAUSED", "BUDGET_EXCEEDED"))
        or cmd == "cancel"
    ):
        lifecycle.control(e, c, cmd)


def dispatch(e):
    """Take every open campaign one step further. Called by the scheduler, never waits."""
    for t in list(e.s.tasks.values()):
        if not belongs(t) or t["state"] in CLOSED:
            continue
        try:
            step(e, t)
        except Exception as problem:
            # One broken campaign must not stop the scheduler.
            t["error"] = type(problem).__name__
            e.s.log(t, "system", "error", t["error"], status="failed")
            e.move(t, "FAILED")


def step(e, t):
    r = t["research"]
    config = r["config"]
    tries, again = studies(e, t)
    note(e, t, tries, again)
    if c := open_study(e, t):
        return follow(e, t, c)
    if t["state"] not in ("PLANNING", "RUNNING"):
        return
    if r["rules"] != source():
        return research.stop(
            e, t, "The rules changed after this campaign began, so it cannot continue."
        )
    if t["state"] == "PLANNING":
        # Keep the rules with the campaign. A later version of the app may have others.
        copy = e.s.folder(t) / "rules.py"
        copy.write_bytes(Path(rules.__file__).read_bytes())
        e.move(t, "RUNNING")
    if again:
        return finish(e, t, tries, again)
    gpu = DATASETS[config["data"]].device == "cuda"
    room = left(e, t)
    if len(tries) < config["tries"]:
        number = len(tries) + 1
        recent = [n for n in list(tries)[-STREAK:] if not result(tries[n])]
        if len(recent) == STREAK and recent[0] > r.get("excused", 0):
            r["excused"] = len(tries)
            return stop(
                e,
                t,
                "Three tries in a row gave no result. Look at why, then resume to go on with the next one.",
            )
        idea = config["ideas"][(number - 1) % len(config["ideas"])]
        share = room - reserve(config)
        if not gpu or share >= minutes(idea, config["data"]):
            return start(e, t, "try", number, idea, config["seeds"][number - 1], share)
        r["ended"] = "The GPU limit left no room for another try."
    best = rules.best({n: v for n, c in tries.items() if (v := result(c))})
    if best is None:
        return finish(e, t, tries, None)
    idea = settings_of(tries[best])
    if gpu and room < world_study.need(
        idea | {"data": config["repeat_data"], "seeds": config["repeat_seeds"]}, True
    ):
        return research.stop(
            e, t, "Too little GPU time is left for the repeat, so nothing is confirmed."
        )
    start(e, t, "repeat", best, idea, config["repeat_seeds"], room)


def own(e, t):
    """Every study that this campaign started."""
    return [c for c in e.s.tasks.values() if part(c).get("id") == t["id"]]


def spent(e, t):
    """GPU minutes that the studies of this campaign have used."""
    return sum(e.meter.summary(c["id"])["gpu_seconds"] or 0 for c in own(e, t)) / 60


def left(e, t):
    """GPU minutes that this campaign may still use."""
    # Resuming a study at its limit is the operator's permission to use more.
    more = sum(
        c["research"]["granted"] / 60 - c["research"]["config"]["gpu_minutes"]
        for c in own(e, t)
    )
    return t["research"]["config"]["gpu_minutes"] + more - spent(e, t)


def start(e, t, role, number, idea, seeds, room):
    """Queue the next study. Its permission to use kept recordings is written down first."""
    config = t["research"]["config"]
    data = config["data"] if role == "try" else config["repeat_data"]
    gpu = DATASETS[data].device == "cuda"
    limit = min(LONGEST, int(room)) if gpu else 0
    settings = world_study.Idea.model_validate(idea).settings(data, seeds, limit)
    key = uid()
    if role == "repeat":
        if line := openings.get(e.s, t["id"], "repeat"):
            # The app stopped between the permission and the study.
            key = line["task"]
        else:
            openings.add(e.s, t["id"], "repeat", data, key)
    campaign = {"id": t["id"], "role": role, "number": number}
    world_study.queue(e, settings, campaign, key)


def follow(e, t, c):
    """Keep the state of a campaign in step with its open study."""
    t["updated"] = c["updated"]
    paused = c["state"] in ("PAUSED", "BUDGET_EXCEEDED")
    if paused:
        t["gate"] = c["gate"]
        if t["state"] != "PAUSED":
            t["resume"] = "RUNNING"
            e.move(t, "PAUSED")
    elif t["state"] != "RUNNING" and not c.get("pause"):
        t["gate"] = ""
        e.move(t, "RUNNING")


def stop(e, t, reason):
    t.update(resume="RUNNING", gate=reason)
    e.move(t, "PAUSED")


def result(c):
    """What a finished study measured, or None if it gave no result."""
    return c["research"]["verified"] if c["state"] == "COMPLETED" else None


def results_of(c):
    """What the repeat measured on its own recordings and on their test recordings."""
    r = c["research"]
    v = r.get("verified")
    if c["state"] == "COMPLETED":
        return v, v.get("test")
    # The repeat held, and then something failed while the test recordings were scored.
    return (v, None) if v and r["phase"] == "Run" else (None, None)


def row(number, c, again=False):
    """One line of the list."""
    v, test = results_of(c) if again else (result(c), None)
    made = dict(
        number=number,
        task=c["id"],
        models=world_study.about(
            settings_of(c) | {"data": c["research"]["config"]["data"]}
        ),
        seeds=c["research"]["config"]["seeds"],
        status="open" if c["state"] not in CLOSED else measured(v),
        note="",
    )
    if c["state"] in CLOSED and c["state"] != "COMPLETED":
        made["note"] = c["gate"] or "It was stopped."
        if c["state"] == "FAILED":
            made["note"] = "It failed."
    for name, found in (("result", v), ("test", test)):
        if found:
            made[name] = dict(
                lead=found["delta"],
                interval=found["interval"],
                wins=sum(d > 0 for d in found["differences"]),
                better=rules.looks_better(found),
                horizon=found["horizon"],
            )
    return made


def measured(v):
    if not v:
        return "no result"
    return "looks better" if rules.looks_better(v) else "not better"


def note(e, t, tries, again):
    """Keep the list in the record of the campaign, and journal every change."""
    r = t["research"]
    rows = [row(n, c) for n, c in tries.items()]
    repeated = row(part(again)["number"], again, True) if again else None
    if rows == r["tries"] and repeated == r["repeat"]:
        return
    old = {x["task"]: x for x in (*r["tries"], r["repeat"] or {"task": ""})}
    changed = [x for x in rows if old.get(x["task"]) != x]
    texts = [
        f"Try {x['number']} of {r['config']['tries']} · {x['status']}" for x in changed
    ]
    if repeated and repeated != r["repeat"]:
        texts.append(f"Repeat of try {repeated['number']} · {repeated['status']}")
    r.update(tries=rows, repeat=repeated, phase="Repeat" if again else "Search")
    e.s.log(t, "system", "campaign", ". ".join(texts))


def finish(e, t, tries, again):
    """Apply the rules to what was measured, and publish the answer."""
    r = t["research"]
    results = {n: v for n, c in tries.items() if (v := result(c))}
    v, test = results_of(again) if again else (None, None)
    r.update(conclusion=rules.conclude(results, v, test), best=rules.best(results))
    if v and test:
        r["training_range"] = rules.training_range(v, test)
    r["finding"] = finding(r, results, v, test)
    t["report"] = report(e, t, results, v, test)
    # Made-up results are labelled and never become shared knowledge.
    if not DATASETS[r["config"]["data"]].synthetic:
        text = f"{t['objective']} {r['finding']}"
        memory.save(e.s, t, text, "shared", t["id"], key=t["id"])
    r["phase"] = "Complete"
    e.move(t, "COMPLETED")


def span(low, high):
    return f"{low:.1f} to {high:.1f} mm"


def lead(v):
    return f"lead {v['delta']:+.1f} mm, 95% range {span(*v['interval'])}"


def finding(r, results, v, test):
    """The answer in a few sentences, written by the controller from the measurements."""
    kind, count = r["conclusion"], len(r["tries"])
    if kind == "no result":
        who = "The only try" if count == 1 else f"None of the {count} tries"
        gave = "gave no result" if count == 1 else "gave a result"
        return f"{who} {gave}, so nothing can be said."
    if kind == "nothing found":
        who = (
            "The only try did not look"
            if count == 1
            else f"None of {count} tries looked"
        )
        return f"Not confirmed. {who} better, so nothing was repeated."
    best = results[r["best"]]
    names = world_review.current(best)["models"]
    first, second = (names[k]["words"] for k in world_review.ARMS)
    where = f"try {r['best']} of {count}" if count > 1 else "the only try"
    looked = f"Not confirmed. In {where}, the model {first} predicted the moving bowl better than the one {second} ({lead(best)})."
    if kind == "repeat unfinished":
        why = r["repeat"]["note"]
        return f"{looked} Its repeat on new recordings gave no result. {why}"
    if kind == "repeat failed":
        return f"{looked} The repeat with new seeds on new recordings did not bear that out ({lead(v)})."
    held = f"{looked} The repeat with new seeds on new recordings agreed ({lead(v)})"
    if kind == "test unfinished":
        why = r["repeat"]["note"]
        return f"{held}, but scoring the test recordings gave no result. {why}"
    if kind == "test failed":
        return f"{held}, but the test recordings did not ({lead(test)})."
    runs = span(*r["training_range"])
    if kind == "training luck":
        return f"{held}, and so did the test recordings ({lead(test)}). But the three training runs differ too much to rule out luck: the 95% range across them is {runs}."
    return (
        f"Confirmed. The model {first} predicts the moving bowl better than the one {second}, {best['horizon']} steps ahead. "
        f"It was ahead in {where} ({lead(best)}), in the repeat with new seeds on new recordings ({lead(v)}) and on the test recordings of that set, opened once ({lead(test)}). "
        f"Across the three training runs, the 95% range is {runs}. Limited to one task and one camera."
    )


def report(e, t, results, v, test):
    r = t["research"]
    config = r["config"]
    tries, again = studies(e, t)
    about = DATASETS[config["data"]]
    mine = [*tries.values(), *([again] if again else [])]
    used = spent(e, t)
    before = sum(
        (o.get("research") or {}).get("study") == world_study.STUDY
        and o["research"]["config"]["data"] == config["data"]
        and o["state"] == "COMPLETED"
        and o["id"] not in {c["id"] for c in mine}
        for o in e.s.tasks.values()
    )
    earlier = openings.earlier(e.s, config["repeat_data"], t["id"])
    lines = [
        "| Try | New version | Usual version | Seeds | Result | Lead | 95% range |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in r["tries"]:
        new, old = x["models"]["models"]
        seeds = ", ".join(str(s) for s in x["seeds"])
        numbers = "– | –"
        if found := x.get("result"):
            low, high = found["interval"]
            numbers = f"{found['lead']:+.2f} mm | {low:.2f} to {high:.2f} mm"
        lines.append(
            f"| {x['number']} | {new} | {old} | {seeds} | {x['status']} | {numbers} |"
        )
    repeated = ["Nothing was repeated, so the kept recordings were not used."]
    if again:
        first = f"Try {r['repeat']['number']} again, unchanged, with seeds {', '.join(str(s) for s in config['repeat_seeds'])} on “{DATASETS[config['repeat_data']].label}”."
        repeated = [first]
        repeated.append(f"Repeat: {measured_words(v)}")
        opened = openings.get(e.s, t["id"], "test")
        repeated.append(
            f"Test recordings, opened once: {measured_words(test)}"
            if opened
            else "The test recordings were not opened."
        )
        if "training_range" in r:
            low, high = r["training_range"]
            repeated.append(
                f"95% range across the three training runs: {low:.2f} to {high:.2f} mm."
            )
    codes = {c["research"].get("code") for c in mine if c["research"].get("code")}
    same = (
        "the same in every study" if len(codes) == 1 else "not the same in every study"
    )
    planned = f"{config['tries']} planned" + (
        f". {r['ended']}" if r.get("ended") else "."
    )
    return clean(
        "\n\n".join(
            [
                "# " + t["objective"],
                *(
                    ["Synthetic test data. Every number is made up."]
                    if about.synthetic
                    else []
                ),
                "The controller ran these studies, applied the rules and wrote this report. No agent took part in the decision.",
                "## Answer",
                r["finding"],
                "## Rules, fixed before the first try",
                "\n".join(f"{i}. {text}" for i, text in enumerate(RULES, 1)),
                "## Tries",
                "\n".join(lines),
                f"{len(r['tries'])} of {planned}",
                "## Repeat on kept recordings",
                *repeated,
                "## What to keep in mind",
                f"{before} other finished studies used the search recordings, and {earlier} earlier campaigns repeated something on the kept ones. The more often recordings are used, the less they prove.",
                "## Evidence",
                "\n".join(
                    f"- {'Repeat' if c is again else 'Try'} {part(c).get('number', 1)}: study {c['id']}, {c['state'].lower().replace('_', ' ')}"
                    for c in mine
                ),
                f"GPU time {used:.0f} minutes. Research code {same}. Rules SHA-256 {r['rules']}",
            ]
        )
    )


def measured_words(v):
    if not v:
        return "no result."
    wins = sum(d > 0 for d in v["differences"])
    return f"{lead(v)}. The new version had the lower error in {wins} of 3 training runs. It {'looks' if rules.looks_better(v) else 'does not look'} better."


def progress(t):
    """Where a campaign is, in fixed words and numbers."""
    r = t["research"]
    config = r["config"]
    return dict(
        phase=r["phase"],
        data=config["data"],
        ideas=r["about"],
        tries_done=sum(x["status"] != "open" for x in r["tries"]),
        tries=config["tries"],
        looked_better=sum(x["status"] == "looks better" for x in r["tries"]),
        studies=[
            x["task"] for x in (*r["tries"], *([r["repeat"]] if r["repeat"] else []))
        ],
        repeat=r["repeat"]["status"] if r["repeat"] else None,
        test_opened=bool((r["repeat"] or {}).get("test")),
        conclusion=r["conclusion"],
        gpu_minutes_limit=config["gpu_minutes"],
        note=t["gate"],
    )


def bundle_files(e, t):
    """The report, the record and the evidence of every study, after repeating every check."""
    r = t["research"]
    tries, again = studies(e, t)
    made = {}
    named = {f"try-{n:02}": c for n, c in tries.items()}
    if again:
        named["repeat"] = again
    for name, c in named.items():
        if c["state"] == "COMPLETED":
            files = world_study.bundle_files(e, c)
        else:
            kept = {"state": c["state"], "gate": c["gate"], "research": c["research"]}
            files = {"evidence.json": json.dumps(kept, indent=2).encode()}
        made |= {f"{name}/{file}": raw for file, raw in files.items()}
    copy = (e.s.folder(t) / "rules.py").read_bytes()
    results = {n: v for n, c in tries.items() if (v := result(c))}
    found = rules.conclude(results, *(results_of(again) if again else (None, None)))
    if digest(copy) != r["rules"]:
        raise ValueError("The rules of this campaign changed.")
    if found != r["conclusion"] and r["rules"] == source():
        raise ValueError("The conclusion does not follow from the studies.")
    lines = [openings.get(e.s, t["id"], name) for name in ("repeat", "test")]
    record = {"campaign": r, "openings": [line for line in lines if line]}
    return made | {
        "report.md": t["report"].encode(),
        "evidence.json": json.dumps(record, indent=2, ensure_ascii=False).encode(),
        "rules.py": copy,
    }
