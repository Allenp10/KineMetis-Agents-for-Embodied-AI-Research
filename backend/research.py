"""One bounded, paired simulation experiment under the existing scheduler."""

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from . import memory, negotiation, remote, verification
from .experiments import Spec
from .messages import Objective, Strict
from .security import provider_allowed
from .store import clean, uid


class Round(Strict):
    baseline: float = Field(0.1, ge=0.01, le=1)
    candidate: float = Field(0.3, ge=0.01, le=1)
    episodes: int = Field(100, ge=10, le=5000)
    seeds: list[int] = Field(
        default_factory=lambda: [11, 22, 33], min_length=1, max_length=6
    )
    configured: bool = False
    dollars: float = Field(0, ge=0, le=1000)
    budget: int = Field(100000, ge=1, le=1000000)
    parent: str | None = None
    rates: list[float] = Field(default_factory=list, max_length=3)
    replicate: bool = False
    panel: bool = False
    negotiate: bool = False

    @model_validator(mode="after")
    def distinct(self):
        if (
            len(set([self.baseline, self.candidate, *self.rates]))
            != len(self.rates) + 2
            or any(not 0.01 <= a <= 1 for a in self.rates)
            or len(set(self.seeds)) != len(self.seeds)
            or min(self.seeds) < 0
            or max(self.seeds) > 2147483647
        ):
            raise ValueError("Use distinct rates and seeds")
        return self


class Protocol(Strict):
    """State the hypothesis and the fixed paired comparison. Do not change the protocol."""

    summary: str = Field(min_length=1, max_length=800)
    hypothesis: str = Field(min_length=1, max_length=500)


class Engineering(Strict):
    """Describe how to run the supplied GridWorld configuration and verify outputs. No commands."""

    summary: str = Field(min_length=1, max_length=800)
    checks: list[str] = Field(min_length=1, max_length=6)


class Analysis(Strict):
    """Interpret the measured difference without claiming statistical significance."""

    summary: str = Field(min_length=1, max_length=900)
    limitation: str = Field(min_length=1, max_length=500)


class Statistics(Strict):
    """Audit the paired differences. Identify uncertainty, seed sensitivity and selection effects."""

    summary: str = Field(min_length=1, max_length=700)
    caveat: str = Field(min_length=1, max_length=400)


class Critique(Strict):
    """Challenge the engineer's interpretation and the statistical audit. Suggest one falsifiable test."""

    summary: str = Field(min_length=1, max_length=700)
    test: str = Field(min_length=1, max_length=400)


class Assessment(Strict):
    """Review the analysis against the measured evidence. Negative and tied results are valid."""

    summary: str = Field(min_length=1, max_length=800)
    decision: Literal["accept", "escalate"]
    next_experiment: str = Field(min_length=1, max_length=500)
    suggested_rate: float | None = Field(
        None, ge=0.01, le=1, description="Optional priority from remaining_rates only."
    )


METHOD = (
    "Paired GridWorld Q-learning. Vary only alpha. Train from cell 0. Check both saved policies "
    "against the reported greedy return from 0. Primary score is the final policy's mean return "
    "over all 30 other legal nonterminal starting cells, which may have been visited in training. "
    "Average candidate minus baseline over training seeds. Positive favors the candidate."
)
ROLES = ("worker", "supervisor")


def profiles(e):
    return {
        role: {k: e.config[role][k] for k in ("provider", "model", "url")}
        for role in ROLES
    }


def create(e, spec):
    parent = e.s.tasks.get(spec.parent, {})
    if spec.parent and (
        parent.get("state") != "COMPLETED"
        or not parent.get("research", {}).get("verified")
        or parent["research"].get("study")
    ):
        raise ValueError("No completed parent")
    if spec.configured:
        for p in profiles(e).values():
            if not provider_allowed(p["provider"], p["url"]):
                raise PermissionError
            if p["provider"] in ("openai", "deepseek") and not remote.credential(
                e, p["provider"]
            ):
                raise PermissionError
            if (
                p["provider"] in ("openai", "deepseek", "compatible")
                and not spec.dollars
            ):
                raise PermissionError
    objective = f"Does changing the GridWorld learning rate from {spec.baseline:g} to {spec.candidate:g} improve alternate-start return?"
    info = dict(
        config=spec.model_dump(),
        runs=[],
        method=METHOD,
        source=verification.trainer_hash(),
        verifier=verification.digest(Path(verification.__file__).read_bytes()),
        python=sys.version.split()[0],
        team=profiles(e) if spec.configured else {},
        phase="Plan",
        previous=[],
        remaining_rates=spec.rates.copy(),
        stage="Screen" if spec.rates or spec.replicate else "Single",
        original=spec.model_dump(),
        offset=0,
    )
    if spec.parent:
        prior = parent["research"]
        info["reference"] = dict(
            task=spec.parent,
            parameters={
                k: prior["config"][k]
                for k in ("baseline", "candidate", "episodes", "seeds")
            },
            measurements={
                k: prior["verified"][k] for k in ("delta", "deviation", "outcome")
            },
            same_runtime=all(
                prior[k] == info[k] for k in ("source", "verifier", "python")
            ),
        )
    return e.create(
        Objective(
            objective=objective,
            demo="training",
            budget=spec.budget,
            dollars=spec.dollars,
            parent=spec.parent,
        ),
        research=info,
    )


def findings(v):
    return (
        f"{v['outcome']} on {len(v['differences'])} paired training seeds. "
        f"Baseline {v['baseline']:.2f}, candidate {v['candidate']:.2f}, mean change {v['delta']:+.2f} "
        f"(population SD {v['deviation']:.2f})."
    )


def offline(t, kind, evidence):
    r = t["research"]
    if kind in (negotiation.Challenge, negotiation.Response, negotiation.Resolution):
        return negotiation.scripted(r, kind)
    if kind is Protocol:
        return Protocol(
            summary="Compare both rates on identical training seeds and evaluation starts.",
            hypothesis="The candidate improves mean alternate-start return.",
        )
    if kind is Engineering:
        return Engineering(
            summary="Train two policies per seed using the fixed CPU simulator.",
            checks=[
                "Match seed, rate and episode count",
                "Replay both saved Q tables",
                "Compare final policies on alternate starts",
            ],
        )
    if kind is Analysis:
        return Analysis(
            summary=findings(r["verified"]),
            limitation="One deterministic map. Alternate starts may be visited during training. This comparison is descriptive.",
        )
    if kind is Statistics:
        diffs = r["verified"]["differences"]
        return Statistics(
            summary=f"Positive changes on {sum(x > 0 for x in diffs)} of {len(diffs)} seeds. Range {min(diffs):+.2f} to {max(diffs):+.2f}.",
            caveat="Training seeds, not individual starts, are the independent units. Choosing a winner on these seeds can overstate the gain.",
        )
    if kind is Critique:
        return Critique(
            summary="A single map cannot establish robustness to a different wall layout.",
            test="Check the same pair on fresh training seeds before considering a change.",
        )
    return Assessment(
        summary="All paired runs passed the independent checkpoint checks.",
        decision="accept",
        next_experiment="Repeat with fresh training seeds to check whether the observed difference persists.",
    )


async def message(e, t, kind, role, script=None):
    script = script or offline
    r = t["research"]
    data = {
        k: r[k]
        for k in (
            "method",
            "config",
            "protocol",
            "engineering",
            "analysis",
            "statistics",
            "critique",
            "negotiation",
            "remaining_rates",
            "stage",
            "choices",
            "estimate",
            "plan",
        )
        if k in r
    }
    data["earlier_rounds"] = [
        dict(candidate=p["config"]["candidate"], delta=p["verified"]["delta"])
        for p in r.get("previous", [])
    ]
    if "verified" in r:
        data["measurements"] = {
            k: v for k, v in r["verified"].items() if k not in ("rows", "starts")
        }
    t.update(active=True, call=uid())
    e.s.log(t, role, "request", kind.__name__, specialty=kind.__name__)
    if r["config"]["configured"]:
        reply = await remote.generate(e, t, role, kind, data, script)
    else:
        reply = script(t, kind, data)
        e.s.log(
            t,
            role,
            "response",
            reply.summary,
            output=reply.model_dump(),
            provider="mock",
        )
    t.update(active=False, call=None)
    return reply.model_dump()


def stop(e, t, reason):
    t.update(active=False, gate=reason)
    e.move(t, "WAITING_FOR_HUMAN")


def compare_reference(r):
    ref = r.get("reference")
    if not ref:
        return None
    cfg = r["config"]
    original = ref["parameters"]
    prev = ref["measurements"]
    matched = all(cfg[k] == original[k] for k in ("baseline", "candidate", "episodes"))
    shared = sorted(set(cfg["seeds"]).intersection(original["seeds"]))
    summary = f"Parent {ref['task']} recorded a mean change of {prev['delta']:+.2f}. "
    if not matched or not ref["same_runtime"]:
        summary += (
            "The protocol or runtime changed. Treat these as separate experiments."
        )
    elif shared:
        summary += f"Training seeds in common = {shared}. These measurements overlap."
    else:
        consistent = r["verified"]["outcome"] == prev["outcome"]
        summary += "The same comparison on disjoint seeds " + (
            "gave the same direction of change."
            if consistent
            else "gave a different outcome."
        )
    return summary


def report(t):
    r = t["research"]
    cfg = r["config"]
    v = r["verified"]
    lines = [
        "# " + t["objective"],
        "Hypothesis · " + r["protocol"]["hypothesis"],
        METHOD,
        f"Training episodes per run = {cfg['episodes']}. Seeds = {cfg['seeds']}.",
        "## Controller measurements",
        findings(v),
        "| Seed | Arm | Final | Best | Alternate mean | Goals / 30 | Run |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in v["rows"]:
        lines.append(
            f"| {row['seed']} | {row['arm']} | {row['final']['score']} | {row['best']['score']} | {row['alternate']:.2f} | {row['goals']} | {row['id']} |"
        )
    lines.extend(
        [
            "## Engineer",
            r["analysis"]["summary"],
            r["analysis"]["limitation"],
            *negotiation.report(r),
            "## Supervisor",
            r["assessment"]["summary"],
            "## Proposed next experiment",
            r["assessment"]["next_experiment"],
            "## Reproduction",
            f"Python {r['python']} · trainer SHA-256 {r['source']} · verifier SHA-256 {r['verifier']}",
            f"Models {r['team'] or 'scripted offline'} · {t['tokens']} tokens · estimated USD {t['cost']:.5f}",
            "Each run folder contains source.py and both Q tables. The JSON export includes per-start scores and policy hashes.",
        ]
    )
    end = 8 + len(v["rows"])
    if r.get("comparison"):
        lines.extend(["## Linked evidence", r["comparison"]])
    if "statistics" in r:
        lines.extend(
            [
                "## Statistical audit",
                r["statistics"]["summary"],
                r["statistics"]["caveat"],
                "## Critical review",
                r["critique"]["summary"],
                r["critique"]["test"],
            ]
        )
    if r.get("previous"):
        lines.extend(
            [
                "## Earlier comparisons",
                f"Screening seeds = {r['original']['seeds']}. "
                + (
                    "Confirmation used disjoint training seeds."
                    if r["stage"] == "Confirm"
                    else "No fresh-seed confirmation was requested."
                ),
            ]
        )
        for p in r["previous"]:
            lines.append(
                f"Rate {p['config']['candidate']} · " + findings(p["verified"])
            )
    return clean("\n\n".join(lines[:6] + ["\n".join(lines[6:end])] + lines[end:]))


def fresh_seeds(seeds):
    seen = set(seeds)
    new = []
    value = max(seeds)
    while len(new) < len(seeds):
        value = (value + 1) % 2147483648
        if value not in seen:
            new.append(value)
    return new


def advance(e, t):
    """Only the operator's finite list and controller measurements can extend a study."""
    r = t["research"]
    if r.get("stage") != "Screen":
        return False
    remaining = r["remaining_rates"].copy()
    current = {
        k: r[k]
        for k in (
            "config",
            "runs",
            "verified",
            "protocol",
            "engineering",
            "analysis",
            "statistics",
            "critique",
            "negotiation",
            "assessment",
        )
        if k in r
    }
    history = [*r["previous"], current]
    cfg = dict(r["config"])
    if remaining:
        proposed = r["assessment"].get("suggested_rate")
        rate = proposed if proposed in remaining else remaining[0]
        remaining.remove(rate)
        cfg["candidate"] = rate
    elif cfg["replicate"]:
        winner = max(history, key=lambda x: x["verified"]["delta"])
        cfg.update(
            candidate=winner["config"]["candidate"], seeds=fresh_seeds(cfg["seeds"])
        )
        r["stage"] = "Confirm"
    else:
        return False
    for key in (
        "verified",
        "protocol",
        "engineering",
        "analysis",
        "statistics",
        "critique",
        "negotiation",
        "assessment",
    ):
        r.pop(key, None)
    r.update(
        config=cfg,
        phase="Plan",
        runs=[],
        offset=len(t["results"]),
        previous=history,
        remaining_rates=remaining,
    )
    t.pop("progress", None)
    t.update(
        objective=f"Does changing the GridWorld learning rate from {cfg['baseline']:g} to {cfg['candidate']:g} improve alternate-start return?"
    )
    e.move(t, "PLANNING")
    return True


async def tick(e, t):
    r = t["research"]
    cfg = r["config"]
    phase = r["phase"]
    if phase in ("Plan", "Train", "Verify", "Publish") and (
        r["source"] != verification.trainer_hash()
        or r["verifier"]
        != verification.digest(Path(verification.__file__).read_bytes())
        or r["python"] != sys.version.split()[0]
    ):
        return stop(
            e, t, "Runtime or verification code changed. Start a new comparison."
        )
    if cfg["configured"] and profiles(e) != r["team"]:
        return stop(
            e, t, "Model selection changed. Start a new round with the intended models."
        )
    if phase == "Train":
        if len(t["results"]) - r.get("offset", 0) != len(r["runs"]) or any(
            x["state"] != "COMPLETED" for x in t["results"]
        ):
            return stop(
                e,
                t,
                "Simulation incomplete. Inspect the run before starting a new round.",
            )
        i = len(r["runs"])
        if i < 2 * len(cfg["seeds"]):
            if len(e.experiments.jobs) >= e.config["concurrency"]:
                return
            arm = ("baseline", "candidate")[i % 2]
            spec = Spec(
                name="GridWorld · " + arm,
                seed=cfg["seeds"][i // 2],
                episodes=cfg["episodes"],
                alpha=cfg[arm],
                delay=0,
            )
            key = uid()
            r["runs"].append(key)
            t.update(active=True, call=key)
            e.s.log(t, "system", "intent", "Train " + arm, config=spec.model_dump())
            e.experiments.start(t, spec, agent="worker", key=key)
            t.update(active=False, call=None)
            e.s.log(t, "system", "dispatched", spec.name, correlation=key)
            return
        r["phase"] = "Verify"
        return e.move(t, "RUNNING")
    if phase in ("Verify", "Publish"):
        try:
            v = verification.verify(e, t)
            if phase == "Publish":
                if r["verified"] != v:
                    raise ValueError
                verification.verify_history(e, t)
                negotiation.verify(e, t)
        except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError):
            r.pop("verified", None)
            return stop(
                e,
                t,
                "Independent verification failed. Inspect checkpoints and metrics.",
            )
        if phase == "Verify":
            r.update(verified=v, phase="Analyze")
            e.s.log(t, "system", "verified", findings(v))
            return
        if advance(e, t):
            return
        r["comparison"] = compare_reference(r)
        t["report"] = report(t)
        memory.save(
            e.s, t, t["objective"] + " " + findings(v), "shared", t["id"], key=t["id"]
        )
        r["phase"] = "Complete"
        return e.move(t, "COMPLETED")
    review_phase = "Challenge" if cfg.get("negotiate") else "Review"
    role, kind, field, next_phase, state = {
        **{
            name: (actor, model, None, None, None)
            for name, (actor, model) in negotiation.PHASES.items()
        },
        "Plan": ("supervisor", Protocol, "protocol", "Design", "RUNNING"),
        "Design": ("worker", Engineering, "engineering", "Train", "RUNNING"),
        "Analyze": (
            "worker",
            Analysis,
            "analysis",
            "Statistics" if cfg.get("panel") else review_phase,
            "WAITING_FOR_REVIEW",
        ),
        "Statistics": (
            "supervisor",
            Statistics,
            "statistics",
            "Critique",
            "WAITING_FOR_REVIEW",
        ),
        "Critique": (
            "worker",
            Critique,
            "critique",
            review_phase,
            "WAITING_FOR_REVIEW",
        ),
        "Review": (
            "supervisor",
            Assessment,
            "assessment",
            "Publish",
            "WAITING_FOR_REVIEW",
        ),
    }[phase]
    if cfg["configured"]:
        provider = r["team"][role]["provider"]
        if not provider_allowed(provider, r["team"][role]["url"]) or (
            provider in ("openai", "deepseek") and not remote.credential(e, provider)
        ):
            t.update(
                resume=t["state"],
                gate="Enable the selected provider and reconnect the key in Settings before resuming.",
            )
            return e.move(t, "PAUSED")
    result = await message(e, t, kind, role)
    if t["state"] == "CANCELLED":
        return
    if phase in negotiation.PHASES:
        try:
            return negotiation.record(e, t, phase, result)
        except (ValueError, KeyError, IndexError, TypeError):
            return stop(
                e,
                t,
                "Negotiation statement does not match the active seed or turn. Inspect the recorded evidence.",
            )
    r[field] = result
    if result.get("decision") == "escalate":
        return stop(
            e, t, "Supervisor requested review. Inspect the evidence and assessment."
        )
    r["phase"] = next_phase
    e.move(t, state, role)
