import asyncio
import time

from . import (
    arm_study,
    benchmarks,
    campaign,
    compute,
    experiments,
    lifecycle,
    memory,
    negotiation,
    projects,
    providers,
    report,
    research,
    scheduler,
    study,
    tools,
    world_review,
    world_study,
)
from .lifecycle import DONE, STOP
from .messages import Action, Plan, Review
from .remote import credential, generate
from .responses import InvalidReply
from .security import provider_allowed
from .settings import settings
from .store import clean, uid


class Engine:
    def __init__(self, s, delay=0.35):
        self.s = s
        self.delay = delay
        self.jobs = {}
        self.keys = {}
        self.config = settings(s)
        self.s.level = self.config["logging"]
        self.next_time = {}
        self.holds = {}
        self.health = {}
        self.last_watch = 0
        self.meter = compute.Meter(s)
        self.experiments = experiments.Experiments(self)
        for t in self.s.tasks.values():
            # Never carry command authority over a restart or a policy change.
            if t.pop("grant", None):
                with self.s.db:
                    self.s.put("task", t)
            # A cancellation may have committed before the request unwound.
            if hold := t.pop("reservation", None):
                with self.s.db:
                    t["tokens"] += hold["tokens"]
                    t["cost"] += hold["cost"]
                    self.s.put(
                        "usage",
                        dict(
                            **hold,
                            estimated=True,
                            input=0,
                            output=0,
                            reasoning=0,
                            cached=0,
                            duration=0,
                        ),
                    )
                    if t["state"] in DONE:
                        t["active"] = False
                    self.s.put("task", t)
            if study.recover(t):
                self.s.log(t, "recovery", "interrupted", "KineMetis restarted")
            elif (
                t["active"] or (t.get("benchmark") and t["state"] == "RUNNING")
            ) and t["state"] not in DONE:
                t.update(
                    active=False,
                    gate="Uncertain operation. Inspect the workspace before retrying.",
                )
                self.move(t, "WAITING_FOR_HUMAN", "recovery")

    def catalog(self):
        return tools.catalog(self)

    def recall(self, t, role):
        return memory.recall(self.s, t, role)

    def create(
        self,
        o,
        *,
        standalone=False,
        research=None,
        benchmark=None,
        key=None,
        by="human",
    ):
        if any(
            i not in self.s.tasks
            for i in o.dependencies + ([o.parent] if o.parent else [])
        ):
            raise ValueError("Missing task")
        t = dict(
            **clean(o.model_dump()),
            id=key or uid(),
            state="CREATED",
            created=time.time(),
            standalone=standalone,
            step=0,
            round=0,
            tokens=0,
            cost=0,
            active=False,
            results=[],
            changed=[],
            instructions=[],
            gate="",
            call=None,
        )
        if research is not None:
            t.update(research=research, state="PLANNING")
        if benchmark is not None:
            t.update(benchmark={**benchmark, "session": self.s.session}, state="QUEUED")
        self.s.log(
            None,
            by,
            "intent",
            "Create task",
            correlation=t["id"],
            source=t["source"],
        )
        copied = projects.import_project(self.s, t) if o.source else []
        self.s.tasks[t["id"]] = t
        self.s.log(t, by, "objective", t["objective"], imported=copied)
        return t

    def move(self, t, state, agent="system"):
        old = t["state"]
        t["state"] = state
        self.s.log(t, agent, "transition", state, previous=old)

    def control(self, t, cmd, msg=""):
        kind = campaign if campaign.belongs(t) else lifecycle
        return kind.control(self, t, cmd, msg)

    def finish(self, t, summary):
        t["report"] = report.report(self, t, summary)
        self.move(t, "COMPLETED")

    async def run(self):
        await scheduler.run(self)

    async def tick(self, t):
        if t["state"] in STOP:
            return
        mode = t.get("benchmark", {}).get("config", {}).get("mode")
        if mode in ("libero", "probe", "reach"):
            # These record their own spans after checking capacity and approval.
            return await self._step(t)
        if t.get("research", {}).get("phase") == "Run":
            return await self._step(t)
        kind = mode or t.get("research", {}).get("phase") or t["state"]
        with self.meter.track(t, kind):
            return await self._step(t)

    async def _step(self, t):
        st = t["state"]
        if st in STOP:
            return
        start = time.time()
        try:
            if t.get("benchmark", {}).get("config", {}).get("mode") == "reach_study":
                await arm_study.tick(self, t)
            elif t.get("benchmark"):
                await benchmarks.tick(self, t)
            elif t.get("research", {}).get("study") == world_review.STUDY:
                await world_review.tick(self, t)
            elif t.get("research", {}).get("study") == world_study.STUDY:
                await world_study.tick(self, t)
            elif t.get("research"):
                await research.tick(self, t)
            elif st == "CREATED":
                if t["assignee"] == "human":
                    t["gate"] = "Assigned to operator"
                    return self.move(t, "WAITING_FOR_HUMAN")
                return self.move(t, "PLANNING")
            elif st == "QUEUED":
                return self.move(t, "ASSIGNED", "supervisor")
            elif st == "ASSIGNED" or (
                st == "REVISION_REQUESTED" and not t.get("negotiate")
            ):
                return self.move(t, "RUNNING", "worker")
            elif st == "WAITING_FOR_TOOL":
                a = Action.model_validate(t["pending"])
                if (
                    a.tool in ("grid", "experiment")
                    and len(self.experiments.jobs) >= self.config["concurrency"]
                ):
                    return
                if tools.gate(self, t, a) and t.get("grant") != t["call"]:
                    t["gate"] = "tool"
                    return self.move(t, "WAITING_FOR_HUMAN")
                if any(r.get("id") == t["call"] for r in t["results"]):
                    t.update(call=None, step=t["step"] + 1)
                    return self.move(t, "RUNNING")
                t["active"] = True
                start = time.time()
                self.s.log(t, "worker", "tool.start", a.tool, args=a.args)
                result = clean(await tools.execute(self, t, a))
                if t["state"] == "CANCELLED":
                    return
                t["active"] = False
                t["results"].append(
                    dict(result, tool=a.tool, id=t["call"], args=a.args)
                )
                self.s.log(
                    t,
                    "worker",
                    "tool.end",
                    a.tool,
                    result=result,
                    status="failed" if result.get("exit") else "ok",
                    duration=time.time() - start,
                )
                t.update(step=t["step"] + 1, call=None)
                self.move(t, "RUNNING", "worker")
            else:
                kind = {
                    "REVISION_REQUESTED": negotiation.RevisionRuling
                    if t.get("counter")
                    else negotiation.RevisionAnswer,
                    "PLANNING": Plan,
                    "RUNNING": Action,
                    "WAITING_FOR_REVIEW": Review,
                }[st]
                agent = (
                    "worker"
                    if kind in (Action, negotiation.RevisionAnswer)
                    else "supervisor"
                )
                profile = self.config[agent]
                if not provider_allowed(profile["provider"], profile["url"]):
                    t.update(
                        resume=st,
                        gate="Model endpoint disabled by server policy. Review Settings before resuming.",
                    )
                    return self.move(t, "PAUSED")
                if profile["provider"] in ("openai", "deepseek") and not credential(
                    self, profile["provider"]
                ):
                    t.update(
                        resume=st,
                        gate="Reconnect the provider key in Settings before resuming.",
                    )
                    return self.move(t, "PAUSED")
                t.update(active=True, call=uid())
                observed_evidence = tools.evidence(self, t)
                self.s.log(
                    t,
                    agent,
                    "request",
                    kind.__name__,
                    provider=self.config[agent]["provider"],
                    model=self.config[agent]["model"],
                    evidence=observed_evidence if kind == Review else None,
                )
                v = await generate(
                    self, t, agent, kind, observed_evidence, providers.mock
                )
                t.update(active=False, call=None)
                if t["state"] == "CANCELLED":
                    return
                if kind in negotiation.REVISION_TYPES:
                    negotiation.revise(self, t, v)
                elif kind == Plan:
                    t["baseline"] = len(t["results"])
                    t["plan"] = v.model_dump()
                    t["plan"]["criteria"] = list(
                        dict.fromkeys(v.criteria + t["criteria"])
                    )
                    self.move(t, "QUEUED", agent)
                elif kind == Action:
                    current = t["results"][t.get("baseline", 0) :]
                    if v.tool == "submit":
                        t["submission"] = v.summary
                        self.move(t, "WAITING_FOR_REVIEW", agent)
                    elif len(current) >= 3 and all(
                        r["tool"] == v.tool and r.get("args") == v.args
                        for r in current[-3:]
                    ):
                        t["gate"] = "Repeated identical actions"
                        self.move(t, "WAITING_FOR_HUMAN")
                    elif t["step"] >= self.config["max_steps"]:
                        t["gate"] = "Step limit"
                        self.move(t, "WAITING_FOR_HUMAN")
                    else:
                        t.update(pending=clean(v.model_dump()), call=uid())
                        self.move(t, "WAITING_FOR_TOOL", agent)
                else:
                    lifecycle.review(self, t, v)
            if t.get("pause") and t["state"] not in STOP:
                t.update(resume=t["state"], pause=False)
                self.move(t, "PAUSED")
        except asyncio.CancelledError:
            if t["state"] == "CANCELLED":
                t["active"] = False
                self.s.log(t, "system", "interrupted", "Operation cancelled")
            raise
        except OverflowError:
            t.update(active=False, resume=st)
            self.move(t, "BUDGET_EXCEEDED")
        except Exception as e:
            if (
                isinstance(e, InvalidReply)
                and st == "RUNNING"
                and t.get("plan")
                and t["state"] == st
                and not t.get("pause")
                and self.config["worker"]["provider"] == "ollama"
                and self.config["supervisor"]["provider"] == "ollama"
            ):
                # A failed generation never created a tool intent. Only the
                # independent reviewer can request another implementation round.
                t.update(active=False, call=None, recovery=str(e))
                self.s.log(
                    t,
                    "system",
                    "recovery",
                    "Worker correction limit reached",
                    reason=str(e),
                )
                if t["round"] >= self.config["max_reviews"]:
                    t["gate"] = (
                        "Worker correction and review limits reached. Inspect the saved files."
                    )
                    return self.move(t, "WAITING_FOR_HUMAN")
                return self.move(t, "WAITING_FOR_REVIEW")
            if t["state"] == "CANCELLED":
                t.update(active=False, call=None)
                self.s.log(t, "system", "interrupted", "Operation cancelled")
                return
            t.update(
                active=False,
                error=str(e) if isinstance(e, InvalidReply) else type(e).__name__,
            )
            self.s.log(
                t,
                "system",
                "tool.error" if st == "WAITING_FOR_TOOL" else "error",
                t["error"],
                status="failed",
                duration=time.time() - start if st == "WAITING_FOR_TOOL" else 0,
                operation=t.get("pending") if st == "WAITING_FOR_TOOL" else None,
            )
            self.move(t, "FAILED")
