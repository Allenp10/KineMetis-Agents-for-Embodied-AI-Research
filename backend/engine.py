import asyncio
import time

from . import (
    experiments,
    lifecycle,
    memory,
    projects,
    providers,
    report,
    scheduler,
    tools,
)
from .lifecycle import DONE, STOP
from .messages import Action, Plan, Review
from .remote import generate
from .security import provider_allowed
from .settings import settings
from .store import clean, uid


class Engine:
    def __init__(self, s, delay=0.35):
        self.s = s
        self.delay = delay
        self.jobs = {}
        self.config = settings(s)
        self.s.level = self.config["logging"]
        self.next_time = {}
        self.holds = {}
        self.health = {}
        self.last_watch = 0
        self.experiments = experiments.Experiments(self)
        for t in self.s.tasks.values():
            # Never carry command authority over a restart or a policy change.
            if t.pop("grant", None):
                with self.s.db:
                    self.s.put("task", t)
            if t["active"] and t["state"] not in DONE:
                if hold := t.pop("reservation", None):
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
                t.update(
                    active=False,
                    gate="Uncertain operation. Inspect the workspace before retrying.",
                )
                self.move(t, "WAITING_FOR_HUMAN", "recovery")

    def catalog(self):
        return tools.catalog(self)

    def recall(self, t, role):
        return memory.recall(self.s, t, role)

    def create(self, o, *, standalone=False):
        if any(
            i not in self.s.tasks
            for i in o.dependencies + ([o.parent] if o.parent else [])
        ):
            raise ValueError("Missing task")
        t = dict(
            **clean(o.model_dump()),
            id=uid(),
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
        self.s.log(
            None,
            "human",
            "intent",
            "Create task",
            correlation=t["id"],
            source=t["source"],
        )
        copied = projects.import_project(self.s, t) if o.source else []
        self.s.tasks[t["id"]] = t
        self.s.log(t, "human", "objective", t["objective"], imported=copied)
        return t

    def move(self, t, state, agent="system"):
        old = t["state"]
        t["state"] = state
        self.s.log(t, agent, "transition", state, previous=old)

    def control(self, t, cmd, msg=""):
        return lifecycle.control(self, t, cmd, msg)

    def finish(self, t, summary):
        t["report"] = report.report(self, t, summary)
        self.move(t, "COMPLETED")

    async def run(self):
        await scheduler.run(self)

    async def tick(self, t):
        st = t["state"]
        if st in STOP:
            return
        try:
            if st == "CREATED":
                if t["assignee"] == "human":
                    t["gate"] = "Assigned to operator"
                    return self.move(t, "WAITING_FOR_HUMAN")
                return self.move(t, "PLANNING")
            if st == "QUEUED":
                return self.move(t, "ASSIGNED", "supervisor")
            if st in ("ASSIGNED", "REVISION_REQUESTED"):
                return self.move(t, "RUNNING", "worker")
            if st == "WAITING_FOR_TOOL":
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
                    "PLANNING": Plan,
                    "RUNNING": Action,
                    "WAITING_FOR_REVIEW": Review,
                }[st]
                agent = "worker" if kind == Action else "supervisor"
                profile = self.config[agent]
                if not provider_allowed(profile["provider"], profile["url"]):
                    t.update(
                        resume=st,
                        gate="Model endpoint disabled by server policy. Review Settings before resuming.",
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
                if kind == Plan:
                    t["baseline"] = len(t["results"])
                    t["plan"] = v.model_dump()
                    t["plan"]["criteria"] = list(
                        dict.fromkeys(v.criteria + t["criteria"])
                    )
                    self.move(t, "QUEUED", agent)
                elif kind == Action:
                    if v.tool == "submit":
                        t["submission"] = v.summary
                        self.move(t, "WAITING_FOR_REVIEW", agent)
                    elif len(t["results"]) >= 3 and all(
                        r["tool"] == v.tool and r.get("args") == v.args
                        for r in t["results"][-3:]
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
            t.update(active=False, error=type(e).__name__)
            self.s.log(
                t,
                "system",
                "tool.error" if st == "WAITING_FOR_TOOL" else "error",
                t["error"],
                status="failed",
                duration=time.time() - start
                if st == "WAITING_FOR_TOOL" and "start" in locals()
                else 0,
                operation=t.get("pending") if st == "WAITING_FOR_TOOL" else None,
            )
            self.move(t, "FAILED")
