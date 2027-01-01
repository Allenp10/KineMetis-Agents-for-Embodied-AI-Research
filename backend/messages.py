from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Evaluation(Strict):
    mode: Literal["grid", "evaluate", "train"] = "grid"
    minimum: float | None = None


class Objective(Strict):
    objective: str = Field(min_length=3, max_length=6000)
    criteria: list[str] = Field(default_factory=list, max_length=50)
    priority: int = Field(2, ge=0, le=5)
    budget: int = Field(100000, ge=1)
    dollars: float = Field(5, ge=0)
    source: str = ""
    parent: str | None = None
    dependencies: list[str] = []
    assignee: Literal["worker", "human"] = "worker"
    approval: bool = False
    negotiate: bool = False
    evaluation: Evaluation | None = None
    demo: Literal["navigation", "revision", "training"] = "navigation"


class Plan(Strict):
    steps: list[str] = Field(min_length=1, max_length=20)
    criteria: list[str] = Field(min_length=1)
    summary: str


class Action(Strict):
    summary: str
    tool: str
    args: dict = {}


class Review(Strict):
    decision: Literal["approve", "revise", "escalate"]
    criteria: dict[str, bool]
    evidence: list[str]
    problems: list[str]
    changes: list[str]
    next_action: str
    confidence: float = Field(ge=0, le=1)
    human: bool
    summary: str
