import json
import time

from .memory import save
from .store import clean


def report(e, t, summary):
    jobs = [j for j in e.s.all("experiment") if j["task"] == t["id"]]
    logs = [r for r in e.s.all("usage") if r["task"] == t["id"]]
    tokens = {
        role: sum(x["tokens"] for x in logs if x["agent"] == role)
        for role in ("worker", "supervisor")
    }
    parts = {
        "Original objective": t["objective"],
        "Plan": t.get("plan", {}),
        "Implementation summary": t.get(
            "submission", "See recorded actions and evaluation below."
        ),
        "Agent models": sorted({r["provider"] + "/" + r["model"] for r in logs}),
        "Implementation and checks": t["results"],
        "Changed files": t["changed"],
        "Controller verification": t.get(
            "verification", "No numeric requirement selected"
        ),
        "Experiments and evaluation": jobs,
        "Supervisor feedback": t.get("review", {}),
        **({"Revision negotiation": t["exchanges"]} if t.get("exchanges") else {}),
        "Disposition": summary,
        "Limitations": "Offline scenarios validate the selected fixture only. Host checks cover recorded inputs only. "
        + str(t.get("review", {}).get("problems", [])),
        "Reproduction": {
            "commands": [r["argv"] for r in t["results"] if "argv" in r],
            "experiment": "Select Reproduce in Experiments.",
            "offline_scenario": t["demo"],
        },
        "Accounting": dict(
            elapsed_seconds=time.time() - t["created"],
            tokens=tokens,
            estimated_usd=t["cost"],
        ),
    }
    content = "# Engineering report\n" + "".join(
        "\n## "
        + k
        + "\n\n"
        + (
            v
            if isinstance(v, str)
            else "```json\n" + json.dumps(v, indent=2, ensure_ascii=False) + "\n```"
        )
        + "\n"
        for k, v in parts.items()
    )
    save(e.s, t, t["objective"] + " — " + summary, "shared", t["id"])
    return clean(content)
