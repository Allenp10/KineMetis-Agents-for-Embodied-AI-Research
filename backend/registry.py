"""Index fixed, locally trained policies without loading arbitrary checkpoints."""

import hashlib
import json

from . import tools


def register(s, t, run):
    cfg = run["config"]
    if cfg["mode"] not in ("grid", "cartpole") or run["state"] != "COMPLETED":
        return
    metrics = {x["step"]: x for x in run["metrics"] if x.get("checkpoint")}
    for cp in run["checkpoints"]:
        m = metrics.get(cp["step"])
        if not m or not cp.get("sha256") or m["checkpoint"] != cp["path"]:
            continue
        key = run["id"] + "-" + str(cp["step"])
        data = dict(
            id=key,
            task=t["id"],
            run=run["id"],
            study=run.get("study"),
            created=run["end"],
            mode=cfg["mode"],
            seed=cfg["seed"],
            alpha=cfg["alpha"],
            episodes=cfg["episodes"],
            source=run["source"],
            score=m.get("evaluation"),
            held_out=(
                run["holdout"]["selected"]
                if cp["step"] == run["holdout"]["selected_step"]
                else run["holdout"]["final"]
                if cp["step"] == run["metrics"][-1]["step"]
                else None
            )
            if run.get("holdout")
            else None,
            parent=t.get("parent"),
            **cp,
        )
        s.db.execute(
            "INSERT INTO policies VALUES (?,?,?,?,?,?) ON CONFLICT(run,step) DO NOTHING",
            (key, t["id"], run["id"], cp["step"], run["end"], json.dumps(data)),
        )


def page(s, offset=0, limit=40, mode=None):
    sql = "SELECT data FROM policies"
    params = []
    if mode:
        sql += " WHERE json_extract(data,'$.mode')=?"
        params.append(mode)
    sql += " ORDER BY created DESC,id DESC LIMIT ? OFFSET ?"
    rows = [
        json.loads(row[0]) for row in s.db.execute(sql, (*params, limit + 1, offset))
    ]
    return {"items": rows[:limit], "more": len(rows) > limit}


def verified_file(s, key):
    row = s.db.execute("SELECT data FROM policies WHERE id=?", (key,)).fetchone()
    if row is None:
        raise KeyError
    entry = json.loads(row[0])
    root = s.folder(s.tasks[entry["task"]])
    file = tools.existing_file(root, entry["path"])
    if not file or file.stat().st_size != entry["bytes"] or entry["bytes"] > 32_000_000:
        raise ValueError
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError
    return file.name, raw
