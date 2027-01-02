"""The permanent record of kept recordings that were used and of test sets that were opened.

A campaign may repeat one try on kept recordings. If that repeat holds, the same study may have
their test recordings opened. Both happen at most once per campaign. The table refuses anything
else, so no bug, page, command or agent can take a second look.
"""

import sqlite3
import time

FIELDS = ("campaign", "step", "data", "task", "created")


def get(s, campaign, step):
    row = s.db.execute(
        "SELECT campaign,step,data,task,created FROM openings WHERE campaign=? AND step=?",
        (campaign, step),
    ).fetchone()
    return dict(zip(FIELDS, row, strict=True)) if row else None


def add(s, campaign, step, data, task):
    """Write one line. The caller commits it together with the task that it allows."""
    try:
        s.db.execute(
            "INSERT INTO openings(campaign,step,data,task,created) VALUES(?,?,?,?,?)",
            (campaign, step, data, task, time.time()),
        )
    except sqlite3.IntegrityError:
        raise ValueError("This campaign cannot take that step again.") from None


def permit(s, t, step):
    """The line that allows a study to use its recordings. Raises ValueError if there is none."""
    r = t["research"]
    line = get(s, (r.get("campaign") or {}).get("id"), step)
    if not line or line["task"] != t["id"] or line["data"] != r["config"]["data"]:
        raise ValueError("These recordings were not opened for this study.")
    return line


def earlier(s, data, campaign=None):
    """How many other campaigns have used these kept recordings."""
    return s.db.execute(
        "SELECT count(*) FROM openings WHERE data=? AND step='repeat' AND campaign IS NOT ?",
        (data, campaign),
    ).fetchone()[0]
