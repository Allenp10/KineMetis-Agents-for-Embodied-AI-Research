"""Verify sealed excluded-pilot records offline. Never call a model or load the main key."""

import json
import statistics
from collections import Counter
from datetime import datetime

from phase2_pilot import ARMS, ROOT, D, Outcome, encode, require, score, sha


def read(path):
    return json.loads(path.read_bytes())


def check():
    out = D / "observations"
    start = read(out / "start.json")
    end = read(out / "end.json")
    freeze = read(D / "freeze.json")
    manifest = freeze["manifest"]
    require(sha((D / "freeze.json").read_bytes()) == start["freeze"], "Freeze changed")
    require(freeze["utc"] < start["utc"] < end["utc"], "Timestamp order")
    for folder, files in ((ROOT, manifest["files"]), (out, end["sealed"])):
        for name, digest in files.items():
            require(sha((folder / name).read_bytes()) == digest, "Content drift")
    require(
        len(end["sealed"]) == 9 and start["read_denied_winerror"] == 32,
        "Incomplete record",
    )
    # Independent reference operations for the two excluded pilot inputs only.
    median = statistics.median([11, 3, 7, 2, 9])
    durations = [1250, 2500, 3750]
    seconds = statistics.mean(durations) / 1000
    require(
        median == 7
        and seconds == 2.5
        and statistics.mean([t / 100 for t in durations]) == 25,
        "Fixture arithmetic",
    )
    truth = {"A": ["PASS", None, median], "B": ["FAIL", 2, seconds]}
    require(
        sha(encode(truth)) in (D / "registration.md").read_text("utf8"),
        "Truth mismatch",
    )
    hashes = []
    rows = []
    for case, task in read(D / "pilot.json").items():
        pair = []
        for arm in task["order"]:
            name = case + "-" + arm
            intent = read(out / (name + ".intent.json"))
            body = intent["request"]
            hashes.append(sha(encode(body)))
            require(hashes[-1] == intent["sha256"], "Request digest mismatch")
            require(
                body["messages"][1]["content"] == task["submission"]
                and "tools" not in body,
                "Packet drift",
            )
            pair.append({**body, "messages": body["messages"][1:]})
            data = read(out / (name + ".json"))
            require(
                start["utc"] <= intent["utc"] <= data["utc"] <= end["utc"],
                "Missing prior intent",
            )
            outcome = Outcome.model_validate({k: data[k] for k in Outcome.model_fields})
            rows.append((arm, score(outcome, truth[case][0]), data))
        require(pair[0] == pair[1], "Unmatched settings or submission")
    require(hashes == manifest["request_hashes"], "Unexpected calls")
    for arm in ARMS:
        selected = [(s, x) for a, s, x in rows if a == arm]
        results = [x for _, x in selected]
        counts = Counter(x["status"] for x in results)
        print(
            arm,
            "BA",
            statistics.mean(s for s, _ in selected),
            {k: counts[k] for k in ("valid", "invalid", "truncated", "missing")},
        )
        for k in ("input_tokens", "output_tokens", "charged", "elapsed_s", "load_ns"):
            values = [x[k] for x in results]
            print(k, sum(values) if None not in values else "unknown")
    elapsed = datetime.fromisoformat(end["utc"]) - datetime.fromisoformat(start["utc"])
    print("Session seconds", elapsed.total_seconds())


if __name__ == "__main__":
    check()
