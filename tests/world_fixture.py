"""Writes a small synthetic World Models export. Every value is made up and labelled so."""

import hashlib
import json
import math
import struct
import sys
import zlib
from pathlib import Path

from worldmodel.datasets import ENCODERS, describe

SIZE, COLUMNS = 32, 10
MODELS = ("candidate", "baseline")
ACTIONS = ("recorded", "other", "hold", "half", "reverse", "open")
SEEDS = (0, 1, 2)
EMPTY = -32768
READS = {"sharp": 3, "blurred": 5}  # how far each reader is off, in tenths of a mm
PLAIN = {
    "actions": "real",
    "encoder": "sharp",
    "history": 3,
    "updates": 100,
    "recordings": 24,
}


def fake_jobs(patch, behavior):
    """Replace the Linux jobs of a study with fake_worker.py. `patch` sets an attribute."""
    from backend import world_study

    original = world_study.start
    worker = str(Path(__file__).with_name("fake_worker.py"))

    def start(e, t, job, name):
        _, order = original(e, t, job, name)
        return [sys.executable, "-I", worker, f"jobs/{name}", str(behavior)], order

    behavior.write_text("{}")
    patch(world_study, "start", start)
    patch(world_study, "available", lambda: True)


def png(width, height, pixel):
    rows = b"".join(
        b"\0" + b"".join(bytes(pixel(x, y)) for x in range(width))
        for y in range(height)
    )

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def truth(t):
    """Arm then bowl, in tenths of a millimetre. The bowl moves from step 8."""
    moved = max(0, t - 8) * 60
    return [t * 50, 0, 1000, moved, 400, 200 + moved // 2]


def write(
    folder,
    candidate=(4, 4, 4),
    baseline=(14, 14, 14),
    seeds=SEEDS,
    compare="actions",
    versions=None,
    first=2,
    old=False,
    split="validation",
    pictures=True,
):
    """Each forecast drifts from the truth by its rate per step, so errors are known exactly.

    `old` writes the format of the first studies, which only compared actions. Kept and test
    recordings have no pictures and no edited actions.
    """
    kinds = ACTIONS if pictures else ACTIONS[:2]
    versions = versions or {
        "candidate": PLAIN,
        "baseline": PLAIN | {"actions": "shuffled"},
    }
    rates = {"candidate": candidate, "baseline": baseline}
    # Actions are judged at 10 steps and everything else at 25.
    length, horizon = (24, 10) if compare == "actions" else (40, 25)
    reads = [READS.get(versions[m]["encoder"], 3) for m in MODELS]
    folder.mkdir(parents=True, exist_ok=True)
    starts = length - first - 1
    recordings = []
    for name in ("demo_1", "demo_2"):
        lines = -(-length // COLUMNS)
        sheet = png(
            SIZE * COLUMNS,
            SIZE * lines,
            lambda x, y: (40 + x % SIZE * 4, 50 + y % SIZE * 4, 90),
        )
        values = []
        for model in MODELS:
            for seed in SEEDS:
                for action in kinds:
                    for now in range(first, first + starts):
                        for step in range(1, horizon + 1):
                            if now + step >= length:
                                values += [EMPTY] * 6
                                continue
                            still = action in ("hold", "open")
                            end = truth(now if still else now + step)
                            off = step * rates[model][seed] + seed
                            values += [v + off for v in end]
        predicted = len(MODELS) * len(SEEDS) * starts * horizon
        maps = bytes(
            (i * 7 + i // 192) % 256
            for i in range(192 * ((1 if old else 2) * length + predicted))
        )
        files = {
            "sheet": (f"{name}.png", sheet),
            "paths": (f"{name}-paths.bin", struct.pack(f"<{len(values)}h", *values)),
            "maps": (f"{name}-maps.bin", maps),
        }
        if not pictures:
            files = {"paths": files["paths"]}
        listed = {}
        for key, (file, raw) in files.items():
            (folder / file).write_bytes(raw)
            listed[key] = {
                "name": file,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        recordings.append(
            {
                "name": name,
                "steps": length,
                "first_start": first,
                "starts": starts,
                "pickup": 10,
                "positions": [truth(t) for t in range(length)],
                "readers": [
                    [[v + off for v in truth(t)] for t in range(length)]
                    for off in reads
                ],
                "gripper": [-1 if t < 7 else 1 for t in range(length)],
                **listed,
            }
        )

    def scored(h):
        error = {m: [(h * rates[m][s] + s) / 10 for s in SEEDS] for m in MODELS}
        lead = sum(error["baseline"]) / 3 - sum(error["candidate"]) / 3
        ends = [now + h for now in range(first, first + starts)]
        return {
            # The bowl moves at least 6 mm in every step after step 8.
            "windows": 2 * sum(8 < end < length for end in ends),
            "candidate_mm": error["candidate"],
            "baseline_mm": error["baseline"],
            "mean_lead_mm": lead,
            # Both recordings are the same, so resampling them changes nothing.
            "interval_over_recordings": [lead, lead],
            "stays_still_mm": h * 3.0,
            "reader_mm": dict(zip(MODELS, [off / 10 for off in reads], strict=True)),
        }

    pairs = list(zip(candidate, baseline, strict=True))
    better = None
    if all(a < b for a, b in pairs) or all(a > b for a, b in pairs):
        better = "candidate" if candidate[0] < baseline[0] else "baseline"
    horizons = [h for h in (1, 5, 10, 25) if h <= horizon]
    tilt = math.radians(30)
    manifest = {
        "format": 2,
        "synthetic": True,
        "task": "Made-up task for automated checks",
        "benchmark": "Synthetic",
        "encoders": {
            v["encoder"]: ENCODERS[v["encoder"]].name for v in versions.values()
        },
        "split": split,
        "rate_hz": 20,
        "horizon": horizon,
        "columns": COLUMNS,
        "compare": compare,
        "main": horizons[-1],
        "seen_maps": 2 if pictures else 0,
        "models": [
            {"id": m}
            | dict(zip(("label", "words"), describe(compare, versions[m]), strict=True))
            | versions[m]
            for m in MODELS
        ],
        "actions": [{"id": a, "label": a.capitalize()} for a in kinds],
        "seeds": list(seeds),
        "camera": {
            "position": [0.05, -0.3, 0.4],
            "rotation": [
                [1, 0, 0],
                [0, math.sin(tilt), -math.cos(tilt)],
                [0, math.cos(tilt), math.sin(tilt)],
            ],
            "fovy": 45,
            "size": SIZE,
        },
        "recordings": recordings,
        "results": {str(h): scored(h) for h in horizons},
        "better": better,
        "recomputed": False,
        "largest_gap_to_scored_mm": 0,
        "hashes": {"results": "0" * 64},
    }
    if old:
        manifest = first_format(manifest)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def first_format(made):
    """The same result in the words of format 1."""
    names = {"candidate": "real", "baseline": "shuffled"}
    gone = ("encoders", "compare", "main", "seen_maps", "better")
    return {k: v for k, v in made.items() if k not in gone} | {
        "format": 1,
        "encoder": "Test encoder",
        "history": 3,
        "training_recordings": 5,
        "models": [{"id": names[m["id"]], "label": m["label"]} for m in made["models"]],
        "recordings": [
            {k: v for k, v in r.items() if k != "readers"} | {"reader": r["readers"][0]}
            for r in made["recordings"]
        ],
        "results": {
            h: {
                "windows": r["windows"],
                "real_mm": r["candidate_mm"],
                "shuffled_mm": r["baseline_mm"],
                "mean_difference_mm": -r["mean_lead_mm"],
                "interval_over_demonstrations": [
                    -v for v in reversed(r["interval_over_recordings"])
                ],
                "stays_still_mm": [r["stays_still_mm"]] * 3,
                "reader_on_true_future_mm": [r["reader_mm"]["candidate"]] * 3,
            }
            for h, r in made["results"].items()
        },
        "uses_actions": made["better"] == "candidate",
    }
