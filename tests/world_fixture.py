"""Writes a small synthetic World Models export. Every value is made up and labelled so."""

import hashlib
import json
import math
import struct
import sys
import zlib
from pathlib import Path

SIZE, COLUMNS, STEPS, HORIZON, HISTORY = 32, 10, 24, 10, 3
MODELS = ("real", "shuffled")
ACTIONS = ("recorded", "other", "hold", "half", "reverse", "open")
SEEDS = (0, 1, 2)
EMPTY = -32768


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


def write(folder, real=(4, 4, 4), shuffled=(14, 14, 14), seeds=SEEDS):
    """Each forecast drifts from the truth by its rate per step, so errors are known exactly."""
    rates = {"real": real, "shuffled": shuffled}
    folder.mkdir(parents=True, exist_ok=True)
    starts = STEPS - HISTORY
    recordings = []
    for name in ("demo_1", "demo_2"):
        lines = -(-STEPS // COLUMNS)
        sheet = png(
            SIZE * COLUMNS,
            SIZE * lines,
            lambda x, y: (40 + x % SIZE * 4, 50 + y % SIZE * 4, 90),
        )
        values = []
        for model in MODELS:
            for seed in SEEDS:
                for action in ACTIONS:
                    for start in range(starts):
                        now = start + HISTORY - 1
                        for step in range(1, HORIZON + 1):
                            if now + step >= STEPS:
                                values += [EMPTY] * 6
                                continue
                            end = truth(now + step)
                            if action in ("hold", "open"):
                                end = truth(now)
                            off = step * rates[model][seed] + seed
                            values += [v + off for v in end]
        maps = bytes(
            (i * 7 + i // 192) % 256
            for i in range(192 * (STEPS + len(MODELS) * len(SEEDS) * starts * HORIZON))
        )
        files = {
            "sheet": (f"{name}.png", sheet),
            "paths": (f"{name}-paths.bin", struct.pack(f"<{len(values)}h", *values)),
            "maps": (f"{name}-maps.bin", maps),
        }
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
                "steps": STEPS,
                "first_start": HISTORY - 1,
                "starts": starts,
                "pickup": 10,
                "positions": [truth(t) for t in range(STEPS)],
                "reader": [[v + 3 for v in truth(t)] for t in range(STEPS)],
                "gripper": [-1 if t < 7 else 1 for t in range(STEPS)],
                **listed,
            }
        )

    def scored(h):
        error = {m: [(h * rates[m][s] + s) / 10 for s in SEEDS] for m in MODELS}
        lead = sum(error["shuffled"]) / 3 - sum(error["real"]) / 3
        ends = [s + h for s in range(HISTORY - 1, HISTORY - 1 + starts)]
        return {
            # The bowl moves at least 6 mm in every step after step 8.
            "windows": 2 * sum(8 < end < STEPS for end in ends),
            "real_mm": error["real"],
            "shuffled_mm": error["shuffled"],
            "mean_difference_mm": -lead,
            # Both recordings are the same, so resampling them changes nothing.
            "interval_over_demonstrations": [-lead, -lead],
            "stays_still_mm": [h * 3.0] * 3,
            "reader_on_true_future_mm": [0.3] * 3,
        }

    tilt = math.radians(30)
    manifest = {
        "format": 1,
        "synthetic": True,
        "task": "Made-up task for automated checks",
        "benchmark": "Synthetic",
        "encoder": "Test encoder",
        "split": "validation",
        "rate_hz": 20,
        "horizon": HORIZON,
        "history": HISTORY,
        "columns": COLUMNS,
        "models": [{"id": m, "label": m.capitalize() + " actions"} for m in MODELS],
        "actions": [{"id": a, "label": a.capitalize()} for a in ACTIONS],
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
        "training_recordings": 5,
        "recordings": recordings,
        "results": {str(h): scored(h) for h in (1, 5, 10)},
        "uses_actions": all(a < b for a, b in zip(real, shuffled, strict=True)),
        "recomputed": False,
        "largest_gap_to_scored_mm": 0,
        "hashes": {"results": "0" * 64},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return manifest
