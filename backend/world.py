"""Read-only access to the saved world model forecasts. Never starts a job.

A result compares two versions that differ in one setting: a candidate and a baseline. Files of
format 1 come from the first studies, which only compared real with shuffled actions. They are
brought into today's form when they are read. Nothing on disk changes, so their hashes stay.

Forecasts on kept or test recordings have no pictures. The controller reads them to check the
scores, and the page never shows them.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 64 * 2**20
TYPES = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".bin": "application/octet-stream",
}
Sha = Field(pattern=r"^[0-9a-f]{64}$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class File(Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,80}\.(webp|png|bin)$")
    bytes: int = Field(gt=0, le=LIMIT)
    sha256: str = Sha


class Option(Strict):
    id: str = Field(pattern=r"^[a-z]{1,20}$")
    label: str = Field(max_length=60)


class Model(Strict):
    """One version and the five settings it was trained with."""

    id: Literal["candidate", "baseline"]
    label: str = Field(max_length=60)
    words: str = Field(max_length=80)
    actions: Literal["real", "shuffled"]
    encoder: str = Field(pattern=r"^[a-z0-9]{1,20}$")
    history: int = Field(ge=1, le=20)
    updates: int | None = Field(ge=1)  # Format 1 did not keep this.
    recordings: int = Field(ge=1)


class Camera(Strict):
    position: list[float] = Field(min_length=3, max_length=3)
    rotation: list[list[float]] = Field(min_length=3, max_length=3)
    fovy: float = Field(gt=0, lt=180)
    size: int = Field(gt=0, le=4096)


class Recording(Strict):
    name: str = Field(pattern=r"^demo_[0-9]{1,6}$")
    steps: int = Field(gt=0, le=5000)
    first_start: int = Field(ge=0)
    starts: int = Field(gt=0)
    pickup: int = Field(ge=0)
    positions: list[list[int]]
    readers: list[list[list[int]]] = Field(min_length=2, max_length=2)
    gripper: list[int]
    paths: File
    sheet: File | None = None
    maps: File | None = None


class Part(Strict):
    windows: int
    candidate_mm: list[float]
    baseline_mm: list[float]


class Result(Part):
    mean_lead_mm: float
    interval_over_recordings: list[float] = Field(min_length=2, max_length=2)
    stays_still_mm: float
    reader_mm: dict[Literal["candidate", "baseline"], float]
    # Older files do not have these.
    bowl_still: Part | None = None
    arm: Part | None = None


class Export(Strict):
    format: Literal[1, 2]
    synthetic: bool
    task: str
    benchmark: str
    encoders: dict[str, str]
    split: Literal["validation", "test"]
    rate_hz: int = Field(gt=0)
    horizon: int = Field(gt=0, le=200)
    columns: int = Field(gt=0)
    compare: Literal["actions", "encoder", "history", "updates", "recordings"]
    main: int = Field(gt=0)
    # Blocks of true-frame colours that each maps file starts with. None if there are no pictures.
    seen_maps: Literal[0, 1, 2]
    models: list[Model] = Field(min_length=2, max_length=2)
    actions: list[Option]
    seeds: list[int]
    camera: Camera
    recordings: list[Recording] = Field(min_length=1)
    results: dict[str, Result]
    better: Literal["candidate", "baseline"] | None
    recomputed: bool
    largest_gap_to_scored_mm: float
    hashes: dict[str, str]

    @model_validator(mode="after")
    def pictures(self):
        shown = {bool(f) for r in self.recordings for f in (r.sheet, r.maps)}
        if shown != {self.seen_maps > 0} or (self.split == "test" and self.seen_maps):
            raise ValueError("Unexpected pictures")
        return self


OLD = {"real": "candidate", "shuffled": "baseline"}


def upgrade(old):
    """A format 1 result in today's form. Raises KeyError or TypeError if it is damaged."""
    encoder = "vjepa2" if old["encoder"].startswith("V-JEPA 2") else "sharp"
    shared = {
        "encoder": encoder,
        "history": old["history"],
        "updates": None,
        "recordings": old["training_recordings"],
    }
    models = [
        shared
        | {"id": OLD[m["id"]], "label": m["label"], "actions": m["id"]}
        | {"words": f"trained on {m['id']} actions"}
        for m in old["models"]
    ]

    def part(block):
        names = {"windows": "windows"} | {f"{k}_mm": f"{v}_mm" for k, v in OLD.items()}
        return {new: block[name] for name, new in names.items()}

    results = {}
    for h, block in old["results"].items():
        low, high = block["interval_over_demonstrations"]
        made = part(block) | {
            "mean_lead_mm": -block["mean_difference_mm"],
            "interval_over_recordings": [-high, -low],
            "stays_still_mm": block["stays_still_mm"][0],
            "reader_mm": dict.fromkeys(
                OLD.values(), block["reader_on_true_future_mm"][0]
            ),
        }
        for name in ("bowl_still", "arm"):
            if block.get(name):
                made[name] = part(block[name])
        results[h] = made
    hashes = {}
    for name, sha in old["hashes"].items():
        kind, _, seed = name.partition("-")
        hashes[f"{OLD[kind]}-{seed}" if kind in OLD else name] = sha
    gone = ("encoder", "history", "training_recordings", "uses_actions")
    return {k: v for k, v in old.items() if k not in gone} | {
        "encoders": {encoder: old["encoder"]},
        "compare": "actions",
        "main": 10,
        "seen_maps": 1,
        "models": models,
        "results": results,
        "better": "candidate" if old["uses_actions"] else None,
        "recordings": [
            {k: v for k, v in r.items() if k != "reader"}
            | {"readers": [r["reader"]] * 2}
            for r in old["recordings"]
        ],
        "hashes": hashes,
    }


def folder():
    return Path(
        os.getenv("WORLD_MODELS_DIR", ROOT / ".local/world-models/table_center")
    )


def read(place=None, split="validation"):
    """The saved forecasts and their hash, or None twice if none exist.

    Reads the World Models page's folder unless given a study's own. Raises ValueError if the
    files are damaged, or if they belong to another split than the caller asked for.
    """
    try:
        raw = ((place or folder()) / "manifest.json").read_bytes()
    except FileNotFoundError:
        return None, None
    except OSError:
        raise ValueError("Saved forecasts cannot be read.") from None
    try:
        made = json.loads(raw)
        made = upgrade(made) if made["format"] == 1 else made
        export = Export.model_validate(made)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        raise ValueError("Saved forecasts are damaged.") from None
    if export.split != split:
        raise ValueError("These forecasts are for other recordings.")
    return export, hashlib.sha256(raw).hexdigest()


def file(name, place=None, split="validation"):
    """Contents and media type of one listed file, after checking its hash."""
    export, _ = read(place, split)
    listed = {
        f.name: f
        for r in (export.recordings if export else [])
        for f in (r.sheet, r.paths, r.maps)
        if f
    }
    if name not in listed:
        raise KeyError(name)
    path = (place or folder()) / name
    try:
        if path.is_symlink() or path.stat().st_size != listed[name].bytes:
            raise ValueError("Saved forecasts changed.")
        raw = path.read_bytes()
    except OSError:
        raise ValueError("Saved forecasts cannot be read.") from None
    if hashlib.sha256(raw).hexdigest() != listed[name].sha256:
        raise ValueError("Saved forecasts changed.")
    return raw, TYPES[path.suffix]
