"""Read-only access to the saved world model forecasts. Never starts a job."""

import hashlib
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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
    reader: list[list[int]]
    gripper: list[int]
    sheet: File
    paths: File
    maps: File


class Part(Strict):
    windows: int
    real_mm: list[float]
    shuffled_mm: list[float]


class Result(Strict):
    windows: int
    real_mm: list[float]
    shuffled_mm: list[float]
    mean_difference_mm: float
    interval_over_demonstrations: list[float] = Field(min_length=2, max_length=2)
    stays_still_mm: list[float]
    reader_on_true_future_mm: list[float]
    # Older files do not have these.
    bowl_still: Part | None = None
    arm: Part | None = None


class Export(Strict):
    format: Literal[1]
    synthetic: bool
    task: str
    benchmark: str
    encoder: str
    # The sealed test split can never be served from here.
    split: Literal["validation"]
    rate_hz: int = Field(gt=0)
    horizon: int = Field(gt=0, le=200)
    history: int = Field(gt=0)
    columns: int = Field(gt=0)
    models: list[Option]
    actions: list[Option]
    seeds: list[int]
    camera: Camera
    training_recordings: int
    recordings: list[Recording] = Field(min_length=1)
    results: dict[str, Result]
    uses_actions: bool
    recomputed: bool
    largest_gap_to_scored_mm: float
    hashes: dict[str, str]


def folder():
    return Path(
        os.getenv("WORLD_MODELS_DIR", ROOT / ".local/world-models/table_center")
    )


def read(place=None):
    """The saved forecasts and their hash, or None twice if none exist.

    Reads the World Models page's folder unless given a study's own. Raises ValueError if the
    files are damaged.
    """
    try:
        raw = ((place or folder()) / "manifest.json").read_bytes()
    except FileNotFoundError:
        return None, None
    except OSError:
        raise ValueError("Saved forecasts cannot be read.") from None
    try:
        return Export.model_validate_json(raw), hashlib.sha256(raw).hexdigest()
    except ValidationError:
        raise ValueError("Saved forecasts are damaged.") from None


def file(name, place=None):
    """Contents and media type of one listed file, after checking its hash."""
    export, _ = read(place)
    listed = {
        f.name: f
        for r in (export.recordings if export else [])
        for f in (r.sheet, r.paths, r.maps)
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
