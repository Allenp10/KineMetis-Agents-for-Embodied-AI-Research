"""Cache the public simulation scene files required by hf-libero."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

BASE = Path(__file__).resolve().parents[1] / ".libero"
REPO = "lerobot/libero-assets"


def main():
    target = BASE / "scenes"
    revision = json.loads((BASE.parent / "configs/libero-assets.json").read_text())[
        REPO
    ]
    snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        revision=revision,
        token=False,
        local_dir=target,
        max_workers=8,
    )
    folders = [
        "articulated_objects",
        "stable_scanned_objects",
        "turbosquid_objects",
        "stable_hope_objects",
        "scenes",
    ]
    if not all((target / name).is_dir() for name in folders):
        raise ValueError("Review LIBERO assets layout")
    (BASE / "scenes.json").write_text(
        json.dumps(dict(revision=revision, folders=folders))
    )


if __name__ == "__main__":
    main()
