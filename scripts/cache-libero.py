"""Download public model data only after the operator runs setup-libero.sh."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

BASE = Path(__file__).resolve().parents[1] / ".libero"
POLICY = "lerobot/smolvla_libero"
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def main():
    pins = json.loads((BASE.parent / "configs/libero-assets.json").read_text())
    revisions = {}
    for repo in (POLICY, VLM):
        commit = pins[repo]
        revisions[repo] = commit
        snapshot_download(
            repo,
            revision=commit,
            token=False,
            local_dir=BASE / "smolvla_libero" if repo == POLICY else None,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
        )
        if repo == VLM:
            ref = (
                BASE / "cache/hub" / ("models--" + VLM.replace("/", "--")) / "refs/main"
            )
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(commit)
    model = BASE / "smolvla_libero"
    config = json.loads((model / "config.json").read_text())
    if config.get("vlm_model_name") != VLM:
        raise ValueError("Review the changed vision model dependency before proceeding")
    with (model / "model.safetensors").open("rb") as f:
        revisions["policy_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    revisions["config_sha256"] = hashlib.sha256(
        (model / "config.json").read_bytes()
    ).hexdigest()
    if any(pins[key] != value for key, value in revisions.items()):
        raise ValueError("Unexpected local policy or configuration checksum")
    (BASE / "assets.json").write_text(json.dumps(revisions, indent=2))
    (BASE / "revision.txt").write_text(revisions[POLICY])


if __name__ == "__main__":
    main()
