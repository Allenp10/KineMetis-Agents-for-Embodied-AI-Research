"""A small made-up dataset, so the whole study can be tried without a GPU or downloads.

Every value is invented. A pretend arm follows its actions and carries a pretend bowl while the
gripper is closed. Features are smooth bumps at their positions plus noise. Nothing here says
anything about robots or about V-JEPA 2.
"""

import json

import numpy as np

from worldmodel.data import split_demos, split_digest
from worldmodel.prepare import sha256

WIDTH = 8
STEPS = 60
DEMOS = 53
STEP_M = 0.012


def recording(rng):
    """Actions, arm and bowl paths in metres. State t comes before action t."""
    turns = rng.uniform(-1, 1, (STEPS // 9 + 1, 3)).repeat(9, axis=0)[:STEPS]
    actions = np.zeros((STEPS, 7))
    actions[:, :3] = np.clip(turns + rng.normal(0, 0.1, (STEPS, 3)), -1, 1)
    closed = int(rng.integers(6, 12))
    actions[:, 3:6] = rng.normal(0, 0.1, (STEPS, 3))
    opened = closed + 20
    when = np.arange(STEPS)
    actions[:, 6] = np.where((when < closed) | (when >= opened), -1.0, 1.0)
    arm = np.zeros((STEPS, 3))
    arm[0] = rng.uniform(-0.05, 0.05, 3)
    for t in range(STEPS - 1):
        arm[t + 1] = np.clip(arm[t] + STEP_M * actions[t, :3], -0.15, 0.15)
    bowl = arm[np.clip(when, closed, opened)]
    return actions, arm, bowl


def features(rng, arm, bowl):
    line = (np.arange(16) + 0.5) / 16 * 2 - 1
    rows, columns = (v.reshape(-1) for v in np.meshgrid(line, line, indexing="ij"))
    out = rng.normal(0, 0.05, (len(arm), 256, WIDTH))
    for first, path in ((0, arm), (4, bowl)):
        scaled = path / 0.15
        away = (columns - scaled[:, :1]) ** 2 + (rows - scaled[:, 1:2]) ** 2
        bump = np.exp(-away / 0.18)
        out[..., first] += bump
        out[..., first + 1] += bump * scaled[:, 2:3]
        out[..., first + 2] += scaled[:, :1]
        out[..., first + 3] += scaled[:, 1:2]
    return out.astype(np.float16)


def write(root, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"demo_{i}" for i in range(DEMOS)]
    splits = split_demos(names)
    for kind in ("frames", "features"):
        (root / kind).mkdir(parents=True, exist_ok=True)
    demos = {}
    for split in ("train", "validation"):
        for name in splits[split]:
            actions, arm, bowl = recording(rng)
            source = root / "frames" / f"{name}.npz"
            target = root / "features" / f"{name}.npy"
            np.savez_compressed(source, actions=actions, arm=arm, bowl=bowl)
            np.save(target, features(rng, arm, bowl))
            demos[name] = {
                "split": split,
                "steps": STEPS,
                "frames_sha256": sha256(source),
                "features_sha256": sha256(target),
            }
    manifest = {
        "synthetic": True,
        "split_digest": split_digest(splits),
        "demos": demos,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
