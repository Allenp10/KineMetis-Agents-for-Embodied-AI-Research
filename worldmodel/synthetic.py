"""Small made-up recordings, so a whole study can run in minutes without a GPU.

    practice         an arm follows its actions and carries the bowl, so actions should help
    practice_random  the same motion, but the saved actions are unrelated random numbers

The first has a known answer, and so does the second: no improvement. Nothing here says
anything about a real robot.
"""

import json
from pathlib import Path

import numpy as np

from worldmodel.data import split_demos, split_digest
from worldmodel.export import project
from worldmodel.prepare import finish, sha256

RECORDINGS, STEPS, WIDTH, SIZE = 34, 66, 16, 64
REACH = 0.25  # metres from the middle of the table to the edge of the image
CAMERA = {
    "position": [0.0, 0.0, 2.0],
    "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "fovy": 15.0,
    "size": SIZE,
}


def motion(rng):
    """One recording: reach the bowl, grip it, carry it, let go and move on."""
    bowl_at = np.array([*rng.uniform(-0.12, 0.12, 2), 0.02])
    arm = [np.array([*rng.uniform(-0.15, 0.15, 2), 0.15])]
    bowl, actions, held, wanted, left = [bowl_at], [], False, None, 0
    carry = int(rng.integers(16, 22))
    for _ in range(STEPS - 1):
        gap = bowl[-1] - arm[-1]
        if not held and carry and np.linalg.norm(gap) < 0.012:
            held, left = True, 0
        if not held and carry:
            wanted = gap / max(np.abs(gap).max(), 0.01)
        elif left == 0:
            # A new direction at random times. Only the actions say when and where.
            wanted, left = rng.uniform(-1, 1, 3), int(rng.integers(3, 8))
            edge = np.abs(arm[-1][:2]) > 0.18
            wanted[:2][edge] = -np.sign(arm[-1][:2][edge])
            wanted[2] = np.clip(
                wanted[2], *((0, 1) if arm[-1][2] < 0.05 else (-1, 0.3))
            )
            # Full speed on one axis, so no step is near the 5 mm that counts as moving.
            wanted /= np.abs(wanted).max()
        left = max(0, left - 1)
        move = np.clip(wanted, -1, 1)
        actions.append([*move, 0, 0, 0, 1.0 if held else -1.0])
        arm.append(arm[-1] + 0.012 * move)
        bowl.append(bowl[-1] + (0.012 * move if held else 0))
        if held:
            carry -= 1
            held = carry > 0
    actions.append([0] * 6 + [1.0 if held else -1.0])
    return np.array(actions), np.array(arm), np.array(bowl)


def bump(points, spots, width):
    flat = points[:, None, :2] / REACH - spots
    return np.exp(-(flat**2).sum(-1) / (2 * width**2))


def features(arm, bowl, texture, rng):
    """Patch features on a 16x16 grid: both positions, a picture of them, fixed texture."""
    line = (np.arange(16) + 0.5) / 8 - 1
    spots = np.stack(np.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)
    shown = np.stack([bump(arm, spots, 0.3), bump(bowl, spots, 0.3)], axis=-1)
    # Written out plainly in every patch, so a tiny network can learn the motion quickly.
    known = np.hstack([arm, bowl])[:, None] / REACH
    known = np.broadcast_to(known, (len(arm), 256, 6))
    still = np.broadcast_to(texture, (len(arm), 256, WIDTH - 8))
    made = np.concatenate([known, shown, still], axis=-1)
    return (made + rng.normal(0, 0.01, made.shape)).astype(np.float16)


def images(arm, bowl):
    """Grey pictures with a blue dot for the arm and an orange one for the bowl."""
    rows, columns = np.mgrid[0:SIZE, 0:SIZE]
    frames = np.full((len(arm), SIZE, SIZE, 3), 60, np.uint8)
    for points, colour in ((bowl, (217, 138, 31)), (arm, (80, 130, 230))):
        for frame, (x, y) in zip(frames, project(points, CAMERA), strict=True):
            frame[(columns - x) ** 2 + (rows - y) ** 2 < 14] = colour
    return frames


def write(root, kind):
    """Write the dataset unless this version exists. One kind always gives the same numbers."""
    root = Path(root)
    made = root / "manifest.json"
    version = sha256(__file__)
    if made.exists() and json.loads(made.read_text()).get("generator") == version:
        return
    # Nothing may be read from a half-replaced dataset.
    made.unlink(missing_ok=True)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "features").mkdir(exist_ok=True)
    splits = split_demos([f"demo_{i}" for i in range(RECORDINGS)])
    texture = np.random.default_rng(99).normal(0, 0.3, (256, WIDTH - 8))
    records = {}
    for split in ("train", "validation"):
        for name in splits[split]:
            rng = np.random.default_rng([2027, int(name[5:])])
            actions, arm, bowl = motion(rng)
            tokens = features(arm, bowl, texture, rng)
            if kind == "practice_random":
                actions = rng.uniform(-1, 1, actions.shape)
                actions[:, 6] = np.sign(actions[:, 6])
            frames = root / "frames" / f"{name}.npz"
            saved = {"frames": images(arm, bowl), "actions": actions}
            saved |= {"arm": arm, "bowl": bowl}
            finish(frames, lambda part, saved=saved: np.savez_compressed(part, **saved))
            target = root / "features" / f"{name}.npy"

            def store(part, tokens=tokens):
                with open(part, "wb") as out:
                    np.save(out, tokens)

            finish(target, store)
            records[name] = {
                "split": split,
                "steps": STEPS,
                "frames_sha256": sha256(frames),
                "features_sha256": sha256(target),
            }
    (root / "camera.json").write_text(json.dumps(CAMERA))
    manifest = {
        "generator": version,
        "demonstrations_sha256": "0" * 64,
        "encoder_sha256": "0" * 64,
        "split_digest": split_digest(splits),
        "demos": records,
    }
    # Last, so a partly written dataset is never mistaken for a finished one.
    finish(made, lambda part: part.write_text(json.dumps(manifest)))
