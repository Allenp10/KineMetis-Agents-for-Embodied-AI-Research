"""Small made-up recordings, so a whole study can run in minutes without a GPU.

    practice         an arm follows its actions and carries the bowl, so actions should help
    practice_random  the same motion, but the saved actions are unrelated random numbers

Each kind has a second set, for repeating the best try of a campaign. It is made in the same way
from other random numbers. The test recordings of a set are not written with it. `unseal` writes
them. For the sets that studies use, only the job of that name calls it.

There are two made-up encoders. "sharp" shows where things are. "blurred" shows it with a large
error in every frame, so a model that uses it should predict worse. So three comparisons have a
known answer, and one of them is no improvement. Nothing here says anything about a real robot.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from worldmodel.data import split_demos, split_digest
from worldmodel.datasets import DATASETS, ENCODERS
from worldmodel.export import project
from worldmodel.prepare import finish, sha256

RECORDINGS, STEPS, WIDTH, SIZE, PICTURES = 34, 66, 16, 64, 20
BLUR = 0.15  # a typical error, as a share of REACH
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


def features(arm, bowl, texture, rng, blur=0.0):
    """Patch features on a 16x16 grid: both positions, a picture of them, fixed texture."""
    if blur:
        # One error for the whole frame, so averaging over patches cannot remove it.
        arm, bowl = (p + rng.normal(0, blur * REACH, p.shape) for p in (arm, bowl))
    line = (np.arange(16) + 0.5) / 8 - 1
    spots = np.stack(np.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)
    shown = np.stack([bump(arm, spots, 0.3), bump(bowl, spots, 0.3)], axis=-1)
    # Written out plainly in every patch, so a tiny network can learn the motion quickly.
    known = np.hstack([arm, bowl])[:, None] / REACH
    known = np.broadcast_to(known, (len(arm), 256, 6))
    still = np.broadcast_to(texture, (len(arm), 256, WIDTH - 8))
    made = np.concatenate([known, shown, still], axis=-1)
    return (made + rng.normal(0, 0.01, made.shape)).astype(np.float16)


def scattered(rng):
    """Positions for extra pictures, like the ones that recordings contain."""
    arm = np.column_stack(
        [rng.uniform(-0.2, 0.2, (PICTURES, 2)), rng.uniform(0, 0.2, PICTURES)]
    )
    bowl = np.column_stack(
        [rng.uniform(-0.2, 0.2, (PICTURES, 2)), np.full(PICTURES, 0.02)]
    )
    bowl[::2] = arm[::2]  # Held in every second picture.
    return arm, bowl


def images(arm, bowl):
    """Grey pictures with a blue dot for the arm and an orange one for the bowl."""
    rows, columns = np.mgrid[0:SIZE, 0:SIZE]
    frames = np.full((len(arm), SIZE, SIZE, 3), 60, np.uint8)
    for points, colour in ((bowl, (217, 138, 31)), (arm, (80, 130, 230))):
        for frame, (x, y) in zip(frames, project(points, CAMERA), strict=True):
            frame[(columns - x) ** 2 + (rows - y) ** 2 < 14] = colour
    return frames


def store(path, tokens):
    def save(part):
        with open(part, "wb") as out:
            np.save(out, tokens)

    finish(path, save)
    return sha256(path)


def keep(path, **saved):
    finish(path, lambda part: np.savez_compressed(part, **saved))
    return sha256(path)


BLURS = {"sharp": 0.0, "blurred": BLUR}


def splits():
    return split_demos([f"demo_{i}" for i in range(RECORDINGS)])


class Maker:
    """Makes single recordings. Each depends only on the kind of set and on its own number."""

    def __init__(self, root, kind, streams=None):
        self.root = Path(root)
        self.random = kind.startswith("practice_random")
        # The two sets of a kind share no random number.
        self.streams = streams or (
            (2029, 2030) if DATASETS[kind].kept else (2027, 2028)
        )
        self.texture = np.random.default_rng(99).normal(0, 0.3, (256, WIDTH - 8))

    def recording(self, name):
        """Write one recording. Returns its hashes and the numbers to draw its pictures with."""
        number = int(name[5:])
        rng = np.random.default_rng([self.streams[0], number])
        actions, arm, bowl = motion(rng)
        tokens = features(arm, bowl, self.texture, rng)
        if self.random:
            actions = rng.uniform(-1, 1, actions.shape)
            actions[:, 6] = np.sign(actions[:, 6])
        frames = keep(
            self.root / "frames" / f"{name}.npz",
            frames=images(arm, bowl),
            actions=actions,
            arm=arm,
            bowl=bowl,
        )
        # Separate draws, so the first encoder's numbers never depend on the second.
        other = np.random.default_rng([self.streams[1], number])
        made = {}
        for encoder, blur in BLURS.items():
            mine = features(arm, bowl, self.texture, other, blur) if blur else tokens
            file = self.root / ENCODERS[encoder].folder / f"{name}.npy"
            made[encoder] = store(file, mine)
        return frames, made, other

    def pictures(self, name, rng):
        arm, bowl = scattered(rng)
        base, made = self.root / "extra", {}
        frames = keep(
            base / "frames" / f"{name}.npz",
            frames=images(arm, bowl),
            arm=arm,
            bowl=bowl,
        )
        for encoder, blur in BLURS.items():
            cells = features(arm, bowl, self.texture, rng, blur).astype(np.float32)
            cells = cells.reshape(PICTURES, 8, 2, 8, 2, WIDTH).mean((2, 4))
            cells = cells.reshape(PICTURES, 64, WIDTH).astype(np.float16)
            file = base / ENCODERS[encoder].folder / f"{name}.npy"
            made[encoder] = store(file, cells)
        return frames, made


def unseal(root, kind, streams=None):
    """Write the test recordings of a set into root. Returns them as `data.listing` does."""
    maker, made = Maker(root, kind, streams), {}
    for name in splits()["test"]:
        frames, found, _ = maker.recording(name)
        made[name] = {"split": "test", "steps": STEPS, "frames": frames}
        made[name]["features"] = found
    return made


def write(root, kind, streams=None):
    """Write a set unless this version exists. One kind always gives the same numbers."""
    root = Path(root)
    made = root / "manifest.json"
    version = sha256(__file__)
    if made.exists() and json.loads(made.read_text()).get("generator") == version:
        return
    # Nothing may be read from a half-replaced dataset.
    made.unlink(missing_ok=True)
    folders = {k: ENCODERS[k].folder for k in BLURS}
    for folder in ("frames", *folders.values()):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / "extra" / folder).mkdir(parents=True, exist_ok=True)
    maker, parts = Maker(root, kind, streams), splits()
    records, pictures = {}, {}
    hashes = {k: {"demos": {}, "extra": {}} for k in BLURS}
    for split in ("train", "validation"):
        for name in parts[split]:
            frames, found, rng = maker.recording(name)
            records[name] = {"split": split, "steps": STEPS, "frames_sha256": frames}
            for encoder, sha in found.items():
                hashes[encoder]["demos"][name] = sha
            if split != "train":
                continue
            pictures[name], found = maker.pictures(name, rng)
            for encoder, sha in found.items():
                hashes[encoder]["extra"][name] = sha
    (root / "camera.json").write_text(json.dumps(CAMERA))
    manifest = {
        "generator": version,
        "demonstrations_sha256": "0" * 64,
        "split_digest": split_digest(parts),
        "demos": records,
    }
    text = json.dumps(manifest)
    mine = {"manifest_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (root / "extra.json").write_text(json.dumps(mine | {"demos": pictures}))
    for encoder, folder in folders.items():
        record = mine | {"encoder_sha256": "0" * 64} | hashes[encoder]
        (root / f"{folder}.json").write_text(json.dumps(record))
    # Last, so a partly written dataset is never mistaken for a finished one.
    finish(made, lambda part: part.write_text(text))
