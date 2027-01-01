"""LIBERO demonstrations: loading, whole-demonstration splits and alignment checks.

LIBERO stores states[t] from before action t, but images and arm readings from after it.
Everything here uses states as the single source of time: state t, action t, state t + 1.
"""

import hashlib
import random

import numpy as np

SPLITS = (("train", 0.70), ("validation", 0.15), ("test", 0.15))


class SealedSplit(RuntimeError):
    """Raised when development code asks for test demonstrations."""


def split_demos(names, seed=0):
    """Assign whole demonstrations to splits. The result ignores input order."""
    ordered = sorted(set(names))
    if len(ordered) != len(names) or len(ordered) < 3:
        raise ValueError("Need at least three uniquely named demonstrations.")
    random.Random(seed).shuffle(ordered)
    held = max(1, round(len(ordered) * SPLITS[1][1]))
    sealed = max(1, round(len(ordered) * SPLITS[2][1]))
    cut = len(ordered) - held - sealed
    return {
        "train": sorted(ordered[:cut]),
        "validation": sorted(ordered[cut : cut + held]),
        "test": sorted(ordered[cut + held :]),
    }


def split_digest(splits):
    text = "\n".join(f"{k}:{','.join(v)}" for k, v in sorted(splits.items()))
    return hashlib.sha256(text.encode()).hexdigest()


class Demos:
    """Read-only access to one LIBERO file. Test demonstrations stay sealed."""

    def __init__(self, path, seed=0):
        import h5py

        self.file = h5py.File(path, "r")
        self.data = self.file["data"]
        self.splits = split_demos(list(self.data), seed)

    def names(self, split):
        if split == "test":
            raise SealedSplit("The test split is sealed during M1.")
        return self.splits[split]

    def load(self, name):
        if name in self.splits["test"]:
            raise SealedSplit("The test split is sealed during M1.")
        group = self.data[name]
        return {
            "states": group["states"][()],
            "actions": group["actions"][()],
            "model_file": group.attrs["model_file"],
            "obs": {k: group["obs"][k] for k in group["obs"]},
        }

    def close(self):
        self.file.close()


def best_shift(recorded, simulated, shifts=(-1, 0, 1, 2)):
    """Mean distance between recorded[t] and simulated[t + shift] for each shift."""
    recorded, simulated = np.asarray(recorded), np.asarray(simulated)
    if recorded.shape != simulated.shape:
        raise ValueError("Series must have the same shape.")
    errors = {}
    for shift in shifts:
        start, stop = max(0, -shift), len(recorded) - max(0, shift)
        gap = recorded[start:stop] - simulated[start + shift : stop + shift]
        errors[shift] = float(np.linalg.norm(gap, axis=-1).mean())
    return min(errors, key=errors.get), errors


def moving_windows(positions, horizon, threshold=0.005):
    """True where the object travels more than threshold metres within the window.

    Path length is used, so an object that moves and returns still counts.
    """
    positions = np.asarray(positions)
    if horizon < 1 or len(positions) <= horizon:
        return np.zeros(0, dtype=bool)
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    total = np.concatenate([[0.0], np.cumsum(steps)])
    return (total[horizon:] - total[:-horizon]) > threshold
