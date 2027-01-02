"""Save everything the World Models page shows. Trains nothing.

`build` rolls both versions out from every validation moment and writes the page's files. A
study calls it last. The command line only offers `camera`, which reads the camera's position
from the simulator once, so paths can be drawn on images.

Sliders on the page read these files. Nothing there starts a GPU job. They only show validation
recordings. For the repeat of a campaign, `build` writes paths without pictures, because nobody
should look at kept or test recordings. The controller checks the scores with those paths.

Action choices other than "recorded" have no measured outcome. They show what the model
predicts, which nobody has checked in the simulator.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from worldmodel.datasets import ENCODERS, describe

HORIZON = 25
ARMS = ("candidate", "baseline")
ACTIONS = {
    "recorded": "As recorded",
    "other": "From another moment",
    "hold": "Hold still",
    "half": "Half speed",
    "reverse": "Opposite direction",
    "open": "Gripper stays open",
}
UNIT = 0.0001  # paths are stored as whole tenths of a millimetre
EMPTY = -32768
COLUMNS = 10


def change(kind, future, before):
    """Edit raw future actions (n, steps, 7). before is the last executed action (n, 7)."""
    out = future.clone()
    if kind == "hold":
        out[..., :6] = 0
        out[..., 6] = before[:, None, 6]
    elif kind == "half":
        out[..., :6] *= 0.5
    elif kind == "reverse":
        out[..., :6] *= -1
    elif kind == "open":
        out[..., 6] = -1
    elif kind != "recorded":
        raise ValueError(f"Unknown action change: {kind}")
    return out


def pack(metres):
    """Metres to int16 tenths of a millimetre. Missing values become EMPTY."""
    scaled = np.round(np.asarray(metres, dtype=np.float64) / UNIT)
    if np.nanmax(np.abs(scaled)) >= -EMPTY:
        raise ValueError("A position is too large to store.")
    return np.where(np.isnan(scaled), EMPTY, scaled).astype("<i2")


def project(points, camera):
    """World points (n, 3) to pixel columns and rows of the upright image."""
    local = (np.asarray(points) - camera["position"]) @ np.array(camera["rotation"])
    focal = camera["size"] / 2 / np.tan(np.radians(camera["fovy"]) / 2)
    depth = -local[:, 2]
    half = camera["size"] / 2
    return np.stack(
        [half + focal * local[:, 0] / depth, half - focal * local[:, 1] / depth], axis=1
    )


def camera(args):
    from worldmodel.contract import Replayer
    from worldmodel.data import Demos

    demos, replayer, found = Demos(args.file), Replayer(args.bddl), {}
    for name in demos.names("validation"):
        demo = demos.load(name)
        replayer.load(demo["model_file"], demo["states"][0])
        sim = replayer.env.sim
        index = sim.model.camera_name2id("agentview")
        found[name] = {
            "position": np.round(sim.data.cam_xpos[index], 9).tolist(),
            "rotation": np.round(sim.data.cam_xmat[index].reshape(3, 3), 9).tolist(),
            "fovy": float(sim.model.cam_fovy[index]),
            "size": 256,
        }
    demos.close()
    first = next(iter(found.values()))
    if any(value != first for value in found.values()):
        raise SystemExit("The camera differs between recordings.")
    (Path(args.folder) / "camera.json").write_text(json.dumps(first))
    print(json.dumps({"recordings": len(found), "camera": first}))


class Colours:
    """Three main directions of the training features, after removing each patch's average."""

    def __init__(self, known):
        import torch

        self.middle = known.float().mean(0)
        width = known.shape[-1]
        total = torch.zeros(width, width, device=known.device, dtype=torch.float64)
        for part in known.split(256):
            flat = (part.float() - self.middle).flatten(0, 1).double()
            total += flat.T @ flat
        axes = torch.linalg.eigh(total)[1][:, -3:].flip(1).float()
        biggest = axes.abs().argmax(0)
        self.axes = axes * axes[biggest, range(3)].sign()
        sample = torch.cat([self.flat(p) for p in known[::5].split(256)]).flatten(0, 1)
        self.low = sample.quantile(0.02, dim=0)
        self.high = sample.quantile(0.98, dim=0)

    def flat(self, tokens):
        return (tokens.float() - self.middle) @ self.axes

    def __call__(self, tokens):
        scaled = (self.flat(tokens) - self.low) / (self.high - self.low)
        return (scaled.clamp(0, 1) * 255).round().byte().cpu().numpy()


def sheet(frames, path):
    from PIL import Image

    n, size = len(frames), frames.shape[1]
    rows = -(-n // COLUMNS)
    page = np.zeros((rows * size, COLUMNS * size, 3), np.uint8)
    for i, frame in enumerate(frames):
        y, x = divmod(i, COLUMNS)
        page[y * size : (y + 1) * size, x * size : (x + 1) * size] = frame
    Image.fromarray(page).save(path, "WEBP", quality=88, method=4)


def describe_file(path):
    raw = path.read_bytes()
    return {
        "name": path.name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def roll(model, read, data, rows, windows, room, history, colours=None):
    """Positions (n, HORIZON, 6) in metres and patch colours, NaN or 0 past the recording."""
    import torch

    from worldmodel.dynamics import mixed, rollout, span

    places = np.full((len(rows), HORIZON, 6), np.nan)
    maps = np.zeros((len(rows), HORIZON, 64, 3), np.uint8) if colours else None
    with torch.inference_mode():
        for begin in range(0, len(rows), 64):
            part = rows[begin : begin + 64].to(data.device)
            seen = data.tokens[span(part, 1 - history, 1)].float()
            told = windows[begin : begin + 64].float()
            with mixed(data.device):
                made = list(rollout(model, seen, told, HORIZON))
            for step, frame in enumerate(made):
                keep = room[begin : begin + 64] > step
                if not keep.any():
                    break
                frame = frame.float()
                places[begin : begin + 64, step][keep] = read(frame)[keep]
                if colours:
                    shown = colours(read.convert(frame))
                    maps[begin : begin + 64, step][keep] = shown[keep]
    return places, maps


def told(data, rows, history, kinds):
    """Scaled actions for each of these choices, as (rows, history - 1 + HORIZON, 7)."""
    import torch

    from worldmodel.dynamics import span

    last = len(data.tokens) - 1
    window = data.actions[span(rows, 1 - history, HORIZON).clamp(max=last)]
    donors = span(rows.roll(len(rows) // 2 + 1), 1 - history, HORIZON)
    made = {"recorded": window, "other": data.actions[donors.clamp(max=last)]}
    middle, spread = (
        data.scaling[k].to(data.device) for k in ("action_mean", "action_scale")
    )
    before = data.actions[rows - 1] * spread + middle
    past, future = window[:, : history - 1], window[:, history - 1 :]
    for kind in kinds:
        if kind not in made:
            edited = change(kind, future * spread + middle, before)
            made[kind] = torch.cat([past, (edited - middle) / spread], dim=1)
    return made


def encoder_colours(root, listing, encoder, device):
    """Patch colours from every training recording, in the position reader's scaling."""
    from worldmodel.dynamics import Data

    names = [n for n, r in listing["demos"].items() if r["split"] == "train"]
    data = Data(root, listing, encoder, names, device)
    data.scale(data.measure(len(names)))
    return Colours(data.tokens)


def same_as_scored(paths, scored, room):
    """Largest gap in millimetres between these forecasts and the ones that were scored."""
    worst = 0.0
    for h in (1, 5, 10, 25):
        gap = np.abs(paths[:, h - 1] - scored[h])
        if (np.isnan(gap[:, 0]) != (room < h)).any():
            raise ValueError("The windows differ from the scored ones.")
        worst = max(worst, 1000 * float(np.nanmax(gap)))
    return worst


def build(root, folder, target, job, about, tell=lambda *_, **__: None):
    """Write the files for one checked three-seed result. Returns the path of their list."""
    import torch

    from worldmodel.dynamics import rest, restore, starts
    from worldmodel.prepare import sha256

    made = target.with_name("partial-" + target.name)
    if made.exists():
        shutil.rmtree(made)
    made.mkdir(parents=True)
    results = json.loads((folder / "seeds.json").read_text())
    seeds_sha = sha256(folder / "seeds.json")
    checked = json.loads((folder / "seeds-checked.json").read_text())
    if checked["seeds_sha256"] != seeds_sha:
        raise ValueError("The result changed after it was rechecked.")
    listing = json.loads((folder / "data.json").read_text())
    versions, first, seeds = job["versions"], job["first"], results["seeds"]
    device = torch.device(about.device)
    page = listing["scored"] == "validation" and not about.kept
    kinds = [k for k in ACTIONS if page or k in ("recorded", "other")]
    checkpoints, seen, readers, worst, done = {}, [], [], 0.0, 0
    paths = maps = None
    for m, arm in enumerate(ARMS):
        version, colours = versions[arm], None
        if page:
            colours = encoder_colours(root, listing, version["encoder"], device)
        for s, seed in enumerate(seeds):
            rest(device, tell)
            model, data, read, measured, _ = restore(
                root, listing, folder, arm, seed, version, about.scale, device
            )
            checkpoints[f"{arm}-{seed}"] = sha256(folder / f"{arm}-{seed}.pt")
            if paths is None:
                rows = starts(data.lengths, 1, first)
                ends = np.cumsum(data.lengths)
                line = rows.numpy()
                room = ends[np.searchsorted(ends, line, side="right")] - 1 - line
                shape = (len(ARMS), len(seeds), len(kinds), len(rows), HORIZON, 6)
                paths = np.full(shape, np.nan)
                if page:
                    maps = np.zeros((*shape[:2], *shape[3:5], 64, 3), np.uint8)
            if not s:
                readers.append(measured)
            if page and not s:
                parts = data.tokens.split(256)
                seen.append(np.concatenate([colours(read.convert(p)) for p in parts]))
            windows = told(data, rows.to(device), version["history"], kinds)
            for a, kind in enumerate(kinds):
                shown = colours if kind == "recorded" else None
                paths[m, s, a], colour = roll(
                    model,
                    read,
                    data,
                    rows,
                    windows[kind],
                    room,
                    version["history"],
                    shown,
                )
                if shown:
                    maps[m, s] = colour
            # The page must show the same forecasts that were scored.
            pairs = {"recorded": arm} | ({} if m else {"other": "wrong_actions"})
            with np.load(folder / f"forecasts-{seed}.npz") as saved:
                for kind, way in pairs.items():
                    scored = {h: saved[f"{way}_{h}"] for h in (1, 5, 10, 25)}
                    mine = paths[m, s, kinds.index(kind)]
                    worst = max(worst, same_as_scored(mine, scored, room))
            done += 1
            tell("progress", step=done, steps=len(ARMS) * len(seeds))
    if worst > 0.5:
        raise ValueError("These forecasts do not match the scored ones.")
    recordings, base, offset = [], 0, 0
    for name, length in zip(data.names, data.lengths, strict=True):
        count = length - 1 - first
        part = slice(offset, offset + count)
        own = slice(base, base + length)
        if rows[offset] != base + first or rows[offset + count - 1] != own.stop - 2:
            raise ValueError("The start frames do not line up.")
        files = {"paths": made / f"{name}-paths.bin"}
        files["paths"].write_bytes(pack(paths[:, :, :, part]).tobytes())
        with np.load(root / "frames" / f"{name}.npz") as saved:
            actions = saved["actions"]
            if page:
                files["sheet"] = made / f"{name}.webp"
                sheet(saved["frames"], files["sheet"])
        if page:
            files["maps"] = made / f"{name}-maps.bin"
            files["maps"].write_bytes(
                b"".join(own_maps[own].tobytes() for own_maps in seen)
                + maps[:, :, part].tobytes()
            )
        bowl = data.positions[own, 3:]
        travelled = np.linalg.norm(bowl - bowl[0], axis=1) > 0.005
        recordings.append(
            {
                "name": name,
                "steps": length,
                "first_start": first,
                "starts": count,
                "pickup": int(travelled.argmax()),
                "positions": pack(data.positions[own]).tolist(),
                "readers": [pack(r[own]).tolist() for r in readers],
                "gripper": np.sign(actions[:, 6]).astype(int).tolist(),
                **{kind: describe_file(path) for kind, path in files.items()},
            }
        )
        base, offset = base + length, offset + count
    kept = ("windows", "candidate_mm", "baseline_mm")
    more = ("mean_lead_mm", "interval_over_recordings", "stays_still_mm", "reader_mm")
    models = []
    for arm in ARMS:
        label, words = describe(job["compare"], versions[arm])
        models.append({"id": arm, "label": label, "words": words} | versions[arm])
    manifest = {
        "format": 2,
        "synthetic": about.synthetic,
        "task": about.task,
        "benchmark": about.benchmark,
        "encoders": {k: ENCODERS[k].name for k in listing["encoders"]},
        "split": listing["scored"],
        "rate_hz": about.rate_hz,
        "horizon": HORIZON,
        "columns": COLUMNS,
        "compare": job["compare"],
        "main": job["main"],
        "seen_maps": len(seen),
        "models": models,
        "actions": [{"id": k, "label": ACTIONS[k]} for k in kinds],
        "seeds": seeds,
        "camera": json.loads((root / "camera.json").read_text()),
        "recordings": recordings,
        "results": {
            h: {k: block["bowl_moving"][k] for k in kept + more}
            | {
                part: {k: block[part][k] for k in kept}
                for part in ("bowl_still", "arm")
            }
            for h, block in results["horizons"].items()
        },
        "better": results["better"],
        "recomputed": True,
        "largest_gap_to_scored_mm": round(worst, 4),
        "hashes": {
            "demonstrations": listing["demonstrations_sha256"],
            **{f"encoder {k}": v for k, v in listing["encoders"].items()},
            "results": seeds_sha,
            **checkpoints,
        },
    }
    (made / "manifest.json").write_text(json.dumps(manifest))
    if target.exists():
        old = target.with_name("old-" + target.name)
        target.rename(old)
        made.rename(target)
        shutil.rmtree(old)
    else:
        made.rename(target)
    return target / "manifest.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("camera",))
    parser.add_argument("file")
    parser.add_argument("folder")
    parser.add_argument("--bddl", required=True)
    camera(parser.parse_args())


if __name__ == "__main__":
    main()
