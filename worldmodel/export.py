"""Save everything the World Models page shows. Trains only the small position readers.

    camera   read the camera's position from the simulator, so paths can be drawn on images
    build    roll every model out from every validation frame and write the page's files

Sliders on the page read these files. Nothing there starts a GPU job. Only validation
recordings are written. The test split is never opened.

Action choices other than "recorded" have no measured outcome. They show what the model
predicts, which nobody has checked in the simulator.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from worldmodel.datasets import DATASETS

HORIZON = 25
MODELS = {"real": "Real actions", "shuffled": "Shuffled actions"}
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


def describe(path):
    raw = path.read_bytes()
    return {
        "name": path.name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def roll(model, readers, data, rows, windows, room, scaling, colours=None):
    """Positions (n, HORIZON, 6) in metres and patch colours, NaN or 0 past the recording."""
    import torch

    from worldmodel.dynamics import HISTORY, mixed, rollout, span
    from worldmodel.readout import read

    centre, spread = scaling
    places = np.full((len(rows), HORIZON, 6), np.nan)
    maps = np.zeros((len(rows), HORIZON, 64, 3), np.uint8) if colours else None
    with torch.inference_mode():
        for begin in range(0, len(rows), 64):
            part = rows[begin : begin + 64].to(data.device)
            seen = data.tokens[span(part, 1 - HISTORY, 1)].float()
            with mixed(data.device):
                made = rollout(
                    model, seen, windows[begin : begin + 64].float(), HORIZON
                )
                made = list(made)
            for step, frame in enumerate(made):
                keep = room[begin : begin + 64] > step
                if not keep.any():
                    break
                frame = frame.float()
                guess = torch.stack([read(r, frame) for r in readers]).mean(0).double()
                guess = (guess * spread + centre).cpu().numpy()
                places[begin : begin + 64, step][keep] = guess[keep]
                if colours:
                    maps[begin : begin + 64, step][keep] = colours(frame)[keep]
    return places, maps


def build(root, folder, target, about, tell=lambda *_, **__: None):
    """Write the page's files for one checked three-seed result. Returns the manifest path."""
    import torch

    from worldmodel.dynamics import (
        HISTORY,
        Data,
        fit_readers,
        network,
        rest,
        span,
        starts,
    )
    from worldmodel.prepare import sha256
    from worldmodel.readout import read

    made = target.with_name("partial-" + target.name)
    if made.exists():
        shutil.rmtree(made)
    made.mkdir(parents=True)
    results = json.loads((folder / "seeds.json").read_text())
    seeds_sha = sha256(folder / "seeds.json")
    checked = json.loads((folder / "seeds-checked.json").read_text())
    if checked["seeds_sha256"] != seeds_sha:
        raise ValueError("The result changed after it was rechecked.")
    source = json.loads((root / "manifest.json").read_text())
    data = Data(root, about.device)
    readers, *scaling = fit_readers(data, about.scale, tell)
    with torch.inference_mode():
        now = torch.stack([read(r, data.tokens) for r in readers]).mean(0).double()
        reader = (now * scaling[1] + scaling[0]).cpu().numpy()
        colours = Colours(data.tokens[: data.count])
        seen_maps = np.concatenate([colours(p) for p in data.tokens.split(256)])
    lengths = data.lengths["validation"]
    rows = starts(lengths, 1) + data.count
    ends = data.count + np.cumsum(lengths)
    room = ends[np.searchsorted(ends, rows.numpy(), side="right")] - 1 - rows.numpy()
    here = rows.to(data.device)
    window = span(here, 1 - HISTORY, HORIZON).clamp(max=len(data.tokens) - 1)
    donors = here.roll(len(rows) // 2 + 1)
    middle, spread = data.action_scaling
    raw = data.actions[window] * spread + middle
    past, future, before = raw[:, :2], raw[:, 2:], raw[:, 1]
    windows = {"recorded": data.actions[window]}
    windows["other"] = data.actions[
        span(donors, 1 - HISTORY, HORIZON).clamp(max=len(data.tokens) - 1)
    ]
    for kind in ("hold", "half", "reverse", "open"):
        edited = torch.cat([past, change(kind, future, before)], dim=1)
        windows[kind] = (edited - middle) / spread
    paths = np.full(
        (len(MODELS), len(results["seeds"]), len(ACTIONS), len(rows), HORIZON, 6),
        np.nan,
    )
    maps = np.zeros(
        (len(MODELS), len(results["seeds"]), len(rows), HORIZON, 64, 3), np.uint8
    )
    checkpoints, worst = {}, 0.0
    for m, arm in enumerate(MODELS):
        for s, seed in enumerate(results["seeds"]):
            rest(data.device, tell)
            file = folder / f"{arm}-{seed}.pt"
            checkpoints[f"{arm}-{seed}"] = sha256(file)
            model = network(data, about.scale)
            state = torch.load(file, map_location=data.device, weights_only=True)
            model.load_state_dict(state["model"])
            model.eval()
            for a, kind in enumerate(ACTIONS):
                shown = colours if kind == "recorded" else None
                paths[m, s, a], colour = roll(
                    model, readers, data, rows, windows[kind], room, scaling, shown
                )
                if shown:
                    maps[m, s] = colour
            # The page must show the same forecasts that were scored.
            with np.load(folder / f"forecasts-{seed}.npz") as saved:
                pairs = [(arm, "recorded")]
                if arm == "real":
                    pairs.append(("real_wrong_actions", "other"))
                for label, kind in pairs:
                    for h in (1, 5, 10, 25):
                        gap = paths[m, s, list(ACTIONS).index(kind), :, h - 1]
                        gap = np.abs(gap - saved[f"{label}_{h}"])
                        if (np.isnan(gap[:, 0]) != (room < h)).any():
                            raise ValueError("The windows differ from the scored ones.")
                        worst = max(worst, float(np.nanmax(gap)) * 1000)
            tell(
                "progress",
                step=m * len(results["seeds"]) + s + 1,
                steps=len(paths) * len(results["seeds"]),
            )
    if worst > 0.5:
        raise ValueError("These forecasts do not match the scored ones.")
    recordings, base, offset = [], data.count, 0
    names = data.names[len(data.lengths["train"]) :]
    for name, length in zip(names, lengths, strict=True):
        if source["demos"][name]["split"] != "validation":
            raise ValueError("Only validation recordings may be shown.")
        count = length - HISTORY
        part = slice(offset, offset + count)
        own = slice(base, base + length)
        if (
            rows[offset] != base + HISTORY - 1
            or rows[offset + count - 1] >= base + length
        ):
            raise ValueError("The start frames do not line up.")
        with np.load(root / "frames" / f"{name}.npz") as saved:
            sheet(saved["frames"], made / f"{name}.webp")
            actions = saved["actions"]
        (made / f"{name}-paths.bin").write_bytes(pack(paths[:, :, :, part]).tobytes())
        (made / f"{name}-maps.bin").write_bytes(
            seen_maps[own].tobytes() + maps[:, :, part].tobytes()
        )
        bowl = data.positions[own, 3:]
        travelled = np.linalg.norm(bowl - bowl[0], axis=1) > 0.005
        recordings.append(
            {
                "name": name,
                "steps": length,
                "first_start": HISTORY - 1,
                "starts": count,
                "pickup": int(travelled.argmax()),
                "positions": pack(data.positions[own]).tolist(),
                "reader": pack(reader[own]).tolist(),
                "gripper": np.sign(actions[:, 6]).astype(int).tolist(),
                "sheet": describe(made / f"{name}.webp"),
                "paths": describe(made / f"{name}-paths.bin"),
                "maps": describe(made / f"{name}-maps.bin"),
            }
        )
        base, offset = base + length, offset + count
    manifest = {
        "format": 1,
        "synthetic": about.synthetic,
        "task": about.task,
        "benchmark": about.benchmark,
        "encoder": about.encoder,
        "split": "validation",
        "rate_hz": about.rate_hz,
        "horizon": HORIZON,
        "history": HISTORY,
        "columns": COLUMNS,
        "models": [{"id": k, "label": v} for k, v in MODELS.items()],
        "actions": [{"id": k, "label": v} for k, v in ACTIONS.items()],
        "seeds": results["seeds"],
        "camera": json.loads((root / "camera.json").read_text()),
        "training_recordings": len(data.lengths["train"]),
        "recordings": recordings,
        "results": {
            h: {
                k: block["bowl_moving"][k]
                for k in (
                    "windows",
                    "real_mm",
                    "shuffled_mm",
                    "mean_difference_mm",
                    "interval_over_demonstrations",
                    "stays_still_mm",
                    "reader_on_true_future_mm",
                )
            }
            | {
                part: {k: block[part][k] for k in ("windows", "real_mm", "shuffled_mm")}
                for part in ("bowl_still", "arm")
            }
            for h, block in results["horizons"].items()
        },
        "uses_actions": results["uses_actions_across_seeds"],
        "recomputed": True,
        "largest_gap_to_scored_mm": round(worst, 4),
        "hashes": {
            "demonstrations": source["demonstrations_sha256"],
            "encoder": source["encoder_sha256"],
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
    stages = parser.add_subparsers(dest="stage", required=True)
    one = stages.add_parser("camera")
    one.add_argument("file")
    one.add_argument("folder")
    one.add_argument("--bddl", required=True)
    two = stages.add_parser("build")
    two.add_argument("data", choices=sorted(DATASETS))
    two.add_argument("folder")
    two.add_argument("results")
    two.add_argument("output")
    args = parser.parse_args()
    if args.stage == "camera":
        return camera(args)
    about = DATASETS[args.data]
    if about.device == "cuda":
        from worldmodel.dynamics import limit_memory

        limit_memory()
    print(build(Path(args.folder), Path(args.results), Path(args.output), about))


if __name__ == "__main__":
    main()
