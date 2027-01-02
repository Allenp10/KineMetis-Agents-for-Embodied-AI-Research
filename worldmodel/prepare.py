"""Render demonstrations from saved states and encode them. Trains nothing.

    render   one .npz per demonstration: upright frames, actions, arm and bowl positions
    encode   run one encoder on those frames and on the extra pictures of `extra.py`
    check    recompute hashes and compare a sample of features with a fresh encoding

Recordings keep the full 16x16 grid of features. Extra pictures keep only the 8x8 averages that
the position reader uses. Each encoder writes a record of its files next to its own folder, so
adding one never touches another. Frame t shows state t, before action t. Finished files are
kept, so a stopped run can resume.
"""

import argparse
import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from worldmodel.data import Demos, split_digest
from worldmodel.datasets import ENCODERS

SIZE = 256


class Changed(ValueError):
    """A file or setting differs from the one that was recorded."""


class Diverged(ValueError):
    """Training produced invalid numbers."""


class Hot(RuntimeError):
    """The GPU did not cool down in time."""


def sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked(path, expected):
    """File contents, read once, so the bytes that are used are the bytes that were hashed."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise Changed(f"{Path(path).name} is missing.") from None
    if hashlib.sha256(raw).hexdigest() != expected:
        raise Changed(f"{Path(path).name} changed.")
    return io.BytesIO(raw)


def halve(frames):
    """Average 2x2 blocks, to compare 256-pixel renders with the stored 128-pixel images."""
    n, h, w, c = frames.shape
    return frames.reshape(n, h // 2, 2, w // 2, 2, c).mean(
        axis=(2, 4), dtype=np.float32
    )


def image_gap(stored, rendered):
    """Mean pixel error with stored[t] matched to rendered[t], then to rendered[t + 1]."""
    small, stored = halve(rendered), stored.astype(np.float32)
    same = np.abs(stored - small).mean()
    late = np.abs(stored[:-1] - small[1:]).mean()
    return [round(float(same), 3), round(float(late), 3)]


def finish(path, write):
    """Write beside the target, then rename, so a partial file never looks complete."""
    partial = path.with_name("partial-" + path.name)
    write(partial)
    partial.replace(path)


def temperature():
    query = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    done = subprocess.run(query, capture_output=True, text=True, timeout=20, check=True)
    return float(done.stdout.splitlines()[0])


def cool(
    read=temperature, sleep=time.sleep, hot=85, cold=75, limit=900, note=lambda _: None
):
    """Pause while the GPU is hot. Returns (temperature on arrival, seconds waited)."""
    first = now = read()
    waited = 0
    while now > cold and first >= hot:
        if waited >= limit:
            raise Hot(
                "The GPU stayed hot. Check the fans and close other programs that use it."
            )
        note(now)
        sleep(5)
        waited += 5
        now = read()
    return first, waited


def development(demos):
    return [(s, n) for s in ("train", "validation") for n in demos.names(s)]


def render(args):
    from worldmodel.contract import Replayer

    demos = Demos(args.file)
    folder = Path(args.output) / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    replayer = Replayer(args.bddl, SIZE, ["agentview"])
    for _, name in development(demos)[args.part :: args.parts]:
        path = folder / f"{name}.npz"
        if path.exists():
            continue
        started = time.perf_counter()
        demo = demos.load(name)
        replayer.load(demo["model_file"], demo["states"][0])
        frames = np.stack(
            [
                replayer.env.regenerate_obs_from_state(state)["agentview_image"][::-1]
                for state in demo["states"]
            ]
        )
        arm, bowl = replayer.positions(demo["states"])
        gap = image_gap(demo["obs"]["agentview_rgb"][()][:, ::-1], frames)
        arrays = {
            "frames": frames,
            "actions": demo["actions"],
            "arm": arm,
            "bowl": bowl,
            "image_gap": np.array(gap),
        }

        def write(target, arrays=arrays):
            np.savez_compressed(target, **arrays)

        finish(path, write)
        seconds = round(time.perf_counter() - started, 1)
        print(
            json.dumps({"demo": name, "steps": len(frames), "gap": gap, "s": seconds}),
            flush=True,
        )
    demos.close()


def note(path, record):
    """Write a record once. A later run may only confirm it."""
    if path.exists():
        found = json.loads(path.read_text())
        # Older records hold more, such as the hashes of the first encoder's features.
        for name, demo in record["demos"].items():
            kept = found["demos"].get(name)
            same = (
                kept == demo if isinstance(demo, str) else demo.items() <= kept.items()
            )
            if not same:
                raise SystemExit(f"{name} differs from {path.name}.")
        if set(found["demos"]) != set(record["demos"]):
            raise SystemExit(f"{path.name} lists other recordings.")
        return
    finish(path, lambda part: part.write_text(json.dumps(record, indent=1)))


def describe(args, root):
    """Record which frames exist, before any encoder runs on them."""
    demos = Demos(args.file)
    names = development(demos)
    records = {}
    for split, name in names:
        source = root / "frames" / f"{name}.npz"
        if not source.exists():
            raise SystemExit(f"Render {name} first.")
        with np.load(source) as saved:
            steps = len(saved["actions"])
        records[name] = {
            "split": split,
            "steps": steps,
            "frames_sha256": sha256(source),
        }
    note(
        root / "manifest.json",
        {
            "demonstrations_sha256": sha256(args.file),
            "split_digest": split_digest(demos.splits),
            "image_size": SIZE,
            "frame_time": "frame t shows state t, before action t",
            "demos": records,
        },
    )
    extra = {
        n: root / "extra" / "frames" / f"{n}.npz" for s, n in names if s == "train"
    }
    missing = [n for n, path in extra.items() if not path.exists()]
    if missing:
        raise SystemExit(f"Make the extra pictures of these first: {missing}")
    note(
        root / "extra.json",
        {
            "manifest_sha256": sha256(root / "manifest.json"),
            "demos": {n: sha256(path) for n, path in extra.items()},
        },
    )
    return json.loads((root / "manifest.json").read_text())["demos"], list(extra)


def weights(args):
    """The folder of an encoder's weights, if they are the ones that the settings name."""
    about = ENCODERS[args.encoder]
    folder = Path(args.models) / about.weights
    if sha256(folder / "model.safetensors") != about.sha256:
        raise SystemExit("These are not the weights that the settings name.")
    return folder


def encode(args):
    import torch

    from worldmodel.encoders import MODELS, pool

    root, about = Path(args.output), ENCODERS[args.encoder]
    model = weights(args)
    demos, extra = describe(args, root)
    cuda = args.device == "cuda"
    if cuda:
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(5000 * 2**20, free) / total)
    encoder = MODELS[args.encoder](model, args.device)
    made = {"demos": {}, "extra": {}}
    for part, names, base in (
        ("demos", demos, root),
        ("extra", extra, root / "extra"),
    ):
        (base / about.folder).mkdir(exist_ok=True)
        for name in names:
            target = base / about.folder / f"{name}.npy"
            if not target.exists():
                warm, waited = cool() if cuda else (None, 0)
                with np.load(base / "frames" / f"{name}.npz") as saved:
                    frames = torch.from_numpy(saved["frames"])
                begun = time.perf_counter()
                done = [encoder.encode(batch).cpu() for batch in frames.split(16)]
                busy = time.perf_counter() - begun
                # Computed in full precision. Only the stored copy is rounded.
                tokens = torch.cat(done)
                tokens = pool(tokens, 8) if part == "extra" else tokens
                tokens = tokens.to(torch.float16).numpy()
                if not np.isfinite(tokens).all():
                    raise SystemExit(f"Features for {name} are not finite.")

                def write(path, tokens=tokens):
                    with open(path, "wb") as out:
                        np.save(out, tokens)

                finish(target, write)
                told = {"part": part, "demo": name, "gpu_c": warm, "paused_s": waited}
                told["frames_per_second"] = round(len(frames) / busy, 1)
                print(json.dumps(told), flush=True)
            made[part][name] = sha256(target)
    # The first encoder's hashes were also kept with the frames.
    for name, sha in made["demos"].items():
        if args.encoder == "vjepa2" and sha != demos[name].get("features_sha256", sha):
            raise SystemExit(f"The saved features of {name} changed.")
    record = {
        "manifest_sha256": sha256(root / "manifest.json"),
        "encoder_sha256": about.sha256,
        "encoder_precision": "float32",
        "stored_precision": "float16",
        **made,
    }
    finish(
        root / f"{about.folder}.json",
        lambda p: p.write_text(json.dumps(record, indent=1)),
    )


def check(args):
    import torch

    from worldmodel.data import listing
    from worldmodel.encoders import MODELS, pool

    root, about = Path(args.output), ENCODERS[args.encoder]
    known = listing(root, [args.encoder])
    sealed = set(Demos(args.file).splits["test"])
    encoder = MODELS[args.encoder](weights(args), args.device)
    problems, lowest, largest, count, gaps = [], 1.0, 0.0, 0, []
    for part, base in (("demos", root), ("extra", root / "extra")):
        places = {"frames": "npz", about.folder: "npy"}
        for folder, end in places.items():
            found = {p.name for p in (base / folder).iterdir()}
            if found != {f"{n}.{end}" for n in known[part]}:
                problems.append(f"{part}: unexpected or missing {folder}")
        if sealed & set(known[part]):
            problems.append(f"{part}: a test demonstration was prepared")
        for name, record in known[part].items():
            source = checked(base / "frames" / f"{name}.npz", record["frames"])
            file = checked(
                base / about.folder / f"{name}.npy", record["features"][args.encoder]
            )
            features = np.load(file)
            with np.load(source) as saved:
                frames = saved["frames"]
                lengths = {len(saved[k]) for k in ("arm", "bowl")}
                if part == "demos":
                    gaps.append(saved["image_gap"].tolist())
            cells = 256 if part == "demos" else 64
            if features.shape[:2] != (len(frames), cells) or lengths != {len(frames)}:
                problems.append(f"{part}: {name} has the wrong shape")
            # One frame each, encoded alone rather than in its original batch.
            pick = len(frames) // 2
            fresh = encoder.encode(torch.from_numpy(frames[pick : pick + 1])).cpu()
            fresh = (fresh if part == "demos" else pool(fresh, 8))[0]
            stored = torch.from_numpy(features[pick]).float()
            score = torch.nn.functional.cosine_similarity(fresh, stored, dim=-1)
            lowest, count = min(lowest, score.min().item()), count + len(frames)
            largest = max(largest, float(np.abs(features[pick]).max()))
    gaps = np.array(gaps)
    report = {
        "recordings": len(known["demos"]),
        "recordings_with_extra_pictures": len(known["extra"]),
        "pictures": count,
        "problems": problems,
        "lowest_cosine_to_fresh_encoding": round(lowest, 6),
        "largest_sampled_feature": round(largest, 1),
        "image_gap_same_step": round(float(gaps[:, 0].mean()), 3),
        "image_gap_one_step_late": round(float(gaps[:, 1].mean()), 3),
        "recordings_matching_one_step_late": int((gaps[:, 1] < gaps[:, 0]).sum()),
    }
    print(json.dumps(report, indent=1))
    raise SystemExit(bool(problems))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("render", "encode", "check"))
    parser.add_argument("file")
    parser.add_argument("output")
    parser.add_argument("--bddl")
    parser.add_argument("--models", help="folder that holds the downloaded encoders")
    parser.add_argument(
        "--encoder", choices=[k for k, e in ENCODERS.items() if e.weights]
    )
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    {"render": render, "encode": encode, "check": check}[args.stage](args)


if __name__ == "__main__":
    main()
