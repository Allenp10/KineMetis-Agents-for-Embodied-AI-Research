"""Render demonstrations from saved states and encode them. Trains nothing.

    render   one .npz per demonstration: upright frames, actions, arm and bowl positions
    encode   one .npy per demonstration: (steps, 256, 1024) V-JEPA 2 patch features
    check    recompute hashes and compare a sample of features with a fresh encoding

Frame t shows state t, before action t. Finished files are kept, so a stopped run can resume.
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


def encode(args):
    import torch

    from worldmodel.encoders import VJepa2

    demos = Demos(args.file)
    root = Path(args.output)
    names = development(demos)
    missing = [n for _, n in names if not (root / "frames" / f"{n}.npz").exists()]
    if missing:
        raise SystemExit(f"Render these first: {missing}")
    (root / "features").mkdir(exist_ok=True)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(5000 * 2**20, free) / total)
    encoder = VJepa2(args.model)
    started, count, records = time.perf_counter(), 0, {}
    hottest, paused, busy = 0.0, 0, 0.0
    for split, name in names:
        source, target = (
            root / "frames" / f"{name}.npz",
            root / "features" / f"{name}.npy",
        )
        with np.load(source) as saved:
            frames = torch.from_numpy(saved["frames"])
        if not target.exists():
            warm, waited = cool()
            hottest, paused = max(hottest, warm), paused + waited
            begun = time.perf_counter()
            parts = [encoder.encode(batch).cpu() for batch in frames.split(16)]
            busy += time.perf_counter() - begun
            # Computed in full precision. Only the stored copy is rounded.
            tokens = torch.cat(parts).to(torch.float16).numpy()
            if not np.isfinite(tokens).all():
                raise SystemExit(f"Features for {name} are not finite.")

            def write(path, tokens=tokens):
                with open(path, "wb") as out:
                    np.save(out, tokens)

            finish(target, write)
            count += len(frames)
            print(
                json.dumps({"demo": name, "gpu_c": warm, "paused_s": waited}),
                flush=True,
            )
        records[name] = {
            "split": split,
            "steps": len(frames),
            "frames_sha256": sha256(source),
            "features_sha256": sha256(target),
        }
    manifest = {
        "demonstrations_sha256": sha256(args.file),
        "encoder_sha256": sha256(Path(args.model) / "model.safetensors"),
        "split_digest": split_digest(demos.splits),
        "encoder_precision": "float32",
        "stored_precision": "float16",
        "image_size": SIZE,
        "frame_time": "frame t shows state t, before action t",
        "demos": records,
    }
    finish(
        root / "manifest.json", lambda p: p.write_text(json.dumps(manifest, indent=1))
    )
    print(
        json.dumps(
            {
                "encoded_frames": count,
                "seconds": round(time.perf_counter() - started, 1),
                "paused_seconds": paused,
                "frames_per_second_while_running": round(count / busy, 1)
                if busy
                else None,
                "hottest_before_a_demo_c": hottest,
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
            }
        )
    )


def check(args):
    import torch

    from worldmodel.encoders import VJepa2

    demos = Demos(args.file)
    root = Path(args.output)
    manifest = json.loads((root / "manifest.json").read_text())
    expected = {n for _, n in development(demos)}
    found = {p.stem for kind in ("frames", "features") for p in (root / kind).iterdir()}
    problems = (
        []
        if found == expected == set(manifest["demos"])
        else ["unexpected or missing files"]
    )
    if found & set(demos.splits["test"]):
        problems.append("a test demonstration was prepared")
    encoder = VJepa2(args.model)
    gaps, lowest, steps, largest = [], 1.0, 0, 0.0
    for name, record in manifest["demos"].items():
        source, target = (
            root / "frames" / f"{name}.npz",
            root / "features" / f"{name}.npy",
        )
        if [sha256(source), sha256(target)] != [
            record["frames_sha256"],
            record["features_sha256"],
        ]:
            problems.append(f"{name}: hash mismatch")
        features = np.load(target, mmap_mode="r")
        with np.load(source) as saved:
            frames, lengths = (
                saved["frames"],
                {len(saved[k]) for k in ("actions", "arm", "bowl")},
            )
            gaps.append(saved["image_gap"].tolist())
        if features.shape != (len(frames), 256, 1024) or lengths != {len(frames)}:
            problems.append(f"{name}: wrong shape")
        # One frame per demonstration, encoded alone rather than in its original batch.
        pick = len(frames) // 2
        fresh = encoder.encode(torch.from_numpy(frames[pick : pick + 1])).cpu()[0]
        saved_tokens = torch.from_numpy(np.array(features[pick])).float()
        score = (
            torch.nn.functional.cosine_similarity(fresh, saved_tokens, dim=-1)
            .min()
            .item()
        )
        lowest, steps = min(lowest, score), steps + len(frames)
        largest = max(largest, float(np.abs(features[pick]).max()))
    gaps = np.array(gaps)
    print(
        json.dumps(
            {
                "demos": len(manifest["demos"]),
                "frames": steps,
                "problems": problems,
                "lowest_cosine_to_fresh_encoding": round(lowest, 6),
                "largest_sampled_feature": round(largest, 1),
                "image_gap_same_step": [
                    round(float(v), 3) for v in (gaps[:, 0].mean(), gaps[:, 0].min())
                ],
                "image_gap_one_step_late": [
                    round(float(v), 3) for v in (gaps[:, 1].mean(), gaps[:, 1].max())
                ],
                "demos_matching_one_step_late": int((gaps[:, 1] < gaps[:, 0]).sum()),
            },
            indent=1,
        )
    )
    raise SystemExit(bool(problems))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("render", "encode", "check"))
    parser.add_argument("file")
    parser.add_argument("output")
    parser.add_argument("--bddl")
    parser.add_argument("--model")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    {"render": render, "encode": encode, "check": check}[args.stage](args)


if __name__ == "__main__":
    main()
