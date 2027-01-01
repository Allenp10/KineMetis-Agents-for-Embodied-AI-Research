"""Measure V-JEPA 2 speed and memory on this GPU. Prints one JSON object. Trains nothing."""

import argparse
import json
import time

import av
import numpy as np
import torch

from worldmodel.encoders import VJepa2, pool

LIMIT_MIB = 5000


def mib(value):
    return round(value / 2**20)


def speed(encoder, frames, sizes=(1, 8, 16, 32)):
    rows = []
    for size in sizes:
        batch = frames[torch.arange(size) % len(frames)]
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(10):
            start = time.perf_counter()
            encoder.encode(batch)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        rows.append(
            {
                "batch": size,
                "frames_per_second": round(size / float(np.median(times[2:])), 1),
                "peak_allocated_mib": mib(torch.cuda.max_memory_allocated()),
                "peak_reserved_mib": mib(torch.cuda.max_memory_reserved()),
            }
        )
    return rows


def agreement(a, b):
    """Lowest and mean cosine similarity per feature vector, raw and pooled to 8x8."""
    cosine = torch.nn.functional.cosine_similarity
    out = {}
    for label, x, y in (("16", a, b), ("8", pool(a, 8), pool(b, 8))):
        score = cosine(x, y, dim=-1)
        out[label] = [round(score.min().item(), 5), round(score.mean().item(), 5)]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("video")
    args = parser.parse_args()
    free, total = torch.cuda.mem_get_info()
    # A hard cap makes this script fail before it can starve the desktop.
    torch.cuda.set_per_process_memory_fraction(min(LIMIT_MIB * 2**20, free) / total)
    with av.open(args.video) as source:
        frames = np.stack(
            [f.to_ndarray(format="rgb24") for f in source.decode(video=0)]
        )
    frames = torch.from_numpy(frames)
    sample = frames[::10]
    result = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "free_mib_before": mib(free),
        "precision": {},
    }
    reference = None
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        encoder = VJepa2(args.model, dtype=dtype)
        tokens = encoder.encode(sample).float()
        reference = tokens if reference is None else reference
        alone = torch.cat([encoder.encode(f[None]).float() for f in sample])
        result["precision"][str(dtype).removeprefix("torch.")] = {
            "weights_mib": mib(torch.cuda.memory_allocated()),
            "finite": bool(torch.isfinite(tokens).all()),
            "min_mean_cosine_to_float32": agreement(tokens, reference),
            # Other frames in a batch must not change a frame's features.
            "min_mean_cosine_alone_vs_batch": agreement(tokens, alone),
            "speed": speed(encoder, frames),
        }
        del encoder
        torch.cuda.empty_cache()
    result["token_shape"] = list(reference.shape)
    result["bytes_per_frame_half"] = {
        str(g): g * g * reference.shape[-1] * 2 for g in (8, 16)
    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
