"""Compare how well 8x8 and 16x16 patch grids locate the bowl. Trains small readers only.

Rule fixed before the first run: keep 8x8 unless its bowl error after pickup is at least
2 mm higher than 16x16 on validation demonstrations, for the attention reader.

Two readers are used, so the answer does not rest on one method:
    attention  a small network with the same parameter count on both grids, three seeds
    ridge      closed-form linear regression on every patch, strength chosen inside training
Validation data is scored once at the end. It never selects a setting or a stopping point.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worldmodel.encoders import pool
from worldmodel.prepare import cool, finish, sha256, temperature

GRIDS = (8, 16)
SEEDS = (0, 1, 2)
UPDATES = 2000
BATCH = 256
MARGIN_MM = 2.0
PICKED_UP = 0.005


class Reader(nn.Module):
    """Attention over patches with fixed 2D coordinates, then arm and bowl positions."""

    def __init__(self, width=1024, size=128, heads=4, outputs=6):
        super().__init__()
        self.inputs = nn.Linear(width, size)
        self.place = nn.Linear(2, size)
        self.score = nn.Sequential(nn.GELU(), nn.Linear(size, heads))
        self.head = nn.Sequential(
            nn.Linear(heads * (size + 2), 256), nn.GELU(), nn.Linear(256, outputs)
        )

    def forward(self, tokens):
        side = round(tokens.shape[1] ** 0.5)
        line = (torch.arange(side, device=tokens.device) + 0.5) / side * 2 - 1
        spots = torch.stack(torch.meshgrid(line, line, indexing="ij"), -1).reshape(
            -1, 2
        )
        x = self.inputs(tokens) + self.place(spots)
        weights = self.score(x).softmax(dim=1)
        values = torch.cat([x, spots.expand(len(x), -1, -1)], dim=-1)
        return self.head(torch.einsum("bnh,bnd->bhd", weights, values).flatten(1))


def fit_reader(tokens, targets, rows, seed, updates=UPDATES):
    torch.manual_seed(seed)
    model = Reader(tokens.shape[-1]).to(tokens.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1e-3, total_steps=updates)
    # The same seed draws the same batches for both grids.
    draw = torch.Generator().manual_seed(seed)
    for _ in range(updates):
        pick = rows[torch.randint(len(rows), (BATCH,), generator=draw)].to(
            tokens.device
        )
        loss = nn.functional.mse_loss(model(tokens[pick].float()), targets[pick])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def read(model, tokens):
    return torch.cat([model(part.float()) for part in tokens.split(256)])


def gram(tokens):
    """Inner products between flattened frames, built in blocks to limit memory."""
    flat = tokens.flatten(1)
    rows = []
    for part in flat.split(256):
        left = part.float()
        rows.append(
            torch.cat([left @ other.float().T for other in flat.split(256)], dim=1)
        )
    return torch.cat(rows).double() / flat.shape[1]


def ridge(kernel, targets, fit, ask, strength):
    """Kernel ridge with an intercept. Centring uses the fitted rows only."""
    inner, cross = kernel[fit][:, fit], kernel[ask][:, fit]
    column = inner.mean(0)
    centred = inner - column - column[:, None] + inner.mean()
    crossed = cross - column - cross.mean(1, keepdim=True) + inner.mean()
    middle = targets[fit].mean(0)
    eye = torch.eye(len(fit), dtype=kernel.dtype, device=kernel.device)
    weights = torch.linalg.solve(
        centred + strength * centred.diagonal().mean() * eye, targets[fit] - middle
    )
    return crossed @ weights + middle


def choose_strength(kernel, targets, train, owner):
    """Five folds of whole training demonstrations."""
    groups = owner[train]
    names = torch.unique(groups)
    best = None
    for strength in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        total = 0.0
        for fold in range(5):
            held = torch.isin(groups, names[fold::5])
            guess = ridge(kernel, targets, train[~held], train[held], strength)
            total += ((guess - targets[train[held]])[:, 3:] ** 2).sum().item()
        if best is None or total < best[0]:
            best = (total, strength)
    return best[1]


def rmse_mm(squared, rows):
    """Root mean square error per coordinate, in millimetres. squared is (frames,) summed xyz."""
    return float(1000 * np.sqrt(squared[rows].sum() / (3 * len(rows))))


def interval(small, large, demos, rows, draws=10000):
    """95% interval for the 8x8 minus 16x16 error, resampling whole demonstrations."""
    names = np.unique(demos[rows])
    sums = np.array(
        [
            [
                small[rows][demos[rows] == n].sum(),
                large[rows][demos[rows] == n].sum(),
                3 * (demos[rows] == n).sum(),
            ]
            for n in names
        ]
    )
    pick = np.random.default_rng(0).integers(len(names), size=(draws, len(names)))
    total = sums[pick].sum(axis=1)
    gap = 1000 * (
        np.sqrt(total[:, 0] / total[:, 2]) - np.sqrt(total[:, 1] / total[:, 2])
    )
    return [round(float(v), 2) for v in np.percentile(gap, (2.5, 97.5))]


def load(root):
    manifest = json.loads((root / "manifest.json").read_text())["demos"]
    tokens, targets, owner, train, moved = [], [], [], [], []
    for index, (name, record) in enumerate(manifest.items()):
        if record["split"] not in ("train", "validation"):
            raise ValueError("Only training and validation demonstrations may be used.")
        tokens.append(torch.from_numpy(np.load(root / "features" / f"{name}.npy")))
        with np.load(root / "frames" / f"{name}.npz") as saved:
            arm, bowl = saved["arm"], saved["bowl"]
        targets.append(np.hstack([arm, bowl]))
        owner += [index] * len(arm)
        train += [record["split"] == "train"] * len(arm)
        moved.append(np.linalg.norm(bowl - bowl[0], axis=1) > PICKED_UP)
    return (
        torch.cat(tokens),
        np.concatenate(targets),
        np.array(owner),
        np.array(train),
        np.concatenate(moved),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    root = Path(parser.parse_args().folder)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(5500 * 2**20, free) / total)
    tokens, positions, owner, train, moved = load(root)
    fit, ask = np.flatnonzero(train), np.flatnonzero(~train)
    truth = torch.from_numpy(positions).cuda()
    centre, spread = truth[fit].mean(0), truth[fit].std(0)
    scaled = ((truth - centre) / spread).float()
    saved = {"positions": positions[ask], "owner": owner[ask], "moved": moved[ask]}
    report = {"frames": {"train": len(fit), "validation": len(ask)}, "runs": []}
    # Keyed by data and code, so results from an older version are never mixed in.
    key = (sha256(root / "manifest.json") + sha256(__file__))[::8]
    parts = root / f"grid-{key}"
    parts.mkdir(exist_ok=True)
    for grid in GRIDS:
        features = tokens.cuda()
        if grid != 16:
            features = torch.cat(
                [pool(p.float(), grid).half() for p in features.split(256)]
            )
        sample = features[fit].float() if grid == 8 else features[fit[::4]].float()
        mean, scale = sample.mean((0, 1)), sample.std((0, 1))
        del sample
        for part in features.split(256):
            part.copy_((part.float() - mean) / scale)
        for seed in SEEDS:
            # Each finished reader is kept, so a stopped run can continue.
            part = parts / f"attention_{grid}_{seed}.npz"
            if part.exists():
                with np.load(part) as done:
                    saved[part.stem] = done["guess"]
                    report["runs"].append(json.loads(str(done["run"])))
                continue
            warm, waited = cool()
            start = time.perf_counter()
            model = fit_reader(features, scaled, torch.from_numpy(fit), seed)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            guess = read(model, features).double() * spread + centre
            error = ((guess - truth)[fit, 3:] ** 2).sum(1).cpu().numpy()
            saved[f"attention_{grid}_{seed}"] = guess[ask].cpu().numpy()
            report["runs"].append(
                {
                    "grid": grid,
                    "seed": seed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "train_bowl_mm": round(rmse_mm(error, np.arange(len(fit))), 2),
                    "updates_per_second": round(UPDATES / seconds, 1),
                    "gpu_c": [warm, temperature()],
                    "paused_s": waited,
                }
            )
            run = json.dumps(report["runs"][-1])

            def write(path, guess=saved[part.stem], run=run):
                np.savez(path, guess=guess, run=run)

            finish(part, write)
            print(run, flush=True)
        kernel = gram(features)
        del features
        torch.cuda.empty_cache()
        rows, who = torch.from_numpy(fit).cuda(), torch.from_numpy(owner).cuda()
        strength = choose_strength(kernel, truth, rows, who)
        guess = ridge(kernel, truth, rows, torch.from_numpy(ask).cuda(), strength)
        saved[f"ridge_{grid}"] = guess.cpu().numpy()
        report[f"ridge_strength_{grid}"] = strength
        del kernel
        torch.cuda.empty_cache()
    saved["average"] = np.repeat(centre.cpu().numpy()[None], len(ask), axis=0)
    np.savez_compressed(root / "grid_predictions.npz", **saved)

    groups = {
        "all": np.arange(len(ask)),
        "before_pickup": np.flatnonzero(~saved["moved"]),
        "after_pickup": np.flatnonzero(saved["moved"]),
    }
    report["validation_frames"] = {k: len(v) for k, v in groups.items()}
    for part, columns in (("bowl", slice(3, 6)), ("arm", slice(0, 3))):

        def squared(key, columns=columns):
            return ((saved[key] - saved["positions"])[:, columns] ** 2).sum(1)

        table = {}
        for label, rows in groups.items():
            row = {"average_position": round(rmse_mm(squared("average"), rows), 2)}
            for kind in ("attention", "ridge"):
                keys = {
                    g: [f"{kind}_{g}_{s}" for s in SEEDS]
                    if kind == "attention"
                    else [f"ridge_{g}"]
                    for g in GRIDS
                }
                mean = {
                    g: np.mean([squared(k) for k in keys[g]], axis=0) for g in GRIDS
                }
                row[kind] = {
                    "mm": {str(g): round(rmse_mm(mean[g], rows), 2) for g in GRIDS},
                    "each_seed_mm": {
                        str(g): [round(rmse_mm(squared(k), rows), 2) for k in keys[g]]
                        for g in GRIDS
                    },
                    "difference_mm": round(
                        rmse_mm(mean[8], rows) - rmse_mm(mean[16], rows), 2
                    ),
                    "interval_mm": interval(mean[8], mean[16], saved["owner"], rows),
                }
            table[label] = row
        report[part] = table
    gap = report["bowl"]["after_pickup"]["attention"]["difference_mm"]
    report["margin_mm"] = MARGIN_MM
    report["chosen_grid"] = 16 if gap >= MARGIN_MM else 8
    report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (root / "grid.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
