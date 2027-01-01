"""Action-conditioned world model in V-JEPA 2 feature space, and its shuffled-action control.

    time      short sustained run that saves nothing, to estimate training time with cooling
    train     one model; resumes from its last checkpoint
    forecast  roll both models out on validation demonstrations and score them

Rules fixed before the first run:
- Both arms share initial weights, batches, dropout draws and update count. The control gets
  whole action windows taken from other training moments.
- The final weights are scored. Validation data never picks a checkpoint or a setting.
- Main measure: bowl error at 10 steps over windows where the bowl moves.
- "Uses the actions" is claimed only if the real arm is better and the 95% interval of the
  difference, resampling whole demonstrations, excludes zero. One seed cannot show more.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worldmodel.data import moving_windows
from worldmodel.encoders import pool
from worldmodel.prepare import cool, finish, sha256
from worldmodel.readout import fit_reader, interval, read, rmse_mm

HISTORY = 3
ROLLOUT = 10
HORIZONS = (1, 5, 10, 25)
BATCH = 32
RATE = 3e-4
ARMS = ("real", "shuffled")
READERS = (0, 1, 2)


class Dynamics(nn.Module):
    """Predicts the change from the newest frame, given three frames and their actions."""

    def __init__(self, width=1024, size=256, layers=4, heads=8, cells=64, actions=7):
        super().__init__()
        self.inputs = nn.Linear(width, size)
        self.place = nn.Parameter(torch.randn(cells, size) * 0.02)
        self.when = nn.Parameter(torch.randn(HISTORY, 1, size) * 0.02)
        self.act = nn.Sequential(
            nn.Linear(actions, size), nn.GELU(), nn.Linear(size, size)
        )
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                size, heads, 4 * size, 0.1, "gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(size)
        self.outputs = nn.Linear(size, width)
        nn.init.zeros_(self.outputs.weight)
        nn.init.zeros_(self.outputs.bias)

    def forward(self, frames, actions):
        """frames (n, 3, cells, width) and actions (n, 3, 7), newest last."""
        x = self.inputs(frames) + self.place + self.when + self.act(actions)[:, :, None]
        x = x.flatten(1, 2)
        for block in self.blocks:
            x = block(x)
        return frames[:, -1] + self.outputs(self.norm(x[:, -frames.shape[2] :]))


def rollout(model, seen, actions, steps):
    """Yield predicted frames 1..steps. Only the first three frames are ever observed.

    actions (n, HISTORY - 1 + steps, 7) starts with the two actions before the newest frame.
    """
    recent = seen
    for step in range(steps):
        following = model(recent, actions[:, step : step + HISTORY])
        recent = torch.cat([recent[:, 1:], following[:, None]], dim=1)
        yield following


def starts(lengths, ahead):
    """Rows usable as the newest observed frame, with history and targets in one recording."""
    rows, base = [], 0
    for length in lengths:
        rows += range(base + HISTORY - 1, base + length - ahead)
        base += length
    return torch.tensor(rows)


def span(rows, first, last):
    return rows[:, None] + torch.arange(first, last, device=rows.device)


def batch_rows(pool_rows, seed, step):
    """Windows and donor windows for one update. Identical for both arms."""
    draw = torch.Generator().manual_seed(seed * 1_000_003 + step)
    pick = torch.randint(len(pool_rows), (2, BATCH), generator=draw)
    return pool_rows[pick[0]], pool_rows[pick[1]]


class Data:
    """8x8 features in GPU memory, scaled with training statistics only."""

    def __init__(self, root):
        demos = json.loads((root / "manifest.json").read_text())["demos"]
        tokens, actions, arm, bowl, self.names, self.lengths = [], [], [], [], [], {}
        for split in ("train", "validation"):
            self.lengths[split] = []
            for name, record in demos.items():
                if record["split"] != split:
                    continue
                features = torch.from_numpy(np.load(root / "features" / f"{name}.npy"))
                tokens.append(pool(features.float(), 8).half())
                with np.load(root / "frames" / f"{name}.npz") as saved:
                    actions.append(saved["actions"])
                    arm.append(saved["arm"])
                    bowl.append(saved["bowl"])
                self.lengths[split].append(len(features))
                self.names.append(name)
        if sum(len(v) for v in self.lengths.values()) != len(demos):
            raise ValueError("Only training and validation demonstrations may be used.")
        self.count = sum(self.lengths["train"])
        self.tokens = torch.cat(tokens).cuda()
        known = self.tokens[: self.count].float()
        mean, scale = known.mean((0, 1)), known.std((0, 1))
        del known
        for part in self.tokens.split(256):
            part.copy_((part.float() - mean) / scale)
        moves = torch.from_numpy(np.concatenate(actions)).float()
        middle, spread = moves[: self.count].mean(0), moves[: self.count].std(0)
        self.actions = ((moves - middle) / spread).cuda()
        self.action_scaling = middle.cuda(), spread.cuda()
        self.positions = np.hstack([np.concatenate(arm), np.concatenate(bowl)])


def build(seed, updates):
    torch.manual_seed(seed)
    model = Dynamics().cuda()
    optimiser = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, RATE, total_steps=updates, pct_start=0.1
    )
    return model, optimiser, schedule


def update(model, optimiser, schedule, data, rows, arm, seed, step):
    chosen, donors = batch_rows(rows, seed, step)
    chosen = chosen.cuda()
    source = chosen if arm == "real" else donors.cuda()
    actions = data.actions[span(source, 1 - HISTORY, ROLLOUT)]
    seen = data.tokens[span(chosen, 1 - HISTORY, 1)].float()
    future = data.tokens[span(chosen, 1, ROLLOUT + 1)].float()
    # Set every step, so a resumed run draws the same dropout as an unbroken one.
    torch.manual_seed(seed * 1_000_003 + step)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        made = torch.stack(list(rollout(model, seen, actions, ROLLOUT)), dim=1)
    loss = nn.functional.mse_loss(made.float(), future)
    optimiser.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimiser.step()
    schedule.step()
    # A copy, because the original keeps an 80 MB buffer alive for as long as it is kept.
    return loss.detach().clone()


@torch.inference_mode()
def feature_error(model, data, rows, every=7):
    """Ten-step feature error on a fixed sample, for the log only."""
    model.eval()
    total = 0.0
    sample = rows[::every].cuda()
    for part in sample.split(64):
        seen = data.tokens[span(part, 1 - HISTORY, 1)].float()
        actions = data.actions[span(part, 1 - HISTORY, ROLLOUT)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            *_, last = rollout(model, seen, actions, ROLLOUT)
        total += (
            ((last.float() - data.tokens[part + ROLLOUT].float()) ** 2)
            .mean((1, 2))
            .sum()
        )
    model.train()
    return float(total) / len(sample)


def clock(args, data):
    rows = starts(data.lengths["train"], ROLLOUT)
    model, optimiser, schedule = build(args.seed, args.updates)
    model.train()
    begun, paused, busy = time.perf_counter(), 0, 0.0
    for step in range(args.updates):
        if step % 25 == 0:
            torch.cuda.synchronize()
            paused += cool()[1]
            mark = time.perf_counter()
        update(model, optimiser, schedule, data, rows, "real", args.seed, step)
        if step % 25 == 24:
            torch.cuda.synchronize()
            busy += time.perf_counter() - mark
            print(f"{step + 1} updates, {busy:.0f}s busy, {paused}s paused", flush=True)
    wall = time.perf_counter() - begun
    print(
        json.dumps(
            {
                "parameters": sum(p.numel() for p in model.parameters()),
                "training_windows": len(rows),
                "updates": args.updates,
                "wall_seconds_per_update": round(wall / args.updates, 3),
                "busy_seconds_per_update": round(busy / args.updates, 3),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            }
        )
    )


def train(args, data, folder):
    path, half = (
        folder / f"{args.arm}-{args.seed}.pt",
        folder / f"{args.arm}-{args.seed}.tmp.pt",
    )
    if path.exists():
        print(f"{args.arm}: already trained")
        return
    rows = starts(data.lengths["train"], ROLLOUT)
    held = starts(data.lengths["validation"], ROLLOUT) + data.count
    model, optimiser, schedule = build(args.seed, args.updates)
    first, log = 0, []
    if half.exists():
        state = torch.load(half, map_location="cuda", weights_only=True)
        if state["updates"] != args.updates:
            raise SystemExit("The saved checkpoint used a different number of updates.")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        first, log = state["step"], state["log"]
        print(f"{args.arm}: resuming at {first}", flush=True)
    model.train()
    losses = []
    for step in range(first, args.updates):
        if step % 25 == 0:
            cool()
        losses.append(
            update(model, optimiser, schedule, data, rows, args.arm, args.seed, step)
        )
        if (step + 1) % 250 == 0 or step + 1 == args.updates:
            log.append(
                {
                    "step": step + 1,
                    "train_loss": round(torch.stack(losses).mean().item(), 4),
                    "validation_10_step": round(feature_error(model, data, held), 4),
                }
            )
            losses = []
            print(args.arm, json.dumps(log[-1]), flush=True)
            state = {
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "schedule": schedule.state_dict(),
                "step": step + 1,
                "updates": args.updates,
                "log": log,
            }
            finish(half, lambda target, state=state: torch.save(state, target))
    final = {"model": model.state_dict(), "updates": args.updates, "log": log}
    finish(path, lambda target: torch.save(final, target))
    half.unlink()


@torch.inference_mode()
def predict(model, readers, data, rows, actions_from, centre, spread):
    """Positions read from predicted frames, and feature error, at each horizon."""
    ends = torch.tensor(
        np.cumsum(data.lengths["train"] + data.lengths["validation"])
    ).cuda()
    longest = max(HORIZONS)
    places = {h: np.full((len(rows), 6), np.nan) for h in HORIZONS}
    errors = {h: np.full(len(rows), np.nan) for h in HORIZONS}
    for begin in range(0, len(rows), 64):
        part, source = (
            rows[begin : begin + 64].cuda(),
            actions_from[begin : begin + 64].cuda(),
        )
        room = ends[torch.searchsorted(ends, part, right=True)] - 1 - part
        seen = data.tokens[span(part, 1 - HISTORY, 1)].float()
        # Actions past the end are never scored. Clamping only keeps the lookup valid.
        actions = data.actions[
            span(source, 1 - HISTORY, longest).clamp(max=len(data.tokens) - 1)
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            made = list(rollout(model, seen, actions, longest))
        for h in HORIZONS:
            keep = (room >= h).cpu().numpy()
            if not keep.any():
                continue
            frame = made[h - 1].float()[room >= h]
            guess = torch.stack([read(r, frame) for r in readers]).mean(0).double()
            places[h][begin : begin + 64][keep] = (
                (guess * spread + centre).cpu().numpy()
            )
            gap = (frame - data.tokens[(part + h)[room >= h]].float()) ** 2
            errors[h][begin : begin + 64][keep] = gap.mean((1, 2)).cpu().numpy()
    return places, errors


def forecast(args, data, folder):
    truth = torch.from_numpy(data.positions).cuda()
    centre, spread = truth[: data.count].mean(0), truth[: data.count].std(0)
    scaled, known = ((truth - centre) / spread).float(), torch.arange(data.count)
    readers = []
    for seed in READERS:
        cool()
        readers.append(fit_reader(data.tokens, scaled, known, seed))
    rows = starts(data.lengths["validation"], 1) + data.count
    donors = rows.roll(len(rows) // 2 + 1)
    saved = {
        "rows": rows.numpy(),
        "positions": data.positions,
        "count": np.array(data.count),
    }
    saved["owner"] = np.repeat(
        np.arange(len(data.names)), data.lengths["train"] + data.lengths["validation"]
    )
    now = torch.stack([read(r, data.tokens) for r in readers]).mean(0).double()
    saved["reader"] = (now * spread + centre).cpu().numpy()
    features, hashes, logs = {}, {}, {}
    for arm in ARMS:
        cool()
        path = folder / f"{arm}-{args.seed}.pt"
        state = torch.load(path, map_location="cuda", weights_only=True)
        hashes[arm], logs[arm] = sha256(path), state["log"]
        model = Dynamics().cuda()
        model.load_state_dict(state["model"])
        model.eval()
        runs = {arm: rows}
        if arm == "real":
            runs["real_wrong_actions"] = donors
        for label, source in runs.items():
            places, features[label] = predict(
                model, readers, data, rows, source, centre, spread
            )
            saved |= {f"{label}_{h}": v for h, v in places.items()}
    same = {
        h: (
            (data.tokens[rows[rows + h < len(data.tokens)].cuda()].float())
            - data.tokens[rows[rows + h < len(data.tokens)].cuda() + h].float()
        )
        .pow(2)
        .mean((1, 2))
        .cpu()
        .numpy()
        for h in HORIZONS
    }
    name = folder / f"forecasts-{args.seed}.npz"
    finish(name, lambda target: np.savez_compressed(target, **saved))
    report = {
        "seed": args.seed,
        "checkpoints_sha256": hashes,
        "log": logs,
        "horizons": {},
    }
    owner, positions, line = saved["owner"], data.positions, rows.numpy()
    for h in HORIZONS:
        inside = (line + h < len(owner)) & (
            owner[np.minimum(line + h, len(owner) - 1)] == owner[line]
        )
        moves = np.zeros(len(line), dtype=bool)
        for demo in np.unique(owner[line]):
            own = np.flatnonzero(owner == demo)
            flags = moving_windows(positions[own, 3:], h)
            mine = inside & (owner[line] == demo)
            moves[mine] = flags[line[mine] - own[0]]
        block = {"windows": int(inside.sum()), "moving_windows": int(moves.sum())}
        later = positions[np.minimum(line + h, len(owner) - 1)]
        ways = {k: saved[f"{k}_{h}"] for k in (*ARMS, "real_wrong_actions")}
        ways["stays_still_true"] = positions[line]
        ways["stays_still_read"] = saved["reader"][line]
        ways["reader_on_true_future"] = saved["reader"][
            np.minimum(line + h, len(owner) - 1)
        ]
        for part, columns, chosen in (
            ("bowl_moving_mm", slice(3, 6), moves),
            ("bowl_still_mm", slice(3, 6), inside & ~moves),
            ("arm_mm", slice(0, 3), inside),
        ):
            pick = np.flatnonzero(chosen)
            squares = {
                k: ((v - later)[:, columns] ** 2).sum(1) for k, v in ways.items()
            }
            block[part] = {k: round(rmse_mm(v, pick), 2) for k, v in squares.items()}
            block[part]["real_minus_shuffled_interval"] = interval(
                squares["real"], squares["shuffled"], owner[line], pick
            )
            block[part]["real_minus_still_interval"] = interval(
                squares["real"], squares["stays_still_read"], owner[line], pick
            )
        block["feature_error"] = {
            k: round(float(v[h][inside].mean()), 4) for k, v in features.items()
        }
        block["feature_error"]["stays_still"] = round(
            float(same[h][inside[: len(same[h])]].mean()), 4
        )
        report["horizons"][str(h)] = block
    main_block = report["horizons"]["10"]["bowl_moving_mm"]
    report["uses_actions"] = main_block["real_minus_shuffled_interval"][1] < 0
    finish(
        folder / f"forecasts-{args.seed}.json",
        lambda target: target.write_text(json.dumps(report, indent=1)),
    )
    print(json.dumps({k: v for k, v in report.items() if k != "log"}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("time", "train", "forecast"))
    parser.add_argument("folder")
    parser.add_argument("--arm", choices=ARMS, default="real")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=2000)
    args = parser.parse_args()
    root = Path(args.folder)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(5500 * 2**20, free) / total)
    folder = root / "dynamics"
    folder.mkdir(exist_ok=True)
    data = Data(root)
    if args.stage == "time":
        clock(args, data)
    else:
        {"train": train, "forecast": forecast}[args.stage](args, data, folder)


if __name__ == "__main__":
    main()
