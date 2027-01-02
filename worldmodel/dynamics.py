"""Action-conditioned world models in an encoder's feature space, and forecasts of two versions.

A study trains two versions that differ in one setting: a candidate and a baseline. A version is
a dict of five settings: actions ("real" or "shuffled"), encoder, history, updates, recordings.
`worldmodel.job` trains and forecasts with the functions here when a study runs. The command
line only offers `time`, a short sustained run that saves nothing and measures training speed.

Rules fixed before the first run:
- Both versions share starting weights, training moments and dropout draws, as far as the
  compared setting allows. Shuffled actions are whole windows taken from other moments.
- Both are scored on the same moments of the same validation recordings.
- The final weights are scored. Validation data never picks a checkpoint or a setting.
- `seeds.py` holds the rule for saying that one version is better.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worldmodel.datasets import ENCODERS, Scale
from worldmodel.encoders import pool
from worldmodel.prepare import Changed, Diverged, checked, cool, finish, sha256
from worldmodel.reader import Positions, load

ROLLOUT = 10
HORIZONS = (1, 5, 10, 25)


class Dynamics(nn.Module):
    """Predicts the change from the newest frame, given recent frames and their actions."""

    def __init__(
        self,
        width=1024,
        size=256,
        layers=4,
        heads=8,
        cells=64,
        actions=7,
        dropout=0.1,
        history=3,
    ):
        super().__init__()
        self.inputs = nn.Linear(width, size)
        self.place = nn.Parameter(torch.randn(cells, size) * 0.02)
        # Three are always drawn here, so every other weight starts the same for any history.
        when = torch.randn(3, 1, size) * 0.02
        if history > 3:
            draw = torch.Generator().manual_seed(history)
            older = torch.randn(history - 3, 1, size, generator=draw) * 0.02
            when = torch.cat([older, when])
        self.when = nn.Parameter(when[-history:].clone())
        self.act = nn.Sequential(
            nn.Linear(actions, size), nn.GELU(), nn.Linear(size, size)
        )
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                size,
                heads,
                4 * size,
                dropout,
                "gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(size)
        self.outputs = nn.Linear(size, width)
        nn.init.zeros_(self.outputs.weight)
        nn.init.zeros_(self.outputs.bias)

    def forward(self, frames, actions):
        """frames (n, history, cells, width) and actions (n, history, 7), newest last."""
        x = self.inputs(frames) + self.place + self.when + self.act(actions)[:, :, None]
        x = x.flatten(1, 2)
        for block in self.blocks:
            x = block(x)
        return frames[:, -1] + self.outputs(self.norm(x[:, -frames.shape[2] :]))


def rollout(model, seen, actions, steps):
    """Yield predicted frames 1..steps. Only the frames in seen are ever observed.

    actions (n, history - 1 + steps, 7) starts with the actions before the newest frame.
    """
    recent = seen
    for step in range(steps):
        following = model(recent, actions[:, step : step + seen.shape[1]])
        recent = torch.cat([recent[:, 1:], following[:, None]], dim=1)
        yield following


def starts(lengths, ahead, first=2):
    """Rows usable as the newest observed frame, with their targets in the same recording.

    first is the earliest such frame of a recording. Both versions of a study use the same one.
    """
    rows, base = [], 0
    for length in lengths:
        rows += range(base + first, base + length - ahead)
        base += length
    return torch.tensor(rows)


def span(rows, first, last):
    return rows[:, None] + torch.arange(first, last, device=rows.device)


def batch_rows(pool_rows, seed, step, size=32):
    """Windows and donor windows for one update. Identical for both versions."""
    draw = torch.Generator().manual_seed(seed * 1_000_003 + step)
    pick = torch.randint(len(pool_rows), (2, size), generator=draw)
    return pool_rows[pick[0]], pool_rows[pick[1]]


def held(listing):
    return [n for n, r in listing["demos"].items() if r["split"] == "validation"]


def chosen(listing, count, seed):
    """Training recordings for one model. A smaller count always picks from a larger one."""
    names = [n for n, r in listing["demos"].items() if r["split"] == "train"]
    if not 1 <= count <= len(names):
        raise Changed("There are not that many training recordings.")
    order = sorted(names)
    random.Random(f"recordings {seed}").shuffle(order)
    return [n for n in names if n in order[:count]]


class Data:
    """8x8 features of whole recordings in device memory, with their actions and positions."""

    def __init__(self, root, listing, encoder, names, device="cuda"):
        self.device = torch.device(device)
        self.names, self.lengths = names, []
        tokens, actions, places = [], [], []
        for name in names:
            record = listing["demos"][name]
            if record["split"] not in ("train", "validation"):
                raise ValueError("Only training and validation recordings may be used.")
            file = root / ENCODERS[encoder].folder / f"{name}.npy"
            features = np.load(checked(file, record["features"][encoder]))
            tokens.append(pool(torch.from_numpy(features).float(), 8).half())
            file = root / "frames" / f"{name}.npz"
            with np.load(checked(file, record["frames"])) as saved:
                actions.append(saved["actions"])
                places.append(np.hstack([saved["arm"], saved["bowl"]]))
            self.lengths.append(len(features))
        self.tokens = torch.cat(tokens).to(self.device)
        self.actions = torch.from_numpy(np.concatenate(actions)).float()
        self.positions = np.concatenate(places)

    def measure(self, recordings):
        """What the first recordings look like on average. Only training ones may be used."""
        count = sum(self.lengths[:recordings])
        known, moves = self.tokens[:count].float(), self.actions[:count]
        return {
            "mean": known.mean((0, 1)),
            "scale": known.std((0, 1)),
            "action_mean": moves.mean(0),
            # An action that never changes would otherwise divide by zero.
            "action_scale": moves.std(0).clamp(min=1e-6),
        }

    def scale(self, known):
        """Scale features and actions by what was measured on training recordings."""
        for part in self.tokens.split(256):
            part.copy_((part.float() - known["mean"]) / known["scale"])
        middle, spread = (known[k].cpu() for k in ("action_mean", "action_scale"))
        self.actions = ((self.actions - middle) / spread).to(self.device)
        self.scaling = known


class Lessons(Data):
    """What one model is trained on: some training recordings, then the validation ones."""

    def __init__(self, root, listing, version, seed, device="cuda"):
        known = chosen(listing, version["recordings"], seed)
        super().__init__(
            root, listing, version["encoder"], known + held(listing), device
        )
        self.known = len(known)
        self.scale(self.measure(self.known))

    def windows(self, first):
        """Training rows, and validation rows that are only used for the log."""
        mine, others = self.lengths[: self.known], self.lengths[self.known :]
        return starts(mine, ROLLOUT, first), starts(others, ROLLOUT, first) + sum(mine)


def mixed(device):
    """Half precision on a GPU only. Small CPU runs stay exact and repeatable."""
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def rest(device, tell=lambda *_, **__: None):
    """Let a hot GPU cool down. Returns the seconds waited."""
    if device.type != "cuda":
        return 0
    return cool(note=lambda now: tell("cooling", gpu_c=now))[1]


def network(width, history, scale, device):
    model = Dynamics(
        width,
        scale.size,
        scale.layers,
        scale.heads,
        dropout=scale.dropout,
        history=history,
    )
    return model.to(device)


def build(data, seed, version, scale):
    torch.manual_seed(seed)
    model = network(data.tokens.shape[-1], version["history"], scale, data.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=scale.rate, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, scale.rate, total_steps=version["updates"], pct_start=0.1
    )
    return model, optimiser, schedule


def update(model, optimiser, schedule, data, rows, version, seed, step, size=32):
    picked, donors = batch_rows(rows, seed, step, size)
    picked = picked.to(data.device)
    source = picked if version["actions"] == "real" else donors.to(data.device)
    past = 1 - version["history"]
    actions = data.actions[span(source, past, ROLLOUT)]
    seen = data.tokens[span(picked, past, 1)].float()
    future = data.tokens[span(picked, 1, ROLLOUT + 1)].float()
    # Set every step, so a resumed run draws the same dropout as an unbroken one.
    torch.manual_seed(seed * 1_000_003 + step)
    with mixed(data.device):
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
def feature_error(model, data, rows, history, every=7):
    """Ten-step feature error on a fixed sample, for the log only."""
    model.eval()
    total = 0.0
    sample = rows[::every].to(data.device)
    for part in sample.split(64):
        seen = data.tokens[span(part, 1 - history, 1)].float()
        actions = data.actions[span(part, 1 - history, ROLLOUT)]
        with mixed(data.device):
            *_, last = rollout(model, seen, actions, ROLLOUT)
        total += (
            ((last.float() - data.tokens[part + ROLLOUT].float()) ** 2)
            .mean((1, 2))
            .sum()
        )
    model.train()
    return float(total) / len(sample)


def clock(args, data, version):
    rows, _ = data.windows(max(version["history"], 3) - 1)
    model, optimiser, schedule = build(data, args.seed, version, Scale())
    model.train()
    begun, paused, busy = time.perf_counter(), 0, 0.0
    for step in range(args.updates):
        if step % 25 == 0:
            torch.cuda.synchronize()
            paused += rest(data.device)
            mark = time.perf_counter()
        update(model, optimiser, schedule, data, rows, version, args.seed, step)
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


def train(data, folder, arm, seed, version, first, scale, identity, resume, tell):
    """Train one model and return its file.

    identity names everything that decides the result. A checkpoint is used only if the
    caller recorded its hash and it carries the same identity. The newest two are kept,
    because the caller may stop before it has recorded the newest one.
    """
    path, steps = folder / f"{arm}-{seed}.pt", folder / f"{arm}-{seed}"
    steps.mkdir(parents=True, exist_ok=True)
    rows, others = data.windows(first)
    updates = version["updates"]
    model, optimiser, schedule = build(data, seed, version, scale)
    begin, log = 0, []

    def save(step):
        target = steps / f"{step}.pt"
        state = {
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "schedule": schedule.state_dict(),
            "step": step,
            "identity": identity,
            "log": log,
        }
        finish(target, lambda part: torch.save(state, part))
        tell("checkpoint", step=step, sha256=sha256(target))
        for old in sorted(int(p.stem) for p in steps.glob("[0-9]*.pt"))[:-2]:
            (steps / f"{old}.pt").unlink()

    if resume:
        file = checked(steps / f"{resume['step']}.pt", resume["sha256"])
        state = torch.load(file, map_location=data.device, weights_only=True)
        if state["identity"] != identity or state["step"] != resume["step"]:
            raise Changed("The checkpoint belongs to other settings.")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        begin, log = state["step"], state["log"]
    else:
        # Saved before any training, so an early stop can also be resumed.
        save(0)
    model.train()
    losses, every = [], max(1, updates // 8)
    for step in range(begin, updates):
        if step % 25 == 0:
            rest(data.device, tell)
            tell("progress", step=step, steps=updates)
        losses.append(
            update(
                model, optimiser, schedule, data, rows, version, seed, step, scale.batch
            )
        )
        if (step + 1) % every == 0 or step + 1 == updates:
            log.append(
                {
                    "step": step + 1,
                    "train_loss": round(torch.stack(losses).mean().item(), 4),
                    "validation_10_step": round(
                        feature_error(model, data, others, version["history"]), 4
                    ),
                }
            )
            losses = []
            if not all(map(math.isfinite, log[-1].values())):
                raise Diverged
            save(step + 1)
    final = {"model": model.state_dict(), "identity": identity, "log": log}
    final |= {"scaling": data.scaling}
    finish(path, lambda part: torch.save(final, part))
    return path


@torch.inference_mode()
def predict(model, read, data, rows, actions_from, history):
    """Positions read from predicted frames, and feature error, at each horizon."""
    ends = torch.tensor(np.cumsum(data.lengths)).to(data.device)
    longest = max(HORIZONS)
    places = {h: np.full((len(rows), 6), np.nan) for h in HORIZONS}
    errors = {h: np.full(len(rows), np.nan) for h in HORIZONS}
    for begin in range(0, len(rows), 64):
        part, source = (
            rows[begin : begin + 64].to(data.device),
            actions_from[begin : begin + 64].to(data.device),
        )
        room = ends[torch.searchsorted(ends, part, right=True)] - 1 - part
        seen = data.tokens[span(part, 1 - history, 1)].float()
        # Actions past the end are never scored. Clamping only keeps the lookup valid.
        actions = data.actions[
            span(source, 1 - history, longest).clamp(max=len(data.tokens) - 1)
        ]
        with mixed(data.device):
            made = list(rollout(model, seen, actions, longest))
        for h in HORIZONS:
            keep = (room >= h).cpu().numpy()
            if not keep.any():
                continue
            frame = made[h - 1].float()[room >= h]
            places[h][begin : begin + 64][keep] = read(frame)
            gap = (frame - data.tokens[(part + h)[room >= h]].float()) ** 2
            errors[h][begin : begin + 64][keep] = gap.mean((1, 2)).cpu().numpy()
    return places, errors


@torch.inference_mode()
def unchanged(data, rows, horizon):
    """Feature error of predicting no change, for every row with a frame that far ahead."""
    gaps = np.full(len(rows), np.nan)
    usable = (rows + horizon < len(data.tokens)).nonzero().flatten()
    for part in usable.split(256):
        now = rows[part].to(data.device)
        gap = (data.tokens[now].float() - data.tokens[now + horizon].float()) ** 2
        gaps[part.numpy()] = gap.mean((1, 2)).cpu().numpy()
    return gaps


def restore(root, listing, folder, arm, seed, version, scale, device):
    """A finished model with its validation data, position reader and log."""
    file = folder / f"{arm}-{seed}.pt"
    state = torch.load(file, map_location=device, weights_only=True)
    data = Data(root, listing, version["encoder"], held(listing), device)
    data.scale(state["scaling"])
    readers = load(folder / f"reader-{version['encoder']}.pt")
    read = Positions(readers, state["scaling"], data.device)
    model = network(data.tokens.shape[-1], version["history"], scale, data.device)
    model.load_state_dict(state["model"])
    return model.eval(), data, read, readers["validation"].numpy(), state["log"]


def forecast(root, listing, folder, seed, versions, first, scale, device, tell):
    """Run both versions on the same validation windows. Returns the two files it writes."""
    saved, report = {}, {"seed": seed, "checkpoints_sha256": {}, "log": {}}
    report["feature_error"] = {str(h): {} for h in HORIZONS}
    for arm, version in versions.items():
        rest(torch.device(device), tell)
        model, data, read, seen, log = restore(
            root, listing, folder, arm, seed, version, scale, device
        )
        report["checkpoints_sha256"][arm] = sha256(folder / f"{arm}-{seed}.pt")
        report["log"][arm] = log
        rows = starts(data.lengths, 1, first)
        saved["rows"], saved["positions"] = rows.numpy(), data.positions
        saved["owner"] = np.repeat(np.arange(len(data.names)), data.lengths)
        saved[f"reader_{arm}"] = seen
        runs = {arm: rows}
        if arm == "candidate":
            runs["wrong_actions"] = rows.roll(len(rows) // 2 + 1)
        for label, source in runs.items():
            places, errors = predict(
                model, read, data, rows, source, version["history"]
            )
            saved |= {f"{label}_{h}": v for h, v in places.items()}
            saved |= {f"features_{label}_{h}": v for h, v in errors.items()}
        inside = {h: ~np.isnan(saved[f"{arm}_{h}"][:, 0]) for h in HORIZONS}
        for h in HORIZONS:
            # Errors of different encoders are in different units. Compare each with its own.
            runs[f"no_change_{arm}"] = None
            saved[f"features_no_change_{arm}_{h}"] = unchanged(data, rows, h)
            report["feature_error"][str(h)] |= {
                k: round(float(saved[f"features_{k}_{h}"][inside[h]].mean()), 4)
                for k in runs
            }
    name = folder / f"forecasts-{seed}.npz"
    finish(name, lambda target: np.savez_compressed(target, **saved))
    text = folder / f"forecasts-{seed}.json"
    finish(text, lambda target: target.write_text(json.dumps(report, indent=1)))
    return name, text


def main():
    from worldmodel.data import listing

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("time",))
    parser.add_argument("folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--encoder", default="vjepa2", choices=ENCODERS)
    parser.add_argument("--history", type=int, default=3)
    args = parser.parse_args()
    limit_memory()
    root = Path(args.folder)
    known = listing(root, [args.encoder])
    version = {
        "actions": "real",
        "encoder": args.encoder,
        "history": args.history,
        "updates": args.updates,
        "recordings": sum(r["split"] == "train" for r in known["demos"].values()),
    }
    clock(args, Lessons(root, known, version, args.seed), version)


def limit_memory(mib=5500):
    """Never take the whole card. Other programs may need the rest."""
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(mib * 2**20, free) / total)


if __name__ == "__main__":
    main()
