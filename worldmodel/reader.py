"""The position reader: where the arm and the bowl are, read from 8x8 features.

It is the measuring instrument of every study. There is one per encoder, always made the same
way and before any model is scored. It learns from every training recording and from the extra
pictures of `extra.py`, never from a validation or test recording. Three small networks that
start differently are averaged. What they read from the true frames of the scored recordings is
kept with them, because no forecast can look more accurate than that.
"""

import numpy as np
import torch
from torch import nn

from worldmodel.datasets import ENCODERS
from worldmodel.prepare import checked, finish

SEEDS = (0, 1, 2)
BATCH = 256


class Reader(nn.Module):
    """Attention over patches with fixed 2D coordinates, then arm and bowl positions."""

    def __init__(self, width, size, heads=8, outputs=6):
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
        spots = torch.stack(torch.meshgrid(line, line, indexing="ij"), -1)
        spots = spots.reshape(-1, 2)
        x = self.inputs(tokens) + self.place(spots)
        weights = self.score(x).softmax(dim=1)
        values = torch.cat([x, spots.expand(len(x), -1, -1)], dim=-1)
        return self.head(torch.einsum("bnh,bnd->bhd", weights, values).flatten(1))


def extras(root, listing, encoder, names):
    """Features and true positions of the extra pictures made from these recordings."""
    tokens, places = [], []
    for name in names:
        record = listing["extra"][name]
        file = root / "extra" / ENCODERS[encoder].folder / f"{name}.npy"
        tokens.append(np.load(checked(file, record["features"][encoder])))
        file = root / "extra" / "frames" / f"{name}.npz"
        with np.load(checked(file, record["frames"])) as saved:
            places.append(np.hstack([saved["arm"], saved["bowl"]]))
    return torch.from_numpy(np.concatenate(tokens)), np.concatenate(places)


def fit(tokens, targets, size, updates, seed):
    """One reader, from features and scaled positions of single frames."""
    torch.manual_seed(seed)
    net = Reader(tokens.shape[-1], size).to(tokens.device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1e-3, total_steps=updates)
    draw = torch.Generator().manual_seed(seed)
    for _ in range(updates):
        pick = torch.randint(len(tokens), (BATCH,), generator=draw).to(tokens.device)
        loss = nn.functional.mse_loss(net(tokens[pick].float()), targets[pick])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    return net.eval()


def make(data, root, listing, encoder, file, size, updates, rest=lambda: None):
    """Train the readers of one encoder and save them.

    data holds every training recording, then the scored ones, scaled by the training ones.
    """
    known = {k: data.scaling[k] for k in ("mean", "scale")}
    count = sum(data.lengths[: data.known])
    tokens, places = extras(root, listing, encoder, data.names[: data.known])
    tokens = torch.cat(
        [
            ((part.to(data.device).float() - known["mean"]) / known["scale"]).half()
            for part in tokens.split(256)
        ]
    )
    everything = torch.cat([data.tokens[:count], tokens])
    places = torch.from_numpy(np.concatenate([data.positions[:count], places]))
    centre, spread = places.mean(0), places.std(0)
    targets = ((places - centre) / spread).float().to(data.device)
    nets = []
    for seed in SEEDS:
        rest()
        nets.append(fit(everything, targets, size, updates, seed).state_dict())
    state = {"nets": nets, "scaling": known, "encoder": encoder}
    state |= {"centre": centre, "spread": spread}
    return look(state, data, file)


def look(state, data, file):
    """Save readers with what they see on the true frames of the scored recordings in data."""
    count = sum(data.lengths[: data.known])
    read = Positions(state, data.scaling, data.device)
    state = state | {"seen": torch.from_numpy(read(data.tokens[count:]))}
    finish(file, lambda part: torch.save(state, part))
    return file


def load(file):
    return torch.load(file, map_location="cpu", weights_only=True)


class Positions:
    """The readers of one encoder, averaged. Takes features as they were scaled for a model."""

    def __init__(self, state, scaling, device):
        self.own = {k: v.to(device) for k, v in state["scaling"].items()}
        self.given = {k: scaling[k].to(device) for k in self.own}
        # A model that learned from every recording shares the scaling. Then nothing is rounded.
        self.same = all(torch.equal(self.own[k], self.given[k]) for k in self.own)
        self.centre, self.spread = state["centre"], state["spread"]
        self.nets = []
        for weights in state["nets"]:
            size, width = weights["inputs.weight"].shape
            net = Reader(width, size).to(device)
            net.load_state_dict(weights)
            self.nets.append(net.eval())

    def convert(self, tokens):
        """Scale a model's features the way these readers learned them."""
        if self.same:
            return tokens.float()
        raw = tokens.float() * self.given["scale"] + self.given["mean"]
        return (raw - self.own["mean"]) / self.own["scale"]

    @torch.inference_mode()
    def __call__(self, tokens):
        """Arm and bowl positions in metres, as (n, 6)."""
        made = [
            torch.stack([net(self.convert(part)) for net in self.nets]).mean(0)
            for part in tokens.split(256)
        ]
        return (torch.cat(made).double().cpu() * self.spread + self.centre).numpy()
