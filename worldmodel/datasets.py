"""What each prepared dataset is, and the network size used for it.

A study can choose one of these names and nothing else about the data. `practice` and
`practice_random` are made up, run without a GPU and only test the machinery.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scale:
    """Network and reader size. Fixed per dataset, so no agent can change it."""

    size: int = 256
    layers: int = 4
    heads: int = 8
    dropout: float = 0.1
    batch: int = 32
    rate: float = 3e-4
    reader_updates: int = 2000


@dataclass(frozen=True)
class Dataset:
    label: str
    task: str
    benchmark: str
    encoder: str
    synthetic: bool = False
    device: str = "cuda"
    rate_hz: int = 20
    scale: Scale = Scale()
    updates: int = 2000
    # Measured on an RTX 3070 Ti Laptop, cooling pauses included. Only used for estimates.
    seconds_per_update: float = 0.8
    seconds_per_scoring: int = 180


# No dropout, because drawing it takes most of the time on a processor.
SMALL = Scale(
    size=48, layers=1, heads=2, dropout=0.0, batch=8, rate=3e-3, reader_updates=150
)
PRACTICE = dict(
    benchmark="Practice data",
    encoder="No encoder",
    synthetic=True,
    device="cpu",
    scale=SMALL,
    updates=100,
    seconds_per_update=0.13,
    seconds_per_scoring=40,
)
DATASETS = {
    "table_center": Dataset(
        "LIBERO bowl on plate",
        "Pick up the black bowl from the table centre and place it on the plate",
        "LIBERO Spatial",
        "V-JEPA 2 ViT-L",
    ),
    "practice": Dataset(
        "Practice, actions matter",
        "Made-up motion that follows the actions",
        **PRACTICE,
    ),
    "practice_random": Dataset(
        "Practice, actions are random",
        "Made-up motion with unrelated random actions",
        **PRACTICE,
    ),
}
