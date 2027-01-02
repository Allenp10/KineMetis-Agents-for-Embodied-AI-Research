"""What a study may use: prepared recordings, encoders, network sizes and the limits of each setting.

A study names one entry of DATASETS and picks values inside the limits. Nobody can choose
anything else about the data, the network or the scoring. That includes the agents.

A set marked `kept` belongs to no search. Only a campaign may use it, to repeat its best try, and
only the controller decides that. The practice sets are made up, run without a GPU and only test
the machinery.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Encoder:
    label: str
    name: str
    folder: str  # its features, inside the folder of the prepared recordings
    weights: str = ""  # its model, inside the folder of downloaded models
    sha256: str = ""  # of model.safetensors


ENCODERS = {
    "vjepa2": Encoder(
        "V-JEPA 2",
        "V-JEPA 2 ViT-L",
        "features",
        "vjepa2-vitl-fpc64-256",
        "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b",
    ),
    "dinov2": Encoder(
        "DINOv2",
        "DINOv2 ViT-L",
        "features-dinov2",
        "dinov2-large",
        "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
    ),
    # Made up. The second one hides most of where things are, so it has to do worse.
    "sharp": Encoder("Encoder A (sharp)", "Made-up encoder A", "features"),
    "blurred": Encoder("Encoder B (blurred)", "Made-up encoder B", "features-blurred"),
}


@dataclass(frozen=True)
class Scale:
    """Network and reader size. Fixed per dataset, so no agent can change it."""

    size: int = 256
    layers: int = 4
    heads: int = 8
    dropout: float = 0.1
    batch: int = 32
    rate: float = 3e-4
    # Chosen on training recordings that the readers had not seen. See PROGRESS.md.
    reader: int = 512
    reader_updates: int = 1000


@dataclass(frozen=True)
class Dataset:
    label: str
    task: str
    benchmark: str
    encoders: tuple[str, ...]  # the first one is used unless another is chosen
    training: int  # recordings
    repeat: str = ""  # the kept set on which a campaign repeats its best try
    kept: bool = False
    synthetic: bool = False
    device: str = "cuda"
    rate_hz: int = 20
    scale: Scale = Scale()
    updates: int = 2000
    history: int = 3
    # Measured on an RTX 3070 Ti Laptop, cooling pauses included. Only used for estimates.
    seconds_per_update: float = 0.8
    seconds_per_scoring: int = 180
    seconds_per_reader: int = 120

    def limits(self):
        """Every setting that can be chosen, with the values it may take."""
        return {
            "encoder": self.encoders,
            "history": range(1, 6),
            "updates": range(100, 4001),
            "recordings": range(4, self.training + 1),
        }


# No dropout, because drawing it takes most of the time on a processor.
SMALL = Scale(
    size=48,
    layers=1,
    heads=2,
    dropout=0.0,
    batch=8,
    rate=3e-3,
    reader=64,
    reader_updates=150,
)
PRACTICE = dict(
    benchmark="Practice data",
    encoders=("sharp", "blurred"),
    training=24,
    synthetic=True,
    device="cpu",
    scale=SMALL,
    updates=100,
    seconds_per_update=0.13,
    seconds_per_scoring=40,
    seconds_per_reader=15,
)
DATASETS = {
    "table_center": Dataset(
        "LIBERO bowl on plate",
        "Pick up the black bowl from the table centre and place it on the plate",
        "LIBERO Spatial",
        ("vjepa2", "dinov2"),
        34,
    ),
    "practice": Dataset(
        "Practice, actions matter",
        "Made-up motion that follows the actions",
        repeat="practice_kept",
        **PRACTICE,
    ),
    "practice_random": Dataset(
        "Practice, actions are random",
        "Made-up motion with unrelated random actions",
        repeat="practice_random_kept",
        **PRACTICE,
    ),
    "practice_kept": Dataset(
        "Practice, actions matter, second set",
        "Made-up motion that follows the actions",
        kept=True,
        **PRACTICE,
    ),
    "practice_random_kept": Dataset(
        "Practice, actions are random, second set",
        "Made-up motion with unrelated random actions",
        kept=True,
        **PRACTICE,
    ),
}


def describe(compare, version):
    """A short label for one version and words for a sentence, from the compared setting."""
    value = version[compare]
    if compare == "encoder":
        label = ENCODERS[value].label
        return label, f"using {label}"
    if compare == "actions":
        return f"{value.capitalize()} actions", f"trained on {value} actions"
    if compare == "history":
        frames = f"{value} past frame" + "s" * (value != 1)
        return frames, f"that sees {frames}"
    if compare == "updates":
        return f"{value:,} updates", f"trained for {value:,} updates"
    return f"{value} recordings", f"trained on {value} recordings"
