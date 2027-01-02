"""Frozen visual encoders. Each timestep is encoded alone, so no future frame can leak in.

Every encoder sees the same rendered pictures, scaled to its own input size, and returns one
feature vector for each cell of a 16x16 grid.
"""

import torch
import torch.nn.functional as F

GRID = 16
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def prepare(frames, size=256):
    """Convert (n, h, w, 3) uint8 RGB into normalised (n, 3, size, size) floats.

    The whole square frame is resized. The published presets crop the border, which
    would hide parts of the workspace.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != torch.uint8:
        raise ValueError("Frames must be uint8 RGB with shape (n, h, w, 3).")
    if frames.shape[1] != frames.shape[2]:
        raise ValueError("Frames must be square, or resizing would distort them.")
    x = frames.permute(0, 3, 1, 2).float() / 255
    if x.shape[-1] != size:
        x = F.interpolate(
            x, size=(size, size), mode="bilinear", antialias=True, align_corners=False
        )
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def pool(tokens, grid):
    """Average (n, 256, d) patch tokens down to (n, grid * grid, d), keeping the layout."""
    n, count, width = tokens.shape
    if count != GRID * GRID or GRID % grid:
        raise ValueError("Unexpected token layout.")
    x = tokens.transpose(1, 2).reshape(n, width, GRID, GRID)
    return F.avg_pool2d(x, GRID // grid).flatten(2).transpose(1, 2)


def rounded(x):
    """Keep 10 bits after the leading one, as NVIDIA's TF32 format does."""
    part, power = torch.frexp(x)
    return torch.ldexp(torch.round(part * 2**11) / 2**11, power)


def like_a_gpu(model):
    """Make a processor give the features that a GPU gives.

    PyTorch lets an NVIDIA GPU round the inputs of a convolution by default, and the saved
    V-JEPA 2 features were made that way. The patch layer is the only convolution. Without this,
    features made on a processor differ by about 3% of their spread. With it, by about 0.02%.
    """
    for layer in model.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d)):
            layer.weight.data = rounded(layer.weight.data)
            layer.register_forward_pre_hook(lambda _, given: (rounded(given[0]),))


class Encoder:
    """Full precision, because half precision visibly changed some patch features."""

    size = 256

    def __init__(self, folder, device="cuda", dtype=torch.float32):
        model = self.load(folder, dtype).eval().requires_grad_(False)
        if torch.device(device).type == "cpu":
            like_a_gpu(model)
        self.model, self.device, self.dtype = model.to(device), device, dtype

    @torch.inference_mode()
    def encode(self, frames):
        return self.tokens(prepare(frames.to(self.device), self.size).to(self.dtype))


class VJepa2(Encoder):
    """V-JEPA 2 from a local folder. The predictor is not used."""

    def load(self, folder, dtype):
        from transformers import VJEPA2Model

        model = VJEPA2Model.from_pretrained(folder, local_files_only=True, dtype=dtype)
        del model.predictor
        return model

    def tokens(self, x):
        # The model expects video, so each frame becomes a still two-frame clip.
        clip = x.unsqueeze(1).expand(-1, 2, -1, -1, -1)
        return self.model(clip, skip_predictor=True).last_hidden_state


class DinoV2(Encoder):
    """DINOv2 from a local folder. Its patches are 14 pixels wide, so 224 gives 16x16 of them."""

    size = 224

    def load(self, folder, dtype):
        from transformers import Dinov2Model

        return Dinov2Model.from_pretrained(folder, local_files_only=True, dtype=dtype)

    def tokens(self, x):
        # The first token describes the whole picture. Only the patches are kept.
        return self.model(pixel_values=x).last_hidden_state[:, 1:]


MODELS = {"vjepa2": VJepa2, "dinov2": DinoV2}
