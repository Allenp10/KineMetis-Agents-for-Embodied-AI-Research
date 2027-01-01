"""Frozen visual encoders. Each timestep is encoded alone, so no future frame can leak in."""

import torch
import torch.nn.functional as F

IMAGE = 256
GRID = 16
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def prepare(frames):
    """Convert (n, h, w, 3) uint8 RGB into normalised (n, 3, 256, 256) floats.

    The whole square frame is resized. The published preset crops the border, which
    would hide parts of the workspace.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != torch.uint8:
        raise ValueError("Frames must be uint8 RGB with shape (n, h, w, 3).")
    if frames.shape[1] != frames.shape[2]:
        raise ValueError("Frames must be square, or resizing would distort them.")
    x = frames.permute(0, 3, 1, 2).float() / 255
    if x.shape[-1] != IMAGE:
        x = F.interpolate(
            x, size=(IMAGE, IMAGE), mode="bilinear", antialias=True, align_corners=False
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


class VJepa2:
    """V-JEPA 2 ViT-L encoder from a local folder. The predictor is not used.

    Full precision is the default. On this GPU, half precision visibly changed some
    patch features, and bfloat16 changed them badly.
    """

    def __init__(self, folder, device="cuda", dtype=torch.float32):
        from transformers import VJEPA2Model

        model = VJEPA2Model.from_pretrained(folder, local_files_only=True, dtype=dtype)
        del model.predictor
        self.model = model.eval().requires_grad_(False).to(device)
        self.device, self.dtype = device, dtype

    @torch.inference_mode()
    def encode(self, frames):
        x = prepare(frames.to(self.device)).to(self.dtype)
        # The model expects video, so each frame becomes a still two-frame clip.
        clip = x.unsqueeze(1).expand(-1, 2, -1, -1, -1)
        return self.model(clip, skip_predictor=True).last_hidden_state
