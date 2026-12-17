"""Frozen, offline ViT-S/14 encoder. The cached model never retains input arrays."""
from functools import lru_cache

import numpy as np

from . import weights

PATCH = 14
DIM = 384


@lru_cache(maxsize=1)
def _load(folder, stamp):
    # Including file versions in the cache key detects replacement during a run.
    for name, digest in weights.SHA256.items():
        if not weights.verified(folder / name, digest):
            raise ValueError(f"DINOv2 checksum mismatch: {name}")
    from transformers import Dinov2Model

    model, info = Dinov2Model.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    if any(info.values()):
        raise ValueError(f"Incomplete DINOv2 checkpoint: {info}")
    return model.to("cpu").eval().requires_grad_(False)


def load_model():
    folder = weights.directory()
    files = [folder / name for name in weights.SHA256]
    if not all(path.is_file() for path in files):
        raise FileNotFoundError(
            "DINOv2 weights missing. Run python -m methods.dinov2.weights "
            "or set MASKQC_DINOV2_DIR to a verified local copy."
        )
    return _load(folder, tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in files))


def encode(model, image, resized):
    """Keep early features for local evidence and final tokens for regional contrast."""
    states = encode_layers(model, image, resized, (1,))
    return states[1], states[12]


def encode_layers(model, image, resized, intermediate):
    """Return selected intermediate blocks plus the normalized final ViT-S block."""
    import torch
    from torch.nn import functional as F

    h, w = resized
    with torch.inference_mode():
        x = torch.from_numpy(image.copy())[None, None]
        if image.shape != resized:
            x = F.interpolate(x, size=resized, mode="bilinear", align_corners=False, antialias=True)
        x = F.pad(x, (0, -w % PATCH, 0, -h % PATCH), mode="replicate")
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        # Broadcast the same grayscale signal to all three RGB channels.
        outputs = model(pixel_values=(x - mean) / std, output_hidden_states=True)
        grid = (x.shape[2] // PATCH, x.shape[3] // PATCH)

        def patches(state):
            tokens = state[0, 1:]  # discard CLS
            if tokens.shape != (grid[0] * grid[1], DIM) or not torch.isfinite(tokens).all():
                raise ValueError("Invalid patch grid from DINOv2")
            return tokens.reshape(*grid, DIM)

        states = {i: patches(outputs.hidden_states[i]).numpy() for i in intermediate}
        states[12] = F.normalize(patches(outputs.last_hidden_state), dim=-1).numpy()
        return states
