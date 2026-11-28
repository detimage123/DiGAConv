"""Local guidance inference at a fixed spatial scale, with overlap blending."""
import torch
from torch.nn import functional as F


@torch.inference_mode()
def predict_tiled(model, lms, pan, generator=None, tile_size=64, stride=32, batch_size=32):
    if lms.ndim != 4 or lms.shape[0] != 1 or pan.shape != (1, 1, *lms.shape[-2:]):
        raise ValueError('Tiled inference expects one aligned LMS/PAN image')
    if tile_size < 16 or tile_size % 4 or not 0 < stride <= tile_size or batch_size < 1:
        raise ValueError('Tile size must be a multiple of four >=16; stride and batch must be positive')
    height, width = lms.shape[-2:]
    border = tile_size // 4
    padded_h, padded_w = max(height + 2 * border, tile_size), max(width + 2 * border, tile_size)
    padded_h += (stride - (padded_h - tile_size) % stride) % stride
    padded_w += (stride - (padded_w - tile_size) % stride) % stride
    padding = (border, padded_w - width - border, border, padded_h - height - border)
    mode = 'reflect' if max(padding[:2]) < width and max(padding[2:]) < height else 'replicate'
    a, b = F.pad(lms, padding, mode=mode), F.pad(pan, padding, mode=mode)
    locations = [(y, x) for y in range(0, padded_h - tile_size + 1, stride)
                 for x in range(0, padded_w - tile_size + 1, stride)]
    window = torch.hann_window(tile_size, periodic=False, device=lms.device, dtype=lms.dtype).clamp_min(1e-3)
    window = (window[:, None] * window[None, :])[None, None]
    output, weights = torch.zeros_like(a), lms.new_zeros((1, 1, padded_h, padded_w))
    # Use one fixed initial noise vector per image, shared across local windows.
    noise = torch.randn((1, model.guidance_dim), device=lms.device, dtype=lms.dtype, generator=generator)
    for start in range(0, len(locations), batch_size):
        coords = locations[start:start + batch_size]
        aa = torch.cat([a[..., y:y + tile_size, x:x + tile_size] for y, x in coords])
        bb = torch.cat([b[..., y:y + tile_size, x:x + tile_size] for y, x in coords])
        predictions = model.predict(aa, bb, noise=noise.expand(len(coords), -1))
        for prediction, (y, x) in zip(predictions, coords):
            output[..., y:y + tile_size, x:x + tile_size] += prediction[None] * window
            weights[..., y:y + tile_size, x:x + tile_size] += window
    return (output / weights)[..., border:border + height, border:border + width]
