"""Aligned tile geometry and deterministic feature projections."""
import math
import torch
from torch.nn import functional as F
TILE = 320

def boxes(width, height):
    def starts(length):
        steps = max(1, math.ceil((length - TILE) / (.8 * TILE)))
        return sorted({round(i * max(0, length - TILE) / steps) for i in range(steps + 1)})

    return [(x, y, x + TILE, y + TILE) for y in starts(height) for x in starts(width)]


def project(value, channels, seed):
    generator = torch.Generator(device=value.device).manual_seed(seed)
    matrix = torch.randn(channels, value.size(1), generator=generator, device=value.device)
    return torch.einsum("bchw,dc->bdhw", value.float(), matrix / math.sqrt(value.size(1)))

def resize(value, shape):
    return F.interpolate(value.float(), shape, mode="bilinear", align_corners=False)


def merge(tiles, coordinates, shape):
    edge = torch.arange(TILE, device=tiles.device) + .5
    taper = (torch.minimum(edge, TILE - edge) / 45).clamp(.05, 1.)
    weight = taper[:, None] * taper[None, :]
    score = tiles.new_zeros((tiles.size(0), *shape))
    mass = tiles.new_zeros(shape)
    for index, (x1, y1, x2, y2) in enumerate(coordinates):
        x2, y2 = min(shape[1], x2), min(shape[0], y2)
        window = weight[:y2 - y1, :x2 - x1]
        value = resize(tiles[:, index:index + 1], (TILE, TILE))[:, 0, :y2 - y1, :x2 - x1]
        score[:, y1:y2, x1:x2] += window * value
        mass[y1:y2, x1:x2] += window
    return score / mass.clamp_min(1e-5)

def normalize(image):
    mean = image.new_tensor((.485, .456, .406))[None, :, None, None]
    std = image.new_tensor((.229, .224, .225))[None, :, None, None]
    return (image - mean) / std
