"""Synchronized image/mask augmentation and training-only view sampling."""
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.nn import functional as F


def component_map(mask):
    binary = np.asarray(mask.convert('L')) > 0
    _, ids, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    weights = np.sqrt(64 / stats[:, cv2.CC_STAT_AREA].clip(8)).astype(np.float32)
    weights[0] = 0
    return Image.fromarray(weights[ids])


def foreground_terms(logits, target, component):
    """Sparse-foreground and connected-component loss terms."""
    logits = logits.float()
    pixels = target.shape[-2] * target.shape[-1]
    foreground = target.sum((1, 2))
    background = pixels - foreground
    missed = -(target * F.logsigmoid(logits)).sum((1, 2)) / (foreground + .01 * pixels)
    false_positive = -((1 - target) * F.logsigmoid(-logits)).sum((1, 2)) / (background + .01 * pixels)
    weight = (.05 / (foreground / pixels + .02)).sqrt().clamp(.7, 1.5)
    sparse = (.5 * weight * (missed + false_positive)).mean()
    mass = component.sum((1, 2))
    error = -(F.logsigmoid(logits) * component).sum((1, 2)) / mass.clamp_min(1e-6)
    component_loss = error.sum() / (mass > 0).sum().clamp_min(1)
    return .25 * sparse + .12 * component_loss


class TrainingPolicy:
    def __init__(self, pairs, sampling='live', foreground_loss=False):
        if sampling not in ('live', 'legacy'):
            raise ValueError('Sampling must be live or legacy')
        self.pairs = pairs
        self.sampling = sampling
        self.foreground_loss = foreground_loss
        self.components = []
        self.weights = []
        cv2.setNumThreads(1)
        for _, mask, coords, _ in pairs:
            comp = component_map(mask) if sampling == 'legacy' or foreground_loss else None
            self.components.append(comp if foreground_loss else None)
            if sampling == 'legacy':
                truth = torch.stack([torch.from_numpy(np.array(mask.crop(box)) > 0) for box in coords])
                weight = torch.stack([torch.from_numpy(np.array(comp.crop(box))) for box in coords])
                # Pool in float32, then compute sampling weights in float16.
                soft = F.avg_pool2d(truth[:, None].float(), 2)[:, 0].half()
                pooled = F.avg_pool2d(weight[:, None], 2)[:, 0].half()
                area = soft.mean((-2, -1))
                positive = (pooled.sum((-2, -1)) + .05).sqrt()
                sparse = (1 + 3 * ((area >= .0001) & (area < .04))).float()
                self.weights.append({'positive': positive.double().tolist(), 'sparse': sparse.double().tolist()})
            else:
                self.weights.append(None)

    def epoch_order(self, rng):
        if self.sampling == 'live':
            order = [(idx, None) for idx in range(len(self.pairs))] * 2
        else:
            # Exactly one component-weighted and one sparse-weighted draw per
            # crop per epoch.
            order = [(idx, mode) for mode in ('positive', 'sparse') for idx in range(len(self.pairs))]
        rng.shuffle(order)
        return order

    def batch(self, draws, rng, device):
        images, labels, component = [], [], []
        for idx, mode in draws:
            image, mask, coords, weights = self.pairs[idx]
            if self.sampling == 'legacy':
                if mode not in ('positive', 'sparse'):
                    raise ValueError('Legacy sampling requires a stratified draw mode')
                box = rng.choices(coords, weights=self.weights[idx][mode], k=1)[0]
            else:
                if mode is not None:
                    raise ValueError('Live sampling does not accept a legacy draw mode')
                box = rng.choices(coords, weights=weights, k=1)[0] if rng.random() < .65 else rng.choice(coords)
            values = [image.crop(box), mask.crop(box)]
            if self.foreground_loss:
                values.append(self.components[idx].crop(box))
            if rng.random() < .5:
                values = [value.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for value in values]
            if rng.random() < .5:
                values = [value.transpose(Image.Transpose.FLIP_TOP_BOTTOM) for value in values]
            turns = rng.randrange(4)
            if turns:
                transform = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[turns - 1]
                values = [value.transpose(transform) for value in values]
            patch = ImageEnhance.Brightness(values[0]).enhance(rng.uniform(.88, 1.12))
            patch = ImageEnhance.Contrast(patch).enhance(rng.uniform(.86, 1.14))
            patch = ImageEnhance.Color(patch).enhance(rng.uniform(.84, 1.16))
            images.append(patch)
            labels.append(torch.from_numpy(np.array(values[1]) > 0))
            if self.foreground_loss:
                component.append(torch.from_numpy(np.array(values[2])))
        binary = torch.stack(labels).to(device)
        target = F.avg_pool2d(binary[:, None].float(), 2)[:, 0]
        weights = F.avg_pool2d(torch.stack(component).to(device)[:, None], 2)[:, 0].half().float() if component else None
        return images, target, binary, weights

    def extra_loss(self, logits, target, weights):
        if self.foreground_loss:
            if weights is None:
                raise ValueError('Component weights are required for foreground supervision')
            return foreground_terms(logits, target, weights)
        return logits.float().sum() * 0
