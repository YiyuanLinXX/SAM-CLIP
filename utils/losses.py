"""Binary segmentation losses."""
from torch.nn import functional as F


def segmentation_loss(logits, target):
    logits = logits.float()
    probs = logits.sigmoid()
    intersection = (probs * target).sum((1, 2))
    mass = (probs + target).sum((1, 2))
    dice_loss = 1 - ((2 * intersection + 1) / (mass + 1)).mean()
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss
