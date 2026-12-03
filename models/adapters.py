"""Rank-8 residual adapters; preserve pretrained base parameters."""
import torch
from torch import nn

class ResidualAdapter(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        if isinstance(base, nn.Linear):
            self.down = nn.Linear(base.in_features, rank, bias=False)
            self.up = nn.Linear(rank, base.out_features, bias=False)
        elif isinstance(base, nn.Conv2d) and base.kernel_size == (1, 1):
            self.down = nn.Conv2d(base.in_channels, rank, 1, bias=False)
            self.up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        else:
            raise TypeError(f"Unsupported adapter base {base}")
        nn.init.zeros_(self.up.weight)
        self.to(device=base.weight.device)

    def forward(self, value):
        return self.base(value) + self.up(self.down(value))

    def tuned(self):
        return [self.down.weight, self.up.weight]


def attach(model, arm):
    model.requires_grad_(False)
    decoder = model.transformer.decoder.layers
    mask = model.segmentation_head
    decoder_sites = [(layer, "linear2") for layer in decoder[-2:]]
    decoder_sites += [(mask, "instance_seg_head"), (mask, "semantic_seg_head")]
    visual = model.backbone.vision_backbone.trunk.blocks
    encoder_sites = [(block.mlp, "fc2") for block in visual[-2:]] if arm == "encoder_decoder" else []
    groups = {}
    for name, sites in (("decoder", decoder_sites), ("encoder", encoder_sites)):
        parameters = []
        for owner, key in sites:
            adapter = ResidualAdapter(getattr(owner, key))
            setattr(owner, key, adapter)
            parameters.extend(adapter.tuned())
        if parameters:
            groups[name] = parameters
    return groups


def restore(model, state):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError("Checkpoint adapter names differ from SAM3")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state[name])
