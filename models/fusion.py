"""RGB detail decoder, SAM spatial residual and CLIP feature modulation."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from utils.geometry import resize
MODALITIES = {"fusion": ("sam", "clip")}

class NativeExpert(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        backbone = convnext_tiny(weights=None)
        if pretrained:
            state = torch.load(pretrained, weights_only=True, map_location="cpu")
            backbone.load_state_dict(state, strict=True)
        self.encoder = backbone.features
        self.bridge = projection(768, 128)
        self.decode = nn.ModuleList(projection(in_channels, out_channels)
                                    for in_channels, out_channels in ((512, 96), (288, 64), (160, 48), (72, 32)))
        self.detail = nn.Sequential(nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.GELU())
        self.output = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.output.bias, -2.)

    def decode_features(self, image):
        edge = self.detail(image)
        x = image
        stages = []
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index % 2:
                stages.append(x)
        x = self.bridge(stages[-1])
        for decoder, skip in zip(self.decode, (*reversed(stages[:-1]), edge)):
            aligned = F.interpolate(x.float(), skip.shape[-2:], mode="bilinear", align_corners=False).to(skip.dtype)
            x = decoder(torch.cat((aligned, skip), dim=1))
        return x

    def forward(self, image):
        return self.output(self.decode_features(image))[:, 0]


def projection(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.GroupNorm(8, out_channels),
                         nn.GELU(), nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels),
                         nn.Conv2d(out_channels, out_channels, 1), nn.GELU())

class LocalExpert(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.rgb = NativeExpert()
        self.modalities = MODALITIES[mode]
        if "sam" in self.modalities:
            self.sam = projection(52, 32)
            self.spatial = nn.Sequential(projection(64, 32), nn.Conv2d(32, 32, 1))
            nn.init.zeros_(self.spatial[-1].weight)
            nn.init.zeros_(self.spatial[-1].bias)
        if "clip" in self.modalities:
            self.clip = nn.Sequential(projection(66, 32), nn.Conv2d(32, 64, 1))
            nn.init.zeros_(self.clip[-1].weight)
            nn.init.zeros_(self.clip[-1].bias)

    def decode(self, image, maps):
        detail = self.rgb.decode_features(image)
        if "sam" in self.modalities:
            spatial = self.sam(maps["sam"])
            context = resize(detail, spatial.shape[-2:]).to(spatial.dtype)
            residual = self.spatial(torch.cat((context, spatial), dim=1))
            detail = detail + resize(residual, detail.shape[-2:]).to(detail.dtype)
        if "clip" in self.modalities:
            scale, shift = resize(self.clip(maps["clip"]), detail.shape[-2:]).to(detail.dtype).chunk(2, dim=1)
            detail = detail * (1 + .5 * scale.tanh()) + .25 * shift.tanh()
        return detail

    def forward(self, image, maps):
        return self.rgb.output(self.decode(image, maps))[:, 0]
