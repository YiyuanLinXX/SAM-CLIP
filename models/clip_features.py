"""Dense OpenAI CLIP value-path embeddings; task prompts set by the teacher."""
import clip
import torch
from torch import nn
from torch.nn import functional as F

class ClipFeatures(nn.Module):
    """Extract aligned patches plus foreground/background image-text similarities."""

    def __init__(self, device, dense=True, global_vector=False, backbone="ViT-L/14", image_size=336, weights=None):
        super().__init__()
        if not dense or global_vector:
            raise ValueError("Teacher v1 uses dense CLIP only")
        self.image_size = image_size
        self.global_model = None
        self.dense_model, _ = clip.load(str(weights) if weights is not None else backbone, device=device, jit=False)
        self.register_buffer("prototypes", torch.zeros(2, self.dense_model.text_projection.shape[1], device=device))
        self.eval().requires_grad_(False)

    def patch_embeddings(self, pixels):
        visual = self.dense_model.visual
        patches = visual.conv1(pixels.to(visual.conv1.weight.dtype))
        batch, width, height, columns = patches.shape
        patches = patches.flatten(2).transpose(1, 2)
        cls = visual.class_embedding.to(patches).expand(batch, 1, -1)
        pos = visual.positional_embedding
        side = int((pos.shape[0] - 1) ** 0.5)
        grid = pos[1:].T.reshape(1, width, side, side)
        grid = F.interpolate(grid.float(), (height, columns), mode="bicubic", align_corners=False)
        pos = torch.cat((pos[:1], grid.flatten(2).squeeze(0).T.to(pos)), dim=0)
        tokens = visual.ln_pre(torch.cat((cls, patches), dim=1) + pos.to(patches)).transpose(0, 1)
        for block in visual.transformer.resblocks[:-1]:
            tokens = block(tokens)

        # The final CLIP attention pools globally. Its value projection keeps each
        # patch local while retaining the trained language-space output projection.
        last = visual.transformer.resblocks[-1]
        values = F.linear(
            last.ln_1(tokens[1:]), last.attn.in_proj_weight[2 * width:],
            last.attn.in_proj_bias[2 * width:],
        )
        values = last.attn.out_proj(values)
        embedding = visual.ln_post(values) @ visual.proj
        embedding = F.normalize(embedding.float().permute(1, 2, 0), dim=1)
        return embedding.reshape(batch, -1, height, columns)
