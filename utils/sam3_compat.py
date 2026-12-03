"""Build SAM3 with an autograd-compatible MLP forward path.

The official fused fc1/activation kernel is an inference optimization. Use
ordinary PyTorch operations while autograd is enabled. No SAM3 files are edited.
"""
from importlib import resources
from types import MethodType

import torch


def enable_grad_safe_mlp(model):
    from sam3.model.vitdet import Mlp
    count = 0
    for module in model.modules():
        if not isinstance(module, Mlp) or getattr(module, '_wb_grad_safe', False):
            continue
        original = module.forward

        def forward(self, x, _original=original):
            if torch.is_grad_enabled() or not isinstance(self.fc1, torch.nn.Linear):
                x = self.act(self.fc1(x))
                x = self.drop1(x)
                x = self.norm(x)
                x = self.fc2(x)
                return self.drop2(x)
            return _original(x)

        module.forward = MethodType(forward, module)
        module._wb_grad_safe = True
        count += 1
    return count


def build_sam3(checkpoint_path, device='cuda'):
    from sam3.model_builder import build_sam3_image_model
    bpe = str(resources.files('sam3').joinpath('assets/bpe_simple_vocab_16e6.txt.gz'))
    model = build_sam3_image_model(checkpoint_path=str(checkpoint_path), bpe_path=bpe,
                                  load_from_HF=False, device=device,
                                  enable_inst_interactivity=False)
    enable_grad_safe_mlp(model)
    return model.eval().requires_grad_(False)
