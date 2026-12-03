"""Wiener-Bayes SAM-CLIP binary segmentation model."""
from dataclasses import replace
from pathlib import Path
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from torchvision.transforms.v2.functional import to_image
from models.clip_features import ClipFeatures
from models.adapters import ResidualAdapter, attach
from models.fusion import LocalExpert
from models.feedback import WienerBayes, bayesian_loss
from utils.geometry import boxes, merge, resize, project, normalize
from utils.losses import segmentation_loss

class JointSAMCLIP(nn.Module):
    def __init__(self, processor, fusion_state, sam_state, arm,
                 sam_prompts=None, clip_prompts=None, rgb_weights=None, clip_weights=None):
        super().__init__()
        from models.adapters import restore

        self.processor = processor
        self.sam = processor.model
        self.arm = arm
        self.sam_groups = attach(self.sam, "encoder_decoder")
        if sam_state is not None:
            restore(self.sam, sam_state)
        if sam_prompts is None:
            raise ValueError("Provide two task-specific SAM prompts")
        else:
            if len(sam_prompts) != 2:
                raise ValueError("Exactly two native prompt slots are required")
            with torch.no_grad():
                self.texts = [self.sam.backbone.forward_text([text], device=processor.device)
                              for text in sam_prompts]
        self.clip_encoder = ClipFeatures(processor.device, dense=True, global_vector=False,
                                         backbone="ViT-L/14", image_size=336, weights=clip_weights).float()
        if clip_prompts is not None:
            import clip
            positive, negative = clip_prompts
            if not positive or not negative:
                raise ValueError("Foreground/background CLIP prompt sets cannot be empty")
            with torch.no_grad():
                tokens = clip.tokenize(tuple(positive) + tuple(negative)).to(processor.device)
                text = F.normalize(self.clip_encoder.dense_model.encode_text(tokens).float(), dim=-1)
                prototypes = torch.stack((text[:len(positive)].mean(0), text[len(positive):].mean(0)))
                self.clip_encoder.prototypes.copy_(F.normalize(prototypes, dim=-1))
        # Dense CLIP uses the final attention value path. Insert adapters in the
        # last two MLPs actually executed by patch_embeddings, and that value path.
        visual = self.clip_encoder.dense_model.visual
        self.clip_parameters = []
        for block in visual.transformer.resblocks[-3:-1]:
            block.mlp.c_proj = ResidualAdapter(block.mlp.c_proj)
            self.clip_parameters += block.mlp.c_proj.tuned()
        last = visual.transformer.resblocks[-1]
        last.attn.out_proj = ResidualAdapter(last.attn.out_proj)
        self.clip_parameters += last.attn.out_proj.tuned()
        self.fusion = LocalExpert("fusion").to(processor.device)
        if fusion_state is not None:
            self.fusion.load_state_dict(fusion_state, strict=True)
        if rgb_weights is not None:
            if fusion_state is not None:
                raise ValueError("Choose a fusion warm start or RGB foundation initialization, not both")
            rgb_state = torch.load(rgb_weights, map_location="cpu", weights_only=True)
            self.fusion.rgb.encoder.load_state_dict(
                {name[len('features.'):]: value for name, value in rgb_state.items()
                 if name.startswith('features.')}, strict=True)
            # Initialize the foreground bias to zero.
            nn.init.zeros_(self.fusion.rgb.output.bias)
        self.clip_prior = nn.Conv2d(2, 1, 1).to(processor.device)
        with torch.no_grad():
            self.clip_prior.weight.copy_(torch.tensor([[[[5.]], [[-5.]]]], device=processor.device))
            self.clip_prior.bias.fill_(-2.)
        self.feedback = WienerBayes().to(processor.device) if arm != "joint_fusion" else None
        if arm == "frozen_wb":
            self.sam.requires_grad_(False)
            self.clip_encoder.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        # Eval mode bypasses the official matcher; it does NOT disable autograd.
        self.sam.eval()
        self.clip_encoder.eval()
        return self

    def parameter_groups(self):
        groups = {}
        if self.arm != "frozen_wb":
            groups.update({"sam_encoder": (self.sam_groups["encoder"], 1e-5),
                           "sam_decoder": (self.sam_groups["decoder"], 3e-5),
                           "clip_adapter": (self.clip_parameters, 1e-5)})
        groups["rgb_encoder"] = (list(self.fusion.rgb.encoder.parameters()), 1e-5)
        groups["fusion"] = ([p for n, p in self.fusion.named_parameters() if not n.startswith("rgb.encoder.")], 3e-5)
        groups["clip_prior"] = (list(self.clip_prior.parameters()), 3e-5)
        if self.feedback is not None:
            groups["bayes"] = (list(self.feedback.posterior.parameters()), 1e-4)
            groups["wiener"] = ([self.feedback.cholesky, self.feedback.feedback_gain], 1e-4)
        return groups

    def live_sam(self, images):
        value = torch.stack([self.processor.transform(to_image(image).to(self.processor.device)) for image in images])
        backbone = self.sam.backbone.forward_image(value)
        fine = F.interpolate(backbone["backbone_fpn"][-2].float(), (80, 80), mode="area")
        stage = replace(self.processor.find_stage,
                        img_ids=torch.arange(len(images), device=value.device),
                        text_ids=torch.zeros(len(images), device=value.device, dtype=torch.long))
        semantics, instances, presence = [], [], []
        for text in self.texts:
            out = self.sam.forward_grounding(
                backbone_out={**backbone, **text}, find_input=stage, find_target=None,
                geometric_prompt=self.sam._get_dummy_prompt(num_prompts=len(images)))
            sem = resize(out["semantic_seg"], (160, 160))[:, 0]
            masks = resize(out["pred_masks"], (160, 160))
            pre = out["presence_logit_dec"].float().reshape(-1)
            scores = out["pred_logits"].float().squeeze(-1).sigmoid() * pre.sigmoid()[:, None]
            inst = (masks.sigmoid() * scores[:, :, None, None]).amax(1)
            semantics.append(sem)
            instances.append(inst.clamp(1e-5, 1 - 1e-5))
            presence.append(pre)
        semantics, instances = torch.stack(semantics, 1), torch.stack(instances, 1)
        signals = torch.cat((semantics.clamp(-12, 12) / 4, instances * 4), dim=1)
        features = torch.cat((project(fine, 48, 193), resize(signals, (80, 80))), dim=1)
        return features, semantics, instances, torch.stack(presence, 1)

    def live_clip(self, images):
        values = torch.stack([TF.normalize(TF.to_tensor(TF.resize(image, [336, 336],
                  TF.InterpolationMode.BICUBIC, antialias=True)),
                  [.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711]) for image in images])
        # Keep gradients enabled through the CLIP adapters.
        patches = self.clip_encoder.patch_embeddings(values.to(self.processor.device))
        cosine = torch.einsum("bchw,kc->bkhw", patches, self.clip_encoder.prototypes)
        return torch.cat((project(patches, 64, 482) * 20, cosine * 8), dim=1), cosine

    def forward(self, images, return_features=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sam, semantic, instance, presence = self.live_sam(images)
            clip, cosine = self.live_clip(images)
            rgb = torch.stack([TF.to_tensor(image) for image in images]).to(self.processor.device)
            detail = self.fusion.decode(normalize(rgb), {"sam": sam, "clip": clip})
            base = self.fusion.rgb.output(detail)[:, 0].float()
            prior = resize(self.clip_prior(cosine), base.shape[-2:])[:, 0]
        observations = torch.stack((semantic.sigmoid().mean(1), instance.mean(1), prior.sigmoid()), dim=1)
        posterior = None
        if self.feedback is not None:
            final, posterior = self.feedback(detail, base, observations)
        else:
            final = base
        outputs = {"logits": final, "base": base, "semantic": semantic, "instance": instance,
                   "presence": presence, "clip": prior, "posterior": posterior}
        if return_features:
            outputs["features"] = detail
        return outputs

    def loss(self, outputs, target, binary):
        loss = segmentation_loss(outputs["logits"], target)
        loss = loss + .2 * segmentation_loss(outputs["base"], target)
        native = 0.
        for i in range(2):
            native = native + .5 * (segmentation_loss(outputs["semantic"][:, i], target)
                                   + segmentation_loss(outputs["instance"][:, i].logit(), target))
        presence = (target.amax((1, 2)) > 0).float()[:, None].expand(-1, 2)
        loss = loss + .15 * native + .02 * F.binary_cross_entropy_with_logits(outputs["presence"], presence)
        loss = loss + .1 * segmentation_loss(outputs["clip"], target)
        if outputs["posterior"] is not None:
            loss = loss + .2 * bayesian_loss(outputs["posterior"], binary)
        return loss

class UnifiedTeacher(JointSAMCLIP):
    architecture_version = 'wb_samclip_teacher_v1'
    view_size = 320

    def __init__(self, processor, task_config, rgb_weights: Path, clip_weights=None):
        if not task_config.get('enabled'):
            raise ValueError('Only explicitly enabled tasks may construct teachers')
        super().__init__(processor, fusion_state=None, sam_state=None, arm='joint_wb',
                         sam_prompts=task_config['sam_prompts'],
                         clip_prompts=(task_config['clip_positive'], task_config['clip_negative']),
                         rgb_weights=rgb_weights, clip_weights=clip_weights)
        self.task_config = dict(task_config)

    def forward(self, images, return_features=False):
        if any(image.size != (self.view_size, self.view_size) for image in images):
            raise ValueError('Training views must be 320x320; use predict_image for original images')
        return super().forward(images, return_features=return_features)

    @torch.no_grad()
    def predict_image(self, image, batch=4, global_weight=.25, return_components=False):
        was_training = self.training
        self.eval()
        try:
            return self._predict_image(image, batch, global_weight, return_components)
        finally:
            self.train(was_training)

    def _predict_image(self, image, batch=4, global_weight=.25, return_components=False):
        """Map two internally shared view paths to original pixel coordinates.

        Both view paths share weights and receive training supervision.
        The default mixture is 0.25 global and 0.75 local logits.
        """
        if batch < 1 or not 0 <= global_weight <= 1:
            raise ValueError('Invalid batch or full-image weight')
        width, height = image.size
        full = image.resize((self.view_size, self.view_size), Image.Resampling.BILINEAR)
        global_logit = self([full])['logits']
        global_logit = F.interpolate(global_logit[:, None].float(), (height, width),
                                     mode='bilinear', align_corners=False)[0, 0]
        coordinates = boxes(width, height)
        values = []
        for start in range(0, len(coordinates), batch):
            views = [image.crop(box) for box in coordinates[start:start+batch]]
            values.append(self(views)['logits'])
        local_logit = merge(torch.cat(values)[None], coordinates, (height, width))[0]
        combined = local_logit.lerp(global_logit, global_weight)
        if return_components:
            return dict(logits=combined, global_logits=global_logit, local_logits=local_logit)
        return combined

    def tensor_views(self, pixels, return_features=True):
        """Teacher cache bridge for RGB [B,3,320,320] floats in [0,1].

        Input conversion is intentionally detached: these are data pixels, not
        a trainable upstream network. Gradients still flow to model parameters.
        """
        if pixels.ndim != 4 or not len(pixels) or tuple(pixels.shape[1:]) != (3, 320, 320):
            raise ValueError('Expected RGB tensor [B,3,320,320]')
        if not pixels.is_floating_point() or not torch.isfinite(pixels).all():
            raise ValueError('Expected finite floating point pixels')
        if pixels.min() < 0 or pixels.max() > 1:
            raise ValueError('RGB values must lie in [0,1]')
        images = [TF.to_pil_image(value.detach().float().cpu()) for value in pixels]
        output = self(images, return_features=return_features)
        logit = output['logits'][:, None]
        output['foreground_logits'] = logit
        output['binary_logits'] = torch.cat((torch.zeros_like(logit), logit), dim=1)
        output['probabilities'] = logit.sigmoid()
        return output

    def architecture_signature(self):
        return {name:list(parameter.shape) for name,parameter in self.named_parameters()}
