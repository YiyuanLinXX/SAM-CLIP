"""CPU contract tests using a differentiable fake core, no foundation weights."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.sam_clip import UnifiedTeacher


class FakeCore(nn.Module):
    view_size = 320
    predict_image = UnifiedTeacher.predict_image
    _predict_image = UnifiedTeacher._predict_image
    tensor_views = UnifiedTeacher.tensor_views

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.))
        self.calls = []
        self.fail = False

    def forward(self, images, return_features=False):
        self.calls.append((self.training, torch.is_grad_enabled()))
        if self.fail:
            raise RuntimeError('simulated core failure')
        logits = self.scale * F.avg_pool2d(torch.stack([TF.to_tensor(im)[:1] for im in images]),2)[:,0]
        result = {'logits': logits}
        if return_features:
            result['features'] = logits[:,None].expand(-1,32,-1,-1)
        return result


class UnifiedTeacherContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_global_and_tile_paths_restore_original_geometry_without_gradients(self):
        model = FakeCore().train()
        for width, height in ((1024,750),(150,100)):
            ramp = np.linspace(0,255,width,dtype=np.uint8)[None,:].repeat(height,0)
            image = Image.fromarray(np.stack([ramp]*3,-1))
            target = torch.from_numpy(ramp.copy()).float()/255
            result = model.predict_image(image,batch=4,global_weight=.25,return_components=True)
            for key in ('logits','global_logits','local_logits'):
                self.assertEqual(tuple(result[key].shape),(height,width))
                self.assertFalse(result[key].requires_grad)
                self.assertLess(float((result[key]-target).abs().mean()),.01)
            torch.testing.assert_close(result['logits'],.75*result['local_logits']+.25*result['global_logits'])
            self.assertTrue(model.training)
        self.assertTrue(all(not training and not grad for training,grad in model.calls))

    def test_predict_restores_mode_after_failure(self):
        model = FakeCore().train(); model.fail = True
        with self.assertRaisesRegex(RuntimeError,'simulated'):
            model.predict_image(Image.new('RGB',(1024,750)))
        self.assertTrue(model.training)
        model.eval()
        with self.assertRaisesRegex(ValueError,'Invalid'):
            model.predict_image(Image.new('RGB',(1024,750)),global_weight=1.1)
        self.assertFalse(model.training)

    def test_bfloat16_tensor_bridge_retains_parameter_gradients_and_binary_semantics(self):
        model = FakeCore().train()
        pixels = torch.full((2,3,320,320),.5,dtype=torch.bfloat16,requires_grad=True)
        result = model.tensor_views(pixels)
        self.assertEqual(tuple(result['foreground_logits'].shape),(2,1,160,160))
        self.assertEqual(tuple(result['binary_logits'].shape),(2,2,160,160))
        self.assertEqual(tuple(result['features'].shape),(2,32,160,160))
        torch.testing.assert_close(result['binary_logits'].softmax(1)[:,1:2],result['probabilities'])
        result['logits'].mean().backward()
        self.assertIsNone(pixels.grad)
        self.assertGreater(float(model.scale.grad.abs()),0.)
        with self.assertRaisesRegex(ValueError,'Expected RGB tensor'):
            model.tensor_views(torch.empty(0,3,320,320))
        with self.assertRaisesRegex(ValueError,'must lie'):
            model.tensor_views(torch.full((1,3,320,320),-1.))


if __name__ == '__main__': unittest.main()
