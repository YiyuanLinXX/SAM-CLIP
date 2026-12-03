"""CPU-only correctness tests for the unified teacher training boundary."""
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from PIL import Image
import tempfile
import unittest
from unittest.mock import patch
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


class FixedRandom(random.Random):
    def __init__(self, value):
        super().__init__(7)
        self.value = value

    def random(self):
        return self.value


def test_full_view_geometry_and_255_foreground():
    mask = np.zeros((320, 640), dtype=np.uint8)
    mask[:, :100] = 255
    image = Image.fromarray(np.repeat(mask[..., None], 3, axis=2))
    pairs = [(image, Image.fromarray(mask), [(0, 0, 320, 320)], [1.])]
    policy = train.MixedViewPolicy(pairs)
    for probability, expected in ((0., 100 / 640), (.9, 100 / 320)):
        images, target, binary = policy.batch([0], FixedRandom(probability), 'cpu')
        assert images[0].size == (320, 320)
        assert binary.dtype == torch.bool and binary.shape == (1, 320, 320)
        assert target.shape == (1, 160, 160)
        assert abs(float(binary.float().mean()) - expected) < 1e-7
        assert abs(float(target.mean()) - expected) < 1e-7
    assert sorted(policy.epoch_order(random.Random(1))) == [0, 0]


def test_original_resolution_metric_and_empty_image_accounting():
    masks = [np.array([[255, 0], [0, 0]]), np.zeros((1, 3), dtype=np.uint8)]
    probabilities = [torch.tensor([[.9, .8], [.1, .1]]), torch.zeros(1, 3)]
    value = train.metrics(probabilities, masks, .5)
    assert value['positive_image_iou'] == .5
    assert value['foreground_iou'] == .5
    assert value['empty_false_positive_rate'] == 0.
    only_positive = train.metrics(probabilities[:1], masks[:1], .5)
    assert only_positive['empty_false_positive_rate'] is None
    assert value['per_image'][1]['foreground_iou'] is None
    assert value['per_image'][0]['tp'] == 1


def test_load_images_without_any_mask_access_and_reject_multiclass(tmp_path):
    (tmp_path / 'images').mkdir()
    (tmp_path / 'masks').mkdir()
    Image.new('RGB', (320, 320)).save(tmp_path / 'images/image.png')
    rows = [('images/image.png', 'masks/absent.png')]
    pairs = train.load_pairs(tmp_path, rows, with_masks=False)
    assert pairs[0][1] is None
    mask = np.zeros((320, 320), dtype=np.uint8)
    mask[0, 0] = 2
    Image.fromarray(mask).save(tmp_path / 'masks/absent.png')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'binary labels'):
        train.load_pairs(tmp_path, rows)


def test_gradients_cannot_be_hidden_by_auxiliary_groups():
    live = torch.nn.Parameter(torch.ones(1))
    disconnected = torch.nn.Parameter(torch.ones(1))
    live.square().sum().backward()
    with unittest.TestCase().assertRaisesRegex(RuntimeError, 'missing'):
        train.assert_gradients({'live': [live], 'missing': [disconnected]})


class TinyTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(.5))
        self.register_buffer('prototype', torch.tensor(2.))

    def predict_image(self, image, batch, global_weight):
        return self.value.expand(image.height, image.width)


def test_checkpoint_restores_trainable_and_prompt_buffers():
    model = TinyTeacher()
    state = {'trainable': train.tuned_state(model), 'buffers': {'prototype': model.prototype.clone()}}
    with torch.no_grad():
        model.value.fill_(-7)
        model.prototype.fill_(9)
    train.restore_checkpoint(model, state)
    assert model.value.item() == .5 and model.prototype.item() == 2.
    with unittest.TestCase().assertRaisesRegex(ValueError, 'parameter names'):
        train.restore(model, {})


def test_export_requires_completed_checkpoint_before_any_data_access(tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('Dataset access before training done')
    args = SimpleNamespace(output=tmp_path)
    with patch.object(train, 'load_pairs', forbidden):
        with unittest.TestCase().assertRaisesRegex(ValueError, 'before training'):
            train.export(args, None, tmp_path, {}, {})


def test_export_seals_probabilities_before_test_labels(tmp_path):
    data, output = tmp_path / 'data', tmp_path / 'output'
    (data / 'images').mkdir(parents=True)
    (data / 'masks').mkdir()
    for name in ('val.png', 'test.png'):
        Image.new('RGB', (12, 8)).save(data / 'images' / name)
        Image.new('L', (12, 8), 255).save(data / 'masks' / name)
    config = {'architecture': 'mock', 'global_weight': .25}
    model = TinyTeacher()
    state = {'config': config, 'trainable': train.tuned_state(model),
             'buffers': {'prototype': model.prototype.clone()}, 'threshold': .55, 'selected': 1}
    train.save(output / 'best.pth', state)
    train.write_json(output / 'training.done.json', {'best_checkpoint_sha256': train.sha(output / 'best.pth')})
    original = train.load_pairs
    read_test = []
    def audited(data, rows, with_masks=True):
        if rows[0][0] == 'images/test.png' and with_masks:
            assert (output / 'predictions.probabilities.pth').exists()
            read_test.append(True)
        return original(data, rows, with_masks)
    args = SimpleNamespace(output=output, batch=4, task_id='foliage_pm')
    with patch.object(train, 'load_pairs', audited):
        train.export(args, model, data,
                     {'val': [('images/val.png', 'masks/val.png')], 'test': [('images/test.png', 'masks/test.png')]}, config)
    assert read_test == [True]
    result = json.loads((output / 'export.metrics.json').read_text())
    assert result['threshold'] == .55
    assert result['splits']['test']['selected_threshold']['positive_image_iou'] == 1.
    assert result['splits']['test']['selected_threshold']['empty_false_positive_rate'] is None
    # A changed selected checkpoint invalidates a previous training completion.
    train.save(output / 'best.pth', {'changed': True})
    with unittest.TestCase().assertRaisesRegex(ValueError, 'changed after'):
        train.require_completed(output)


def test_cli_long_training_and_portable_device_boundary():
    base = ['train', '--manifest', '/m', '--task-config', '/t', '--weights', '/w',
            '--output', '/o', '--class-id', 'custom_host_disease', '--clip-weights', '/c', '--rgb-weights', '/r']
    args = train.parse_args(base)
    assert args.batch * args.accumulate == 12
    assert args.epochs == 1000 and args.patience == 60 and args.batch == 12 and args.accumulate == 1
    with unittest.TestCase().assertRaises(SystemExit):
        train.parse_args(base + ['--patience', '59'])
    with unittest.TestCase().assertRaises(SystemExit):
        train.parse_args(base + ['--unknown-option', 'value'])
    for devices in (0, 2):
        with patch.object(torch.cuda, 'device_count', return_value=devices):
            with unittest.TestCase().assertRaisesRegex(ValueError, 'exactly one CUDA'):
                train.setup(args)



def test_constant_baselines_distinguish_canopy_prevalence():
    mask = Image.fromarray(np.array([[255, 255], [255, 0]], dtype=np.uint8))
    values = train.constant_baselines([(Image.new('RGB', (2, 2)), mask, [], [])])
    assert values['all_foreground']['positive_image_iou'] == .75
    assert values['all_background']['positive_image_iou'] == 0.


def test_training_crash_recovery_and_full_patience(tmp_path):
    """A newer best survives a failure before latest, then gets all 80 epochs."""
    class TrainingToy(TinyTeacher):
        def forward(self, images):
            return {'logits': self.value.expand(len(images), 2, 2)}

        def loss(self, output, target, binary):
            return torch.nn.functional.binary_cross_entropy_with_logits(output['logits'], target)

    class PolicyToy:
        def __init__(self, pairs):
            pass

        def epoch_order(self, rng):
            return [0, 1]

        def batch(self, draws, rng, device):
            return [None] * len(draws), torch.zeros(len(draws), 2, 2), torch.zeros(len(draws), 4, 4)

    splits = {'train': [('images/train.png', 'masks/train.png')], 'val': [('images/val.png', 'masks/val.png')],
              'test': [('images/test.png', 'masks/test.png')]}
    pair = (Image.new('RGB', (2, 2)), Image.new('L', (2, 2), 255), [], [])
    opened = []
    def load(data, rows):
        assert rows != splits['test']
        opened.append(rows)
        return [pair]

    validations = []
    def validation(model, pairs, batch):
        validations.append(True)
        metric = {'positive_image_iou': .2 if len(validations) == 1 else .3, 'threshold': .5}
        return [torch.full((2, 2), .6)], metric, metric

    original_save = train.save
    interrupted = []
    def interrupted_save(path, state):
        if Path(path).name == 'latest.pth' and state['epoch'] == 1 and not interrupted:
            interrupted.append(True)
            raise RuntimeError('simulated crash between best and latest')
        original_save(path, state)

    args = SimpleNamespace(output=tmp_path, epochs=1000, patience=80, batch=2, accumulate=2,
                           validate_every=20, seed=42)
    config = {'splits': splits}
    model = TrainingToy()
    params = {'toy': ([model.value], .001)}
    with patch.multiple(train, load_pairs=load, MixedViewPolicy=PolicyToy, validate=validation,
                        save=interrupted_save, log=lambda *a, **k: None,
                        rng_state=lambda: {'cpu': torch.get_rng_state()},
                        restore_rng=lambda value: torch.set_rng_state(value['cpu'])):
        with patch.object(torch.cuda, 'max_memory_allocated', return_value=0):
            with unittest.TestCase().assertRaisesRegex(RuntimeError, 'simulated crash'):
                train.train(args, model, params, tmp_path, splits, config)
            assert torch.load(tmp_path / 'latest.pth', weights_only=True)['epoch'] == 0
            assert torch.load(tmp_path / 'best.pth', weights_only=True)['epoch'] == 1
            train.train(args, model, params, tmp_path, splits, config)
    done = json.loads((tmp_path / 'training.done.json').read_text())
    assert done['selected_epoch'] == 1
    assert done['epochs'] == 81 and done['reason'] == 'patience'
    assert done['trained_selection'] is True
    assert len(validations) == 7  # includes forced final validation at epoch 81
    assert done['best_checkpoint_sha256'] == train.sha(tmp_path / 'best.pth')



def test_setup_custom_task_explicit_foundations_and_json_config(tmp_path):
    from test_data import fixture, prepare
    data, csvs, groups, tasks, manifest = fixture(tmp_path)
    prepare.prepare_manifest(data, csvs, groups, manifest, 'custom_organ')
    foundations = {}
    for key in ('sam', 'clip', 'rgb'):
        foundations[key] = tmp_path / (key + '.pth')
        foundations[key].write_bytes(key.encode())
    args = train.parse_args(['train', '--manifest', str(manifest), '--task-config', str(tasks),
                             '--task-id', 'custom_organ', '--weights', str(foundations['sam']),
                             '--clip-weights', str(foundations['clip']), '--rgb-weights', str(foundations['rgb']),
                             '--output', str(tmp_path / 'run')])
    received = {}
    class Model(torch.nn.Module):
        architecture_version = 'mock_v1'
        def __init__(self, processor, task_config, rgb_weights, clip_weights=None):
            super().__init__()
            self.rgb = torch.nn.Parameter(torch.ones(1))
            received.update(task=task_config, rgb=rgb_weights, clip=clip_weights)
        def parameter_groups(self):
            return {'rgb_encoder': ([self.rgb], .001)}
    modules = {'models.sam_clip': SimpleNamespace(UnifiedTeacher=Model),
               'sam3.model.sam3_image_processor': SimpleNamespace(Sam3Processor=lambda sam, device: sam),
               'utils.sam3_compat': SimpleNamespace(build_sam3=lambda path, device: torch.nn.Identity())}
    with patch.dict(sys.modules, modules), patch.object(torch.cuda, 'device_count', return_value=1):
        with patch.object(train, 'log', lambda *args, **kwargs: None):
            model, params, root, splits, config = train.setup(args)
    assert root == data
    assert received['clip'] == foundations['clip'] and received['rgb'] == foundations['rgb']
    assert received['task']['class_id'] == 'custom_organ' and received['task']['enabled'] is True
    assert config['foundation']['clip']['sha256'] == train.sha(foundations['clip'])
    assert json.loads(json.dumps(config)) == config
    assert json.loads((args.output / 'config.json').read_text()) == config
    assert config['patience'] == 60 and 'physical_gpu' not in config
    assert not torch.cuda.is_initialized()


def load_tests(loader, standard_tests, pattern):
    import inspect
    suite = unittest.TestSuite()
    for name, function in sorted(globals().items()):
        if name.startswith('test_') and callable(function):
            if inspect.signature(function).parameters:
                def run(function=function):
                    with tempfile.TemporaryDirectory() as temp:
                        function(Path(temp))
            else:
                run = function
            suite.addTest(unittest.FunctionTestCase(run, description=name))
    return suite


if __name__ == '__main__':
    unittest.main()
