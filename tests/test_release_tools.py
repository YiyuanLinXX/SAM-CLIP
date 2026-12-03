"""CPU integration checks for multi-teacher split auditing and saved-mask metrics."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_data import fixture, prepare
from utils.eval_all import evaluate

spec = importlib.util.spec_from_file_location('audit_manifests', Path(__file__).resolve().parents[1] / 'datasets/audit_manifests.py')
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)


class ReleaseToolsTest(unittest.TestCase):
    def test_cross_teacher_source_and_exact_rgb_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = fixture(root / 'first')
            second = fixture(root / 'second')
            for index, split in enumerate(('train', 'val', 'test')):
                Image.new('RGB', (12, 8), (10 + index * 40, 20, 30)).save(second[0] / 'images' / (split + '.png'))
            for data, csvs, groups, config, manifest in (first, second):
                prepare.prepare_manifest(data, csvs, groups, manifest, 'custom_organ')
            self.assertTrue(audit_module.audit([first[4], second[4]])['passed'])
            # Individually valid second manifest; its train source was held out
            # by a different teacher, which a per-manifest check cannot detect.
            value = json.loads(second[4].read_text())
            value['splits']['train'][0]['source_group'] = 'source_test'
            # Give the second test a distinct group to keep that manifest valid.
            value['splits']['test'][0]['source_group'] = 'second_test'
            second[4].write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'Cross-teacher'):
                audit_module.audit([first[4], second[4]])
            # Restore groups, then insert the other teacher's test RGB into train.
            shutil.copyfile(first[0] / 'images/test.png', second[0] / 'images/train.png')
            prepare.prepare_manifest(second[0], second[1], second[2], second[4], 'custom_organ')
            with self.assertRaisesRegex(ValueError, 'Cross-teacher'):
                audit_module.audit([first[4], second[4]])

    def test_saved_inference_masks_and_nested_manifest_give_exact_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, csvs, groups, config, manifest = fixture(root)
            nested = data / 'images/nested'
            nested.mkdir()
            (data / 'images/test.png').rename(nested / 'test.png')
            mapping = json.loads(groups.read_text())
            mapping['images/nested/test.png'] = mapping.pop('images/test.png')
            groups.write_text(json.dumps(mapping))
            csvs['test'].write_text('images/nested/test.png,masks/test.png\n')
            prepare.prepare_manifest(data, csvs, groups, manifest, 'custom_organ')
            predictions = root / 'predictions'
            predictions.mkdir()
            shutil.copyfile(data / 'masks/test.png', predictions / 'test.png.mask.png')
            (predictions / 'inference.json').write_text(json.dumps({
                'class_id': 'custom_organ', 'threshold': .55, 'checkpoint_sha256': 'a' * 64,
                'images': [{'image': 'test.png', 'mask': 'test.png.mask.png', 'height': 8, 'width': 12}]}))
            output = root / 'metrics.json'
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'utils/eval_all.py'),
                       '--manifest', str(manifest), '--task-config', str(config), '--task-id', 'custom_organ',
                       '--predictions', str(predictions), '--split', 'test', '--output', str(output)]
            subprocess.run(command, capture_output=True, text=True, check=True)
            result = json.loads(output.read_text())
            self.assertEqual(result['prediction_threshold'], .55)
            for metric in ('foreground_iou', 'foreground_dice', 'positive_image_iou', 'image_miou', 'dataset_miou'):
                self.assertEqual(result['metrics'][metric], 1.)
            self.assertIsNone(result['metrics']['empty_false_positive_rate'])

    def test_subdirectories_with_duplicate_basenames_are_explicitly_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, csvs, groups, config, manifest = fixture(root)
            for name in ('site_a', 'site_b'):
                (data / 'images' / name).mkdir()
            (data / 'images/test.png').rename(data / 'images/site_a/test.png')
            Image.new('RGB', (12, 8), (120, 20, 30)).save(data / 'images/site_b/test.png')
            shutil.copyfile(data / 'masks/test.png', data / 'masks/test_second.png')
            mapping = json.loads(groups.read_text())
            source = mapping.pop('images/test.png')
            mapping.update({'images/site_a/test.png': source, 'images/site_b/test.png': source})
            groups.write_text(json.dumps(mapping))
            csvs['test'].write_text('images/site_a/test.png,masks/test.png\nimages/site_b/test.png,masks/test_second.png\n')
            prepare.prepare_manifest(data, csvs, groups, manifest, 'custom_organ')
            predictions = root / 'predictions'
            predictions.mkdir()
            (predictions / 'inference.json').write_text(json.dumps({
                'class_id': 'custom_organ', 'threshold': .5, 'checkpoint_sha256': 'a' * 64,
                'images': [{'image': 'test.png', 'mask': 'test.png.mask.png'}]}))
            with self.assertRaisesRegex(ValueError, 'unique image basenames'):
                evaluate(manifest, config, 'custom_organ', predictions, 'test')


if __name__ == '__main__':
    unittest.main()
