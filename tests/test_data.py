"""Portable manifest creation/loading tests; no SAM/CLIP or CUDA required."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import load_manifest, load_pairs, load_task_config

spec = importlib.util.spec_from_file_location('prepare_manifest', Path(__file__).resolve().parents[1] / 'datasets/prepare_manifest.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def fixture(root):
    data = root / 'data'
    (data / 'images').mkdir(parents=True)
    (data / 'masks').mkdir()
    groups, csvs = {}, {}
    for index, split in enumerate(('train', 'val', 'test')):
        name = split + '.png'
        Image.new('RGB', (12, 8), (index * 40, 20, 30)).save(data / 'images' / name)
        mask = np.zeros((8, 12), dtype=np.uint8)
        mask[:, :6] = 255
        Image.fromarray(mask).save(data / 'masks' / name)
        groups['images/' + name] = 'source_' + split
        csvs[split] = root / (split + '.csv')
        csvs[split].write_text(f'images/{name},masks/{name}\n')
    groups_path = root / 'groups.json'
    groups_path.write_text(json.dumps(groups))
    config_path = root / 'tasks.json'
    config_path.write_text(json.dumps({'tasks': {'custom_organ': {
        'sam_prompts': ['organ', 'target organ'], 'clip_positive': ['target'], 'clip_negative': ['other']}}}))
    manifest = root / 'manifests' / 'data.json'
    return data, csvs, groups_path, config_path, manifest


class DataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data, self.csvs, self.groups, self.config, self.manifest = fixture(self.root)

    def prepare(self):
        return prepare.prepare_manifest(self.data, self.csvs, self.groups, self.manifest, 'custom_organ')

    def test_prepare_cli_load_without_test_labels_and_255(self):
        command = [sys.executable, str(Path(prepare.__file__)), '--dataset-root', str(self.data),
                   '--groups', str(self.groups), '--task-id', 'custom_organ', '--output', str(self.manifest)]
        for key, value in self.csvs.items():
            command.extend(['--' + key + '-csv', str(value)])
        run = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(run.stdout)['counts'], {'train': 1, 'val': 1, 'test': 1})
        original = Image.open
        opened = []
        def audited(path, *args, **kwargs):
            self.assertNotIn('masks', Path(path).parts)
            opened.append(str(path))
            return original(path, *args, **kwargs)
        with patch('PIL.Image.open', audited):
            loaded = load_manifest(self.manifest, self.config, 'custom_organ')
        self.assertEqual(len(opened), 3)
        self.assertEqual(loaded['data'], self.data)
        self.assertTrue(loaded['task']['enabled'])
        json.dumps(loaded['provenance'])
        pair = load_pairs(loaded['data'], loaded['splits']['train'])[0]
        self.assertEqual(np.count_nonzero(pair[1]), 48)
        self.assertEqual(np.asarray(pair[1]).max(), 255)

    def test_cross_split_groups_rejected(self):
        groups = json.loads(self.groups.read_text())
        groups['images/val.png'] = groups['images/train.png']
        self.groups.write_text(json.dumps(groups))
        with self.assertRaisesRegex(ValueError, 'Source group crosses'):
            self.prepare()
        self.assertFalse(self.manifest.exists())

    def test_exact_rgb_across_splits_rejected(self):
        with Image.open(self.data / 'images/train.png') as image:
            image.save(self.data / 'images/test.png')
        with self.assertRaisesRegex(ValueError, 'RGB pixels cross'):
            self.prepare()

    def test_no_random_group_fallback_and_no_multiclass_binarization(self):
        groups = json.loads(self.groups.read_text())
        del groups['images/train.png']
        self.groups.write_text(json.dumps(groups))
        with self.assertRaisesRegex(ValueError, 'Missing explicit source group'):
            self.prepare()
        groups['images/train.png'] = 'source_train'
        self.groups.write_text(json.dumps(groups))
        Image.new('L', (12, 8), 2).save(self.data / 'masks/train.png')
        with self.assertRaisesRegex(ValueError, 'no ignore or multiclass'):
            self.prepare()

    def test_loader_rechecks_actual_rgb_and_metadata_isolation(self):
        self.prepare()
        Image.new('RGB', (12, 8), (111, 22, 33)).save(self.data / 'images/train.png')
        with self.assertRaisesRegex(ValueError, 'fingerprint changed'):
            load_manifest(self.manifest, self.config, 'custom_organ')

    def test_dataset_relocation_and_task_identity(self):
        self.prepare()
        relocated = self.root / 'moved'
        self.data.rename(relocated)
        loaded = load_manifest(self.manifest, self.config, 'custom_organ', dataset_root=relocated)
        self.assertEqual(loaded['data'], relocated)
        relative = os.path.relpath(relocated, Path.cwd())
        self.assertEqual(load_manifest(self.manifest, self.config, 'custom_organ', dataset_root=relative)['data'], relocated)
        with self.assertRaisesRegex(ValueError, 'different binary task'):
            load_manifest(self.manifest, self.config, 'wrong', dataset_root=relocated)

    def test_path_escape_rejected_and_rgb_masks_not_silently_grayscaled(self):
        self.csvs['train'].write_text('images/../../outside.png,masks/train.png\n')
        with self.assertRaisesRegex(ValueError, 'relative images'):
            self.prepare()
        self.csvs['train'].write_text('images/train.png,masks/train.png\n')
        Image.new('RGB', (12, 8), (255, 255, 255)).save(self.data / 'masks/train.png')
        with self.assertRaisesRegex(ValueError, 'scalar binary'):
            self.prepare()

    def test_custom_tasks_keep_prompt_shape_but_no_local_class_binding(self):
        task = load_task_config(self.config, 'custom_organ')
        self.assertEqual(task['class_id'], 'custom_organ')
        config = json.loads(self.config.read_text())
        config['tasks']['custom_organ']['sam_prompts'] = ['only one']
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, 'exactly two'):
            load_task_config(self.config, 'custom_organ')


if __name__ == '__main__':
    unittest.main()
