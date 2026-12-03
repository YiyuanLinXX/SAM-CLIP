"""Audit existing grouped binary splits; this command does not create random splits.

CSV rows have no header: images/example.jpg,masks/example.png.
Groups JSON maps every CSV image path to its acquisition/source group.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import (SCHEMA, SPLITS, read_binary_mask, resolve_sample,
                        rgb_fingerprint, sha256, validate_records)


def prepare_manifest(dataset_root, csv_paths, groups_path, output, task_id, fold=None):
    root, output = Path(dataset_root).expanduser().resolve(), Path(output).resolve()
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError('An explicit task_id is required')
    if not root.is_dir() or set(csv_paths) != set(SPLITS):
        raise ValueError('Provide a dataset directory and train/val/test CSV files')
    groups = json.loads(Path(groups_path).read_text())
    if not isinstance(groups, dict):
        raise ValueError('Groups JSON must map image paths to source-group strings')
    used, splits = set(), {}
    for split in SPLITS:
        records = []
        with Path(csv_paths[split]).open(newline='') as stream:
            for line, row in enumerate(csv.reader(stream), 1):
                if not row or all(not value.strip() for value in row):
                    continue
                if len(row) != 2:
                    raise ValueError(f'{split} CSV line {line} must have exactly image,mask columns without header')
                image, mask = (value.strip() for value in row)
                image_path = resolve_sample(root, image, 'images')
                mask_path = resolve_sample(root, mask, 'masks')
                group = groups.get(image)
                if not isinstance(group, str) or not group.strip():
                    raise ValueError(f'Missing explicit source group for {image}')
                digest, (width, height) = rgb_fingerprint(image_path)
                read_binary_mask(mask_path, (width, height))
                records.append({'image': image, 'mask': mask, 'source_group': group,
                                'image_rgb_sha256': digest, 'width': width, 'height': height})
                used.add(image)
        splits[split] = records
    if used != set(groups):
        raise ValueError('Groups mapping must cover exactly the image paths in the three CSV files')
    validate_records(root, splits, verify_images=False)
    manifest = {'schema': SCHEMA, 'task_id': task_id,
                'dataset_root': os.path.relpath(root, output.parent),
                'mask_policy': {'foreground_values': [1, 255], 'background_value': 0, 'ignore_values': []},
                'splits': splits,
                'preparation': {'groups_sha256': sha256(groups_path),
                                'csv_sha256': {key: sha256(value) for key, value in csv_paths.items()},
                                'note': 'Preserved explicit splits; no random crop-level splitting was performed.'}}
    if fold is not None:
        if type(fold) is not int or fold < 0:
            raise ValueError('Fold must be a nonnegative integer')
        manifest['fold'] = fold
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp')
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    for split in SPLITS:
        parser.add_argument('--' + split + '-csv', type=Path, required=True)
    parser.add_argument('--groups', type=Path, required=True,
                        help='JSON object mapping images/relative/path to acquisition/source group')
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = prepare_manifest(args.dataset_root, {key: getattr(args, key + '_csv') for key in SPLITS},
                              args.groups, args.output, args.task_id, args.fold)
    print(json.dumps({'manifest': str(args.output.resolve()),
                      'counts': {key: len(value) for key, value in result['splits'].items()}}))


if __name__ == '__main__':
    main()
