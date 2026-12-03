"""Explicit binary splits with source-group and decoded-RGB leakage checks.

Dataset preparation audits masks. Loading a manifest checks images and metadata
but never opens masks, so training does not inspect held-out test labels.
"""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

SCHEMA = 'wb_samclip_binary_v1'
SPLITS = ('train', 'val', 'test')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_sample(root, relative, kind):
    """Accept only dataset-relative paths within images/ or masks/."""
    if not isinstance(relative, str) or not relative or '\\' in relative:
        raise ValueError('Sample paths must be nonempty POSIX relative paths')
    path = PurePosixPath(relative)
    if path.is_absolute() or len(path.parts) < 2 or path.parts[0] != kind or '..' in path.parts:
        raise ValueError(f'Expected a relative {kind}/... path: {relative}')
    root = Path(root).resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root / kind):
        raise ValueError(f'Sample path escapes {kind}/: {relative}')
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def rgb_fingerprint(path):
    """Fingerprint decoded RGB pixels and geometry, not JPEG/PNG file bytes."""
    with Image.open(path) as source:
        image = source.convert('RGB')
        digest = hashlib.sha256()
        digest.update(f'RGB:{image.width}:{image.height}:'.encode('ascii'))
        digest.update(image.tobytes())
        return digest.hexdigest(), image.size


def read_binary_mask(path, expected_size=None):
    with Image.open(path) as source:
        raw = np.asarray(source)
        if raw.ndim != 2 or not np.isin(raw, (0, 1, 255)).all():
            raise ValueError(f'Expected scalar binary labels 0/1/255; no ignore or multiclass values: {path}')
        mask = Image.fromarray((raw > 0).astype(np.uint8) * 255)
    if expected_size is not None and mask.size != tuple(expected_size):
        raise ValueError(f'Image/mask geometries differ: {path}')
    return mask


def load_task_config(path, task_id):
    document = json.loads(Path(path).read_text())
    task = document.get('tasks', {}).get(task_id)
    if not isinstance(task, dict) or task.get('enabled', True) is not True:
        raise ValueError(f'Task is missing or disabled: {task_id}')
    if (task.get('mode', 'binary') != 'binary' or task.get('ignore_values', [])
            or task.get('ignore_index') is not None):
        raise ValueError('This release supports binary tasks with no ignore values only')
    for name in ('sam_prompts', 'clip_positive', 'clip_negative'):
        values = task.get(name)
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f'Task requires a nonempty list of strings: {name}')
    if len(task['sam_prompts']) != 2:
        raise ValueError('The shared architecture requires exactly two SAM prompt slots')
    return {**task, 'enabled': True, 'class_id': task_id}


def validate_records(root, splits, verify_images=True):
    """Check explicit partitions; never invent or randomly divide crop groups."""
    if not isinstance(splits, dict) or set(splits) != set(SPLITS):
        raise ValueError('Manifest requires exactly train/val/test splits')
    seen_paths, mask_paths = {}, {}
    group_split, rgb_split = {}, {}
    normalized = {}
    for split in SPLITS:
        records = splits[split]
        if not isinstance(records, list) or not records:
            raise ValueError(f'{split} must contain at least one explicit pair')
        normalized[split] = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError('Split entries must be objects with image/mask/group/RGB hash')
            image, mask = record.get('image'), record.get('mask')
            image_path = resolve_sample(root, image, 'images')
            mask_path = resolve_sample(root, mask, 'masks')  # Existence only; no label reads.
            if image_path in seen_paths or mask_path in mask_paths:
                raise ValueError('An image or mask path occurs more than once in the manifest')
            seen_paths[image_path], mask_paths[mask_path] = split, split
            group = record.get('source_group')
            digest = record.get('image_rgb_sha256')
            if not isinstance(group, str) or not group.strip():
                raise ValueError('Every sample requires an explicit source_group')
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in '0123456789abcdef' for c in digest)):
                raise ValueError('Every sample requires a decoded RGB SHA256')
            if verify_images:
                actual, shape = rgb_fingerprint(image_path)
                if digest != actual:
                    raise ValueError(f'Image RGB fingerprint changed since preparation: {image}')
                if record.get('width') != shape[0] or record.get('height') != shape[1]:
                    raise ValueError(f'Image geometry changed since preparation: {image}')
            if group in group_split and group_split[group] != split:
                raise ValueError(f'Source group crosses splits: {group}')
            if digest in rgb_split and rgb_split[digest] != split:
                raise ValueError('Exact decoded RGB pixels cross splits')
            group_split[group], rgb_split[digest] = split, split
            normalized[split].append((image, mask))
    return normalized


def load_manifest(path, task_config_path, task_id, fold=None, dataset_root=None):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != SCHEMA:
        raise ValueError(f'Expected manifest schema {SCHEMA}; use datasets/prepare_manifest.py')
    if manifest.get('task_id') != task_id:
        raise ValueError('Manifest belongs to a different binary task')
    if fold is not None and manifest.get('fold') != fold:
        raise ValueError('Requested fold differs from the explicitly prepared manifest')
    task = load_task_config(task_config_path, task_id)
    root_value = dataset_root if dataset_root is not None else manifest.get('dataset_root')
    if not isinstance(root_value, (str, Path)) or not str(root_value):
        raise ValueError('Manifest requires dataset_root or --data-root override')
    root = Path(root_value).expanduser()
    if dataset_root is None and not root.is_absolute():
        root = path.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if manifest.get('mask_policy') != {'foreground_values': [1, 255], 'background_value': 0, 'ignore_values': []}:
        raise ValueError('Manifest must declare binary 0/1/255 labels without ignore')
    splits = validate_records(root, manifest.get('splits'))
    return {'data': root, 'splits': splits, 'task': task, 'task_id': task_id,
            'provenance': {'manifest': str(path), 'manifest_sha256': sha256(path),
                           'task_config_sha256': sha256(task_config_path),
                           'schema': SCHEMA, 'fold': manifest.get('fold'),
                           'counts': {key: len(rows) for key, rows in splits.items()},
                           'source_group_and_rgb_isolation': True,
                           'rgb_hashes_verified_against_images': True,
                           'masks_read_by_manifest_loader': False,
                           'source_group_semantics': 'User-supplied acquisition/source groups; not inferred from filenames.'}}


def load_pairs(data, rows, with_masks=True):
    from utils.geometry import boxes
    pairs = []
    for image_name, mask_name in rows:
        with Image.open(resolve_sample(data, image_name, 'images')) as source:
            image = source.convert('RGB')
        mask = read_binary_mask(resolve_sample(data, mask_name, 'masks'), image.size) if with_masks else None
        coordinates = boxes(*image.size)
        weights = ([math.sqrt(1 + np.count_nonzero(np.asarray(mask.crop(box))))
                    for box in coordinates] if with_masks else None)
        pairs.append((image, mask, coordinates, weights))
    return pairs
