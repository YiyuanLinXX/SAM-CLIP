"""Evaluate saved inference masks against an explicitly declared data split."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from train import metrics
from utils.data import load_manifest, read_binary_mask, resolve_sample


def evaluate(manifest, task_config, task_id, predictions, split):
    loaded = load_manifest(manifest, task_config, task_id)
    folder = Path(predictions)
    inference = json.loads((folder / 'inference.json').read_text())
    if inference['class_id'] != task_id:
        raise ValueError('Inference outputs belong to a different task')
    records = {row['image']: row for row in inference['images']}
    if len(records) != len(inference['images']):
        raise ValueError('Duplicate image names in inference records')
    rows = loaded['splits'][split]
    basenames = [Path(image).name for image, _ in rows]
    if len(set(basenames)) != len(basenames):
        raise ValueError('Folder inference requires unique image basenames')
    probability, truth = [], []
    for image_name, mask_name in rows:
        name = Path(image_name).name
        if name not in records:
            raise ValueError(f'Missing prediction: {name}')
        filename = records[name]['mask']
        if Path(filename).name != filename:
            raise ValueError('Inference mask filename must be a basename')
        mask = read_binary_mask(resolve_sample(loaded['data'], mask_name, 'masks'))
        prediction = read_binary_mask(folder / filename, mask.size)
        probability.append(np.asarray(prediction).astype(np.float32) / 255.)
        truth.append(mask)
    return {'task_id': task_id, 'split': split, 'prediction_threshold': inference['threshold'],
            'checkpoint_sha256': inference['checkpoint_sha256'],
            'note': 'Metrics on saved binary masks; no test-set threshold tuning.',
            'metrics': metrics(probability, truth, .5), 'provenance': loaded['provenance']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'task-config', 'predictions', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    args = parser.parse_args()
    report = evaluate(args.manifest, args.task_config, args.task_id, args.predictions, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in report['metrics'].items() if k != 'per_image'}, indent=2))


if __name__ == '__main__':
    main()
