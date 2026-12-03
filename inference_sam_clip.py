"""Predict binary masks and optional probabilities at original image resolution."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from utils.checkpoint import load_teacher, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'weights', 'clip-weights', 'rgb-weights', 'input', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--save-probabilities', action='store_true')
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('Batch must be positive')
    if torch.cuda.device_count() != 1:
        parser.error('Expose one CUDA GPU with CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in extensions) if args.input.is_dir() else [args.input]
    if not files or any(not p.is_file() for p in files):
        parser.error('No valid input images')
    if (args.output / 'inference.json').exists():
        parser.error('Output already has an inference index; choose a new directory')
    args.output.mkdir(parents=True, exist_ok=True)
    for p in files:
        for suffix in ('.mask.png', '.prob.npy'):
            if (args.output / (p.name + suffix)).exists():
                parser.error(f'Output already exists for {p.name}')
    model, state = load_teacher(args.checkpoint, args.weights, args.clip_weights, args.rgb_weights)
    records = []
    for path in files:
        with Image.open(path) as source:
            image = source.convert('RGB')
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model.predict_image(image, batch=args.batch, global_weight=state['global_weight'])
        probability = logits.sigmoid().float().cpu().numpy()
        elapsed = time.perf_counter() - start
        mask_name = path.name + '.mask.png'
        Image.fromarray((probability >= state['threshold']).astype(np.uint8) * 255).save(args.output / mask_name)
        if args.save_probabilities:
            np.save(args.output / (path.name + '.prob.npy'), probability)
        records.append({'image': path.name, 'mask': mask_name, 'height': image.height,
                        'width': image.width, 'inference_seconds': elapsed})
        print(f'{path.name}: {elapsed:.3f}s', flush=True)
    report = {'architecture': state['architecture'], 'class_id': state['class_id'],
              'checkpoint_sha256': sha256(args.checkpoint), 'threshold': state['threshold'],
              'global_weight': state['global_weight'], 'images': records,
              'timing_note': 'Model inference and GPU-to-CPU transfer; excludes loading and file writing. Not an Orin benchmark.'}
    (args.output / 'inference.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
