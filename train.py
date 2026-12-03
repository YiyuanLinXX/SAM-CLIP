"""Train one host-specific binary UnifiedTeacher from foundation checkpoints.

The same network serves every enabled task. Training uses 50% directly resized
full images and 50% native 320px tiles, with shared weights and augmentation.
Only the explicit export command may open test masks, after training is done.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from utils.augmentation import TrainingPolicy
from utils.data import load_pairs, load_manifest
from cfg import CUTOFFS, parse_args


def source_hashes():
    root = Path(__file__).resolve().parent
    paths = [root / 'train.py', root / 'cfg.py', root / 'datasets/prepare_manifest.py']
    for directory in ('models', 'utils'):
        paths.extend(sorted((root / directory).rglob('*.py')))
    if (root / 'requirements.txt').is_file():
        paths.append(root / 'requirements.txt')
    return {str(path.relative_to(root)): sha(path) for path in paths}


def log(event, **data):
    print(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'event': event, **data},
                     allow_nan=False), flush=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


@contextmanager
def output_lock(output):
    """Prevent two workers from training/exporting the same checkpoint directory."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.worker.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another worker owns {output}') from error
        yield



class MixedViewPolicy:
    """Apply synchronized augmentation to full and local views.

    Full images are anisotropically resized to 320x320, without letterboxing;
    nearest-neighbor mask resize precedes synchronized spatial augmentation.
    Each original contributes two draws per epoch, each independently 50/50.
    No connected-component or sparse-lesion weighting is imposed across classes.
    Local tile sampling is foreground-weighted with probability 0.65.
    """
    def __init__(self, pairs):
        if not pairs:
            raise ValueError('Empty training split')
        self.count = len(pairs)
        full = [(image.resize((320, 320), Image.Resampling.BILINEAR),
                 mask.resize((320, 320), Image.Resampling.NEAREST),
                 [(0, 0, 320, 320)], [1.]) for image, mask, _, _ in pairs]
        self.policy = TrainingPolicy(list(pairs) + full, sampling='live', foreground_loss=False)

    def epoch_order(self, rng):
        order = list(range(self.count)) * 2
        rng.shuffle(order)
        return order

    def batch(self, indices, rng, device):
        draws = [(idx + (self.count if rng.random() < .5 else 0), None) for idx in indices]
        images, target, binary, _ = self.policy.batch(draws, rng, device)
        return images, target, binary


def assert_gradients(groups):
    # Allow zero-initialized adapter down-projections within connected groups:
    # every parameter needs a finite gradient, each group needs a nonzero one.
    for name, values in groups.items():
        if not values or not all(p.grad is not None and bool(p.grad.isfinite().all()) for p in values):
            raise RuntimeError(f'Missing/nonfinite gradient in {name}')
        if not any(bool(p.grad.abs().max() > 0) for p in values):
            raise RuntimeError(f'Final loss is disconnected from {name}')


def tuned_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.named_parameters()
            if value.requires_grad}


def restore(model, state):
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError('Checkpoint trainable parameter names differ')
    with torch.no_grad():
        for name, value in parameters.items():
            if value.shape != state[name].shape:
                raise ValueError(f'Checkpoint shape differs: {name}')
            value.copy_(state[name])


def restore_checkpoint(model, state):
    restore(model, state['trainable'])
    buffers = dict(model.named_buffers())
    if buffers.keys() != state['buffers'].keys():
        raise ValueError('Checkpoint buffer names differ')
    with torch.no_grad():
        for name, value in buffers.items():
            if value.shape != state['buffers'][name].shape:
                raise ValueError(f'Checkpoint buffer shape differs: {name}')
            value.copy_(state['buffers'][name])


def rng_state():
    numpy = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [numpy[0], numpy[1].tolist(), *numpy[2:]],
            'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}


def restore_rng(state):
    random.setstate(state['python'])
    name, keys, pos, gaussian, cached = state['numpy']
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])


def checkpoint(model, optimizer, scheduler, config, epoch, best, selected, threshold):
    return {'config': config, 'epoch': epoch, 'best': best, 'selected': selected,
            'threshold': threshold, 'trainable': tuned_state(model),
            'buffers': {name: value.detach().cpu().clone() for name, value in model.named_buffers()},
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'rng': rng_state()}


def setup(args):
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one CUDA device via CUDA_VISIBLE_DEVICES for this worker')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    from models.sam_clip import UnifiedTeacher
    from sam3.model.sam3_image_processor import Sam3Processor
    from utils.sam3_compat import build_sam3

    loaded = load_manifest(args.manifest, args.task_config, args.task_id, args.fold, args.data_root)
    data, splits, provenance = loaded['data'], loaded['splits'], loaded['provenance']
    task_config = loaded['task']
    if any(not splits.get(split) for split in ('train', 'val', 'test')):
        raise ValueError('Train, validation and held-out test manifests must be nonempty')
    for split in ('train', 'val', 'test'):
        names = [str(row[0]) for row in splits[split]]
        if len(names) != len(set(names)):
            raise ValueError(f'Duplicate image in {split}')
        for other in ('train', 'val', 'test'):
            if other != split and set(names) & {str(row[0]) for row in splits[other]}:
                raise ValueError(f'Split leakage between {split} and {other}')
    config = {'schema_version': 1, 'architecture': UnifiedTeacher.architecture_version,
              'class_id': args.task_id, 'task_config': task_config, 'fold': provenance['fold'],
              'seed': args.seed, 'data': str(Path(data).resolve()),
              'manifest': str(args.manifest.resolve()), 'manifest_sha256': sha(args.manifest),
              'task_config_path': str(args.task_config.resolve()), 'task_config_sha256': sha(args.task_config),
              'provenance': provenance, 'splits': splits,
              'foundation': {name: {'path': str(path.resolve()), 'sha256': sha(path)} for name, path in
                             (('sam3', args.weights), ('clip', args.clip_weights), ('rgb', args.rgb_weights))},
              'code_sha256': source_hashes(),
              'torch_version': str(torch.__version__),
              'epochs': args.epochs, 'patience': args.patience, 'batch': args.batch,
              'accumulate': args.accumulate, 'validation_every': args.validate_every,
              'global_weight': .25, 'cutoffs': list(CUTOFFS), 'selection_metric': 'positive_image_iou',
              'training_policy': {'full_image_probability': .5, 'draws_per_image_per_epoch': 2,
                                  'full_image_resize': [320, 320], 'letterbox': False,
                                  'tile_sampling': 'live', 'foreground_extra_loss': False,
                                  'target': 'binary_mask_nearest_resize_then_avg_pool_2',
                                  'ignore_value': None, 'foreground_rule': 'mask > 0'},
              'freeze_rgb_encoder': False, 'initialization': 'official_sam3_clip_imagenet_rgb_random_heads'}
    config = json.loads(json.dumps(config, default=str))
    existing = args.output / 'config.json'
    if existing.exists() and json.loads(existing.read_text()) != config:
        raise ValueError('Output belongs to a different configuration or code revision')
    write_json(existing, config)
    sam = build_sam3(args.weights, device='cuda').eval().requires_grad_(False)
    processor = Sam3Processor(sam, device='cuda')
    model = UnifiedTeacher(processor, task_config, args.rgb_weights, clip_weights=args.clip_weights)
    params = model.parameter_groups()
    grouped = [id(p) for values, _ in params.values() for p in values]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if len(grouped) != len(set(grouped)) or set(grouped) != trainable:
        raise ValueError('Optimizer must cover every trainable parameter exactly once')
    if 'rgb_encoder' not in params or not all(p.requires_grad for p in params['rgb_encoder'][0]):
        raise ValueError('The ImageNet RGB encoder must be trainable for new tasks')
    log('initialized', class_id=args.task_id, fold=provenance['fold'],
        trainable={name: sum(p.numel() for p in values) for name, (values, _) in params.items()})
    return model, params, Path(data), splits, config


@torch.no_grad()
def predict(model, pairs, batch, global_weight=.25):
    model.eval()
    output = []
    for image, _, _, _ in pairs:
        value = model.predict_image(image, batch=batch, global_weight=global_weight).float()
        if tuple(value.shape) != (image.height, image.width) or not bool(value.isfinite().all()):
            raise RuntimeError('Prediction must be finite original-resolution logits')
        output.append(value.sigmoid().cpu())
    return output


def metrics(probabilities, masks, threshold):
    """Original-resolution per-image counts; supports unequal image geometries."""
    if not probabilities or len(probabilities) != len(masks):
        raise ValueError('Prediction/label counts differ or are empty')
    rows = []
    for probability, mask in zip(probabilities, masks):
        p = np.asarray(probability) >= threshold
        truth = np.asarray(mask) > 0
        if p.shape != truth.shape:
            raise ValueError('Prediction/label geometries differ')
        tp = int(np.count_nonzero(p & truth))
        fp = int(np.count_nonzero(p & ~truth))
        fn = int(np.count_nonzero(~p & truth))
        tn = int(np.count_nonzero(~p & ~truth))
        union, bg_union = tp + fp + fn, tn + fp + fn
        rows.append({'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                     'foreground_iou': tp / union if union else None,
                     'background_iou': tn / bg_union if bg_union else None,
                     'positive': bool(tp + fn)})
    mean = lambda xs: float(np.mean(xs)) if xs else None
    fg = mean([r['foreground_iou'] for r in rows if r['foreground_iou'] is not None])
    bg = mean([r['background_iou'] for r in rows if r['background_iou'] is not None])
    positive = mean([r['foreground_iou'] for r in rows if r['positive']])
    empty = [r for r in rows if not r['positive']]
    tp, fp, fn, tn = (sum(r[key] for r in rows) for key in ('tp', 'fp', 'fn', 'tn'))
    pooled_fg = tp / (tp + fp + fn) if tp + fp + fn else None
    pooled_bg = tn / (tn + fp + fn) if tn + fp + fn else None
    return {'threshold': threshold, 'images': len(rows), 'positive_images': len(rows) - len(empty),
            'positive_image_iou': positive, 'image_foreground_iou': fg,
            'foreground_iou': pooled_fg, 'foreground_dice': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'image_miou': (fg + bg) / 2 if fg is not None and bg is not None else None,
            'dataset_miou': (pooled_fg + pooled_bg) / 2 if pooled_fg is not None and pooled_bg is not None else None,
            'empty_false_positive_rate': mean([float(r['fp'] > 0) for r in empty]),
            'per_image': rows}


def validate(model, pairs, batch):
    probabilities = predict(model, pairs, batch)
    masks = [mask for _, mask, _, _ in pairs]
    candidates = [metrics(probabilities, masks, cutoff) for cutoff in CUTOFFS]
    if candidates[0]['positive_image_iou'] is None:
        raise ValueError('Validation requires foreground-positive images for the registered metric')
    # Stable max preserves the predeclared threshold order, starting at 0.5.
    chosen = max(candidates, key=lambda item: item['positive_image_iou'])
    return probabilities, chosen, candidates[0]


def constant_baselines(pairs):
    masks = [mask for _, mask, _, _ in pairs]
    shapes = [(mask.height, mask.width) for mask in masks]
    return {'all_foreground': metrics([torch.ones(shape) for shape in shapes], masks, .5),
            'all_background': metrics([torch.zeros(shape) for shape in shapes], masks, .5)}


def optimizer_and_scheduler(params, validate_every):
    optimizer = torch.optim.AdamW([{'params': values, 'lr': lr, 'name': name}
                                  for name, (values, lr) in params.items()], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=.5, patience=max(1, 30 // validate_every - 1),
        threshold=0., threshold_mode='abs', min_lr=[lr * .1 for _, lr in params.values()])
    return optimizer, scheduler


def save_validation(output, config, probabilities, chosen, fixed, epoch):
    save(output / 'validation.probabilities.pth',
         {'probabilities': probabilities, 'names': [row[0] for row in config['splits']['val']],
          'threshold': chosen['threshold'], 'epoch': epoch})
    write_json(output / 'validation.metrics.json', {'epoch': epoch, 'selected': chosen, 'fixed_0_5': fixed})


def train(args, model, params, data, splits, config):
    if (args.output / 'training.done.json').exists():
        log('already_complete', output=str(args.output))
        return
    train_pairs = load_pairs(data, splits['train'])
    validation = load_pairs(data, splits['val'])
    policy = MixedViewPolicy(train_pairs)
    optimizer, scheduler = optimizer_and_scheduler(params, args.validate_every)
    groups = {name: values for name, (values, _) in params.items()}
    flat = [p for values in groups.values() for p in values]
    start, best, selected, threshold = 1, -1., 0, .5
    latest = args.output / 'latest.pth'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise ValueError('Resume metadata differs')
        # A crash may occur between the atomic best and latest writes. The best
        # file also contains full optimizer/scheduler/RNG state, so its completed
        # epoch is a valid restart point; never roll back a newer selected model.
        best_state = torch.load(args.output / 'best.pth', map_location='cpu', weights_only=True)
        if best_state['config'] != config:
            raise ValueError('Selected checkpoint metadata differs')
        if best_state['epoch'] > state['epoch']:
            state = best_state
            save(latest, state)
        restore_checkpoint(model, state)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng'])
        start, best, selected, threshold = state['epoch'] + 1, state['best'], state['selected'], state['threshold']
        log('resumed', epoch=start, best=best, selected_epoch=selected)
    else:
        probability, chosen, fixed = validate(model, validation, args.batch)
        best, threshold = chosen['positive_image_iou'], chosen['threshold']
        initial = checkpoint(model, optimizer, scheduler, config, 0, best, 0, threshold)
        save_validation(args.output, config, probability, chosen, fixed, 0)
        write_json(args.output / 'initial.metrics.json', {'selected': chosen, 'fixed_0_5': fixed,
                                                       'constant_baselines': constant_baselines(validation),
                                                       'note': 'Epoch 0 has random task heads; not a trained-model gain.'})
        save(args.output / 'best.pth', initial)
        save(latest, initial)
        log('initial_validation', validation_iou=best, threshold=threshold, fixed_0_5=fixed['positive_image_iou'])
    last_epoch = start - 1
    for epoch in range(start, args.epochs + 1):
        if epoch - 1 - selected >= args.patience:
            break
        begun = time.monotonic()
        model.train()
        rng = random.Random(args.seed + epoch)
        order = policy.epoch_order(rng)
        total = 0.
        if epoch <= 5:
            for group, (_, lr) in zip(optimizer.param_groups, params.values()):
                group['lr'] = lr * epoch / 5
        effective = args.batch * args.accumulate
        for offset in range(0, len(order), effective):
            window = order[offset:offset + effective]
            optimizer.zero_grad(set_to_none=True)
            for index in range(0, len(window), args.batch):
                draws = window[index:index + args.batch]
                images, target, binary = policy.batch(draws, rng, 'cuda')
                output = model(images)
                loss = model.loss(output, target, binary)
                if not bool(loss.isfinite()):
                    raise FloatingPointError('Nonfinite training loss')
                (loss * len(draws) / len(window)).backward()
                total += float(loss.detach()) * len(draws)
                del output, loss
            if epoch == start and offset == 0:
                assert_gradients(groups)
                log('training_gradient_check', groups=list(groups))
            torch.nn.utils.clip_grad_norm_(flat, 1., error_if_nonfinite=True)
            optimizer.step()
        score, fixed_score = None, None
        if (epoch == 1 or epoch % args.validate_every == 0 or epoch == args.epochs
                or epoch - selected >= args.patience):
            probability, chosen, fixed = validate(model, validation, args.batch)
            score, fixed_score = chosen['positive_image_iou'], fixed['positive_image_iou']
            if epoch >= 5:
                scheduler.step(score)
            if score > best:
                best, selected, threshold = score, epoch, chosen['threshold']
                save(args.output / 'best.pth', checkpoint(model, optimizer, scheduler, config,
                                                         epoch, best, selected, threshold))
                save_validation(args.output, config, probability, chosen, fixed, epoch)
        save(latest, checkpoint(model, optimizer, scheduler, config, epoch, best, selected, threshold))
        last_epoch = epoch
        status = {'epoch': epoch, 'loss': total / len(order), 'validation_iou': score,
                  'validation_fixed_0_5_iou': fixed_score, 'best': best, 'selected_epoch': selected,
                  'threshold': threshold, 'elapsed_seconds': time.monotonic() - begun,
                  'learning_rates': [group['lr'] for group in optimizer.param_groups],
                  'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9}
        write_json(args.output / 'progress.json', status)
        with (args.output / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(status, allow_nan=False) + '\n')
        log('epoch', **status)
    write_json(args.output / 'training.done.json',
               {'epochs': last_epoch, 'selected_epoch': selected, 'best': best, 'threshold': threshold,
                'trained_selection': selected > 0, 'best_checkpoint_sha256': sha(args.output / 'best.pth'),
                'reason': 'patience' if last_epoch - selected >= args.patience else 'budget'})


def smoke(args, model, params, data, splits, config):
    pairs = load_pairs(data, splits['train'][:2])
    if len(pairs) != 2:
        raise ValueError('Smoke requires two distinct training images')
    policy = MixedViewPolicy(pairs)
    # Repeat exactly these two samples to exercise the requested microbatch size.
    images, target, binary = policy.batch([i % 2 for i in range(args.batch)], random.Random(args.seed), 'cuda')
    optimizer, scheduler = optimizer_and_scheduler(params, args.validate_every)
    groups = {name: values for name, (values, _) in params.items()}
    flat = [p for values in groups.values() for p in values]
    model.eval()  # Deterministic tiny-batch optimization; autograd remains enabled.
    begun = time.monotonic()
    output = model(images)
    primary = F.binary_cross_entropy_with_logits(output['logits'].float(), target)
    primary.backward(retain_graph=True)
    assert_gradients(groups)
    norms = {name: sum(float(p.grad.float().norm()) for p in values) for name, values in groups.items()}
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(output, target, binary)
    first_loss = float(loss.detach())
    loss.backward()
    assert_gradients(groups)
    before = {name: [p.detach().clone() for p in values] for name, values in groups.items()}
    torch.nn.utils.clip_grad_norm_(flat, 1., error_if_nonfinite=True)
    optimizer.step()
    changes = {name: sum(float((p.detach() - old).abs().sum()) for p, old in zip(values, before[name]))
               for name, values in groups.items()}
    if not all(value > 0 for value in changes.values()):
        raise RuntimeError(f'Some optimizer groups did not update: {changes}')
    del output, primary, loss, before
    for _ in range(args.smoke_steps - 1):
        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        loss = model.loss(output, target, binary)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite smoke loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flat, 1., error_if_nonfinite=True)
        optimizer.step()
        del output, loss
    with torch.no_grad():
        output = model(images)
        final_loss = float(model.loss(output, target, binary))
        expected = output['logits'].float().cpu()
    del output
    if not math.isfinite(final_loss) or final_loss >= first_loss:
        raise RuntimeError(f'Tiny-batch loss did not decrease: {first_loss} -> {final_loss}')
    state = checkpoint(model, optimizer, scheduler, config, 0, -1., 0, .5)
    save(args.output / 'smoke.pth', state)
    loaded = torch.load(args.output / 'smoke.pth', map_location='cpu', weights_only=True)
    # Perturb actual trained parameters before restoring; avoids a vacuous check.
    with torch.no_grad():
        flat[0].add_(.1)
    restore_checkpoint(model, loaded)
    optimizer.load_state_dict(loaded['optimizer'])
    scheduler.load_state_dict(loaded['scheduler'])
    restore_rng(loaded['rng'])
    with torch.no_grad():
        restored = model(images)['logits'].float().cpu()
        single = torch.cat([model([image])['logits'].float().cpu() for image in images])
    if not torch.equal(expected, restored):
        if not torch.allclose(expected, restored, atol=1e-6, rtol=1e-6):
            raise RuntimeError('Checkpoint round-trip changed deterministic predictions')
    difference = (single.sigmoid() - restored.sigmoid()).abs()
    if not bool(single.isfinite().all()) or float(difference.mean()) > .005 or float((difference > .1).float().mean()) > .001:
        raise RuntimeError('Batch versus single-image prediction discrepancy')
    # Exercise integrated full/local geometry, without opening any validation/test masks.
    geometry = predict(model, pairs[:1], args.batch)
    result = {'passed': True, 'class_id': args.task_id, 'batch': args.batch,
              'config_sha256': sha(args.output / 'config.json'), 'primary_gradient_norm': norms,
              'update_l1': changes, 'tiny_initial_loss': first_loss, 'tiny_final_loss': final_loss,
              'tiny_steps': args.smoke_steps, 'engineering_check_only': True,
              'batch_probability_mae': float(difference.mean()), 'original_shape': list(geometry[0].shape),
              'seconds': time.monotonic() - begun,
              'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
              'peak_reserved_gb': torch.cuda.max_memory_reserved() / 1e9}
    write_json(args.output / 'smoke.json', result)
    log('smoke_passed', **result)


def require_completed(output):
    path = output / 'training.done.json'
    if not path.exists():
        raise ValueError('Export cannot read test annotations before training is complete')
    done = json.loads(path.read_text())
    if done['best_checkpoint_sha256'] != sha(output / 'best.pth'):
        raise ValueError('Selected checkpoint changed after training completion')
    return done


def export(args, model, data, splits, config):
    require_completed(args.output)
    state = torch.load(args.output / 'best.pth', map_location='cpu', weights_only=True)
    if state['config'] != config:
        raise ValueError('Export metadata differs from selected checkpoint')
    restore_checkpoint(model, state)
    checkpoint_sha = sha(args.output / 'best.pth')
    output = {'class_id': args.task_id, 'architecture': config['architecture'], 'config': config,
              'threshold': state['threshold'], 'epoch': state['selected'],
              'checkpoint_sha256': checkpoint_sha, 'global_weight': config['global_weight'],
              'probability_geometry': 'original_image', 'splits': {}}
    # Seal predictions before opening ANY held-out test mask.
    for split in ('val', 'test'):
        pairs = load_pairs(data, splits[split], with_masks=False)
        output['splits'][split] = {'names': [row[0] for row in splits[split]],
                                  'probabilities': predict(model, pairs, args.batch, config['global_weight'])}
    predictions = args.output / 'predictions.probabilities.pth'
    save(predictions, output)
    prediction_sha = sha(predictions)
    report = {'class_id': args.task_id, 'epoch': state['selected'], 'trained_selection': state['selected'] > 0,
              'threshold': state['threshold'], 'checkpoint_sha256': checkpoint_sha,
              'predictions_sha256': prediction_sha, 'splits': {}}
    for split in ('val', 'test'):
        masks = [mask for _, mask, _, _ in load_pairs(data, splits[split], with_masks=True)]
        probabilities = output['splits'][split]['probabilities']
        report['splits'][split] = {'selected_threshold': metrics(probabilities, masks, state['threshold']),
                                   'fixed_0_5': metrics(probabilities, masks, .5),
                                   'names': output['splits'][split]['names']}
    write_json(args.output / 'export.metrics.json', report)
    write_json(args.output / 'export.done.json', {'checkpoint_sha256': checkpoint_sha,
                                                'predictions_sha256': prediction_sha})
    log('export_complete', class_id=args.task_id, selected_epoch=state['selected'],
        test_iou=report['splits']['test']['selected_threshold']['positive_image_iou'])



def main(argv=None):
    args = parse_args(argv)
    with output_lock(args.output):
        if args.action == 'export':
            require_completed(args.output)
        model, params, data, splits, config = setup(args)
        if args.action == 'train':
            train(args, model, params, data, splits, config)
        elif args.action == 'smoke':
            smoke(args, model, params, data, splits, config)
        else:
            export(args, model, data, splits, config)


if __name__ == '__main__':
    main()
