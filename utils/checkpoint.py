"""Portable task weights plus explicit, hash-verified external foundations."""
import hashlib
from pathlib import Path

import torch

ARCHITECTURE = 'wb_samclip_teacher_v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def portable_payload(state):
    if state.get('format') == 'wb_samclip_task_v1':
        return state
    config = state['config']
    if config['architecture'] != ARCHITECTURE:
        raise ValueError('Unsupported architecture')
    task = config['task_config']
    fields = ('class_id', 'enabled', 'host', 'disease', 'sam_prompts',
              'clip_positive', 'clip_negative', 'semantic_note')
    # Do not publish dataset paths, original sample names or optimizer/RNG state.
    return {'format': 'wb_samclip_task_v1', 'architecture': ARCHITECTURE,
            'task_config': {k: task[k] for k in fields if k in task},
            'class_id': config['class_id'], 'trainable': state['trainable'],
            'buffers': state['buffers'], 'threshold': float(state['threshold']),
            'global_weight': float(config.get('global_weight', .25)),
            'selected_epoch': int(state['selected']),
            'foundation_sha256': {k: v['sha256'] for k, v in config['foundation'].items()},
            'provenance': {'fold': config.get('fold'), 'seed': config.get('seed'),
                           'selection_metric': config.get('selection_metric'),
                           'manifest_sha256': config.get('manifest_sha256'),
                           'code_sha256': config.get('code_sha256')}}


def restore_task(model, state):
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    buffers = dict(model.named_buffers())
    for current, saved in ((parameters, state['trainable']), (buffers, state['buffers'])):
        if current.keys() != saved.keys():
            missing, extra = set(current) - set(saved), set(saved) - set(current)
            raise ValueError(f'Checkpoint keys differ: missing={missing}, extra={extra}')
        with torch.no_grad():
            for name, value in current.items():
                if value.shape != saved[name].shape:
                    raise ValueError(f'Checkpoint shape differs: {name}')
                value.copy_(saved[name])


def load_teacher(checkpoint, sam_weights, clip_weights, rgb_weights, device='cuda'):
    state = portable_payload(torch.load(checkpoint, map_location='cpu', weights_only=True))
    if state['architecture'] != ARCHITECTURE:
        raise ValueError('Unsupported architecture')
    paths = {'sam3': sam_weights, 'clip': clip_weights, 'rgb': rgb_weights}
    for name, path in paths.items():
        if sha256(path) != state['foundation_sha256'][name]:
            raise ValueError(f'{name} foundation checksum differs from training')
    from models.sam_clip import UnifiedTeacher
    from sam3.model.sam3_image_processor import Sam3Processor
    from utils.sam3_compat import build_sam3
    processor = Sam3Processor(build_sam3(sam_weights, device), device=device)
    model = UnifiedTeacher(processor, state['task_config'], Path(rgb_weights), Path(clip_weights))
    restore_task(model, state)
    return model.eval(), state
