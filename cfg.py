"""Command-line training configuration."""
import argparse
from pathlib import Path

CUTOFFS = (.50, .45, .55, .40, .60, .35, .65, .30, .70, .25, .75, .20)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train, check, or export a binary Wiener–Bayes SAM–CLIP teacher.')
    parser.add_argument('action', choices=('smoke', 'train', 'export'))
    for name in ('manifest', 'task-config', 'weights', 'clip-weights', 'rgb-weights', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--task-id', '--class-id', dest='task_id', required=True)
    parser.add_argument('--data-root', type=Path, help='Optional relocation override for manifest dataset_root')
    parser.add_argument('--fold', type=int, help='Optional check against the manifest fold; never creates splits')
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--accumulate', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=60)
    parser.add_argument('--validate-every', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke-steps', type=int, default=5)
    args = parser.parse_args(argv)
    if min(args.batch, args.accumulate, args.validate_every) < 1 or args.patience < 60 or args.epochs < 61:
        parser.error('Positive batch/accumulation/validation sizes, >=60 patience and >=61 epochs are required')
    if args.smoke_steps < 2 or (args.fold is not None and args.fold < 0) or not args.task_id.strip():
        parser.error('Smoke requires >=2 steps; fold must be nonnegative and task ID nonempty')
    return args
