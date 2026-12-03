"""Export a training checkpoint for inference."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from utils.checkpoint import portable_payload, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new filename')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    payload = portable_payload(state)
    payload['source_checkpoint_sha256'] = sha256(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(args.output)
    print(f'Exported {args.output.name}: {sha256(args.output)}')


if __name__ == '__main__':
    main()
