"""Check source-group and RGB identity separation across several teachers."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import SCHEMA, validate_records


def audit(paths):
    groups, hashes = {}, {}
    for path in paths:
        path = Path(path).resolve()
        value = json.loads(path.read_text())
        if value['schema'] != SCHEMA:
            raise ValueError('Unexpected manifest schema')
        root = (path.parent / value['dataset_root']).resolve()
        validate_records(root, value['splits'])
        for split, rows in value['splits'].items():
            for row in rows:
                for seen, key in ((groups, row['source_group']), (hashes, row['image_rgb_sha256'])):
                    if key in seen and seen[key] != split:
                        raise ValueError('Cross-teacher source-group or decoded-RGB leakage')
                    seen[key] = split
    return {'passed': True, 'manifests': len(paths), 'source_groups': len(groups),
            'unique_rgb_images': len(hashes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifests', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps(audit(args.manifests), indent=2))


if __name__ == '__main__':
    main()
